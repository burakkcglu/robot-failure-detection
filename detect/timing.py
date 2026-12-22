"""İzleme süresi: her sorguda dedektörün eklediği süre, 8 aksiyonluk karar aralığına (20 Hz'de 400 ms) oranla.

Tek rollout, tek sorgu (batch 1) ile ölçülür. Yönteme göre şunlar dahildir:
  ek gözlem     T, S ve HA: policy'nin kodlamadığı 6 eski gözlemin görüntü kodlaması
  K örnek       A, HA ve rnd: K=4 aksiyon örneğinin üretimi (robotun uyguladığı örnek dahil)
  skor          özelliklerin hazırlanması ve dedektör ağı
Süre ağırlıklara değil ağ yapısına bağlı olduğu için dedektörler burada eğitilmez.

Çıktı: results/detection/timing.csv

  bash colab/run.sh python detect/timing.py
"""
import json
import pathlib
import sys
import time

import numpy as np
import torch

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from collect.collect_rollouts import encode, sample_actions  # noqa: E402
from detect.evaluate import METHODS, write_csv  # noqa: E402
from detect.run_detectors import load_split  # noqa: E402
from faildet.baselines import PCAKMeans, RNDDetector, demo_input, recent  # noqa: E402
from faildet.detector import FlowDetector  # noqa: E402
from faildet.features import WITH_ACTIONS, WITH_HISTORY, FeatureBuilder, GRUEncoder  # noqa: E402

INTERVAL_MS = 1000 * 8 / 20
K = 4


def scorer(method, rollouts, device, down_dims):
    """Tek sorguluk rollout parçası -> skor; eğitimdeki yolun aynısı, ağırlıklar rastgele."""
    if method == "rnd":
        det = RNDDetector(0, device)
        det.net.eval()
        return lambda r: det.score(recent(r["hist"]), r["actions"])
    if method == "pca_kmeans":
        det = PCAKMeans(0).fit(np.concatenate([recent(r["hist"]) for r in rollouts]))
        return lambda r: det.score(recent(r["hist"]))
    det = FlowDetector(0, device, down_dims)
    det.net.eval()
    if method == "logpzo_demo":
        return lambda r: det.score(demo_input(recent(r["hist"])))
    gru = GRUEncoder(epochs=1, device=device).fit([r["hist"] for r in rollouts]) if method == "S" else None
    fb = FeatureBuilder(method, gru=gru).fit(rollouts)
    return lambda r: det.score(fb.transform(r))


def measure(fn, inputs, device, warmup):
    """Her girdi için ms. İlk warmup ölçüm (GPU ısınması) atılır."""
    sync = torch.cuda.synchronize if torch.device(device).type == "cuda" else (lambda: None)
    out = []
    for x in inputs:
        sync()
        t0 = time.perf_counter()
        fn(x)
        sync()
        out.append(1000 * (time.perf_counter() - t0))
    return np.array(out[warmup:])


def run(policy, obs, rollouts, device, n=300, warmup=30, down_dims=(256, 512, 1024), methods=METHODS):
    """obs: {ad: (1, 8, ...)} bir gözlem penceresi. rollouts: özellik istatistikleri ve girdiler için."""
    queries = [(r["hist"][q:q + 1], r["actions"][q:q + 1]) for r in rollouts for q in range(len(r["hist"]))]
    inputs = [queries[i % len(queries)] for i in range(n + warmup)]
    n_old = next(iter(obs.values())).shape[1] - policy.n_obs_steps

    @torch.no_grad()
    def sample(hist, k):
        cond = torch.from_numpy(recent(hist)).to(device).repeat_interleave(k, 0)
        return sample_actions(policy, cond, torch.randn((k, policy.horizon, policy.action_dim), device=device)).cpu()

    @torch.no_grad()
    def encode_steps(part):
        return encode(policy, part).cpu()
    old = {k: v[:, :n_old] for k, v in obs.items()}
    new = {k: v[:, n_old:] for k, v in obs.items()}

    def policy_step(x):
        encode_steps(new)
        sample(x[0], 1)
    jobs = {"policy (izleme yok)": policy_step}
    for method in methods:
        score = scorer(method, rollouts, device, down_dims)

        def monitor(x, method=method, score=score):
            if method in WITH_HISTORY:
                encode_steps(old)
            if method in (*WITH_ACTIONS, "rnd"):
                sample(x[0], K)
            score({"hist": x[0], "actions": x[1]})
        jobs[method] = monitor
    rows = []
    for name, fn in jobs.items():
        ms = measure(fn, inputs, device, warmup)
        med, p95 = np.percentile(ms, [50, 95])
        rows.append({"method": name, "n": len(ms), "median_ms": float(med), "p95_ms": float(p95),
                     "median_ratio": float(med / INTERVAL_MS), "p95_ratio": float(p95 / INTERVAL_MS)})
    return rows


def main():
    from collect.policy_load import load_policy
    results = PROJECT_DIR / "results"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    frozen = json.loads((results / "policy.json").read_text())
    out = results / "detection"
    out.mkdir(parents=True, exist_ok=True)
    policy, cfg, _ = load_policy(frozen["frozen_checkpoint"], device, out, frozen["num_inference_steps"])
    # Süre piksel değerlerine bağlı değildir; doğru boyutta rastgele gözlem yeter.
    obs = {k: torch.rand((1, 8, *v["shape"]), device=device) for k, v in cfg.task.shape_meta.obs.items()}
    rows = [{"device": name, **r} for r in run(policy, obs, load_split(results / "rollouts" / "fit", 5), device)]
    write_csv(out / "timing.csv", rows)
    print(f"Cihaz: {name}, karar aralığı {INTERVAL_MS:.0f} ms\n\n| yöntem | medyan ms | %95 ms | aralığa oranı (medyan / %95) |\n|---|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {r['median_ms']:.1f} | {r['p95_ms']:.1f} | %{100 * r['median_ratio']:.1f} / %{100 * r['p95_ratio']:.1f} |")


if __name__ == "__main__":
    main()
