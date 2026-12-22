"""Dedektörleri eğitir ve kalibrasyon/test rollout'larını skorlar. Simülatör gerekmez.

Yöntemler: base, A, T, S, HA (bizim varyantlar; HA isteğe bağlı), rnd, pca_kmeans (isteğe bağlı), logpzo_demo (yazarların logpZO'su, demolarla eğitilir;
önce detect/demo_features.py). Eğitim verisi fit'in seed sırasıyla ilk 80 başarılı rollout'u, kalibrasyon
calib'in ilk 90 başarılısıdır (30 bant + 60 kantil). Test kümelerinin tamamı skorlanır.

Çıktı: results/scores/<yöntem>/seed_<s>.npz
  <küme>          (n, 50, K) skorlar (A ve rnd için K=4, diğerlerinde 1)
  losses, info    eğitim kaybı ve ayarlar
       results/scores/rollouts.json   kümelerin seed, başarı ve değişiklik bilgisi
Var olan dosyalar atlanır; yarıda kalan çalışma aynı komutla sürer.

--clip 5: ek analiz. Standardize girdiler [-5, 5] ile sınırlanır; yalnız bizim varyantlar. Çıktı
results/scores_clip/ altına yazılır, ana sonuçlara dokunulmaz.

  bash colab/run.sh python detect/run_detectors.py
  bash colab/run.sh python detect/run_detectors.py --methods base A --seeds 0
  bash colab/run.sh python detect/run_detectors.py --methods base A T S --clip 5
  bash colab/run.sh python detect/run_detectors.py --methods pca_kmeans
  bash colab/run.sh python detect/run_detectors.py --methods HA --clip 5
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from faildet.baselines import PCAKMeans, RNDDetector, demo_input, recent  # noqa: E402
from faildet.detector import FlowDetector  # noqa: E402
from faildet.features import VARIANTS, FeatureBuilder, GRUEncoder  # noqa: E402

METHODS = (*VARIANTS, "rnd", "logpzo_demo", "pca_kmeans")
N_FIT, N_CALIB = 80, 90
TESTS = ("test_id", "test_camera", "test_friction")


def load_split(directory, n_success=None):
    """Rollout'lar seed sırasıyla. n_success verilirse yalnız ilk n_success başarılı rollout."""
    out = []
    for path in sorted(directory.glob("*.npz"), key=lambda p: int(p.stem)):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            if n_success is not None and not meta["success"]:
                continue
            out.append({"hist": z["hist"], "actions": z["actions"], "meta": meta})
        if len(out) == n_success:
            break
    if not out or (n_success is not None and len(out) < n_success):
        sys.exit(f"HATA: {directory} içinde {len(out)} uygun rollout var, beklenen {n_success or 'en az 1'}")
    for r in out:
        if not (np.isfinite(r["hist"]).all() and np.isfinite(r["actions"]).all()):
            sys.exit(f"HATA: {directory}/{r['meta']['seed']}.npz içinde NaN/Inf var")
    return out


def load_all(root, n_fit=N_FIT, n_calib=N_CALIB):
    configs = {s: json.loads((root / s / "config.json").read_text()) for s in ("fit", "calib", *TESTS)}
    if len({c["policy_sha256"] for c in configs.values()}) != 1:
        sys.exit("HATA: kümeler farklı policy'lerle toplanmış")
    data = {"fit": load_split(root / "fit", n_fit), "calib": load_split(root / "calib", n_calib)}
    data.update({s: load_split(root / s) for s in TESTS})
    return data, configs


def train(method, data, seed, device, epochs, down_dims, demo_cond, clip=None):
    """Eğitir; (rollout -> (Q, K) skor fonksiyonu, kayıplar) döndürür."""
    fit = data["fit"]
    if method == "rnd":
        det = RNDDetector(seed, device).fit(np.concatenate([recent(r["hist"]) for r in fit]),
                                            np.concatenate([r["actions"] for r in fit]), epochs=epochs)
        return (lambda r: det.score(recent(r["hist"]), r["actions"])), det.losses
    if method == "pca_kmeans":
        det = PCAKMeans(seed).fit(np.concatenate([recent(r["hist"]) for r in fit]))
        return (lambda r: det.score(recent(r["hist"]))), [0.0]
    det = FlowDetector(seed, device, down_dims)
    if method == "logpzo_demo":
        det.fit(demo_input(demo_cond), epochs=epochs)
        return (lambda r: det.score(demo_input(recent(r["hist"])))), det.losses
    gru = GRUEncoder(seed=seed, device=device, clip=clip).fit([r["hist"] for r in fit]) if method == "S" else None
    if gru is not None:
        spread = float(np.median(gru.encode(np.concatenate([r["hist"] for r in fit])).std(0)))
        print(f"    GRU kaybı {gru.losses[0]:.3f} -> {gru.losses[-1]:.3f}, gizli durum yayılımı {spread:.3f}")
        if spread < 1e-3:
            raise RuntimeError("GRU çöktü: bütün girdilere neredeyse aynı özeti veriyor")
    fb = FeatureBuilder(method, gru=gru, clip=clip).fit(fit)
    det.fit(np.concatenate([fb.transform(r) for r in fit]), epochs=epochs)
    return (lambda r: det.score(fb.transform(r))), det.losses


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def run(results, methods=METHODS, seeds=(0, 1, 2), epochs=200, down_dims=(256, 512, 1024), device="cpu",
        n_fit=N_FIT, n_calib=N_CALIB, clip=None):
    if clip is not None and not set(methods) <= set(VARIANTS):
        sys.exit("HATA: --clip yalnız bizim varyantlar içindir (rnd, logpzo_demo ve pca_kmeans girdiyi standardize etmez)")
    scores = results / ("scores" if clip is None else "scores_clip")
    scores.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data, configs = load_all(results / "rollouts", n_fit, n_calib)
    print(f"Rollout'lar okundu ({time.time() - t0:.0f} s): " + ", ".join(
        f"{s} {sum(r['meta']['success'] for r in rs)}/{len(rs)}" for s, rs in data.items()))
    print(f"Kamera kayması {configs['test_camera']['shift_value']} m, "
          f"sürtünme çarpanı {configs['test_friction']['shift_value']}", flush=True)
    info = {"epochs": epochs, "down_dims": list(down_dims), "n_fit": n_fit, "n_calib": n_calib,
            "policy_sha256": configs["fit"]["policy_sha256"],
            "fit_seeds": [r["meta"]["seed"] for r in data["fit"]],
            "n_scored": {s: len(rs) for s, rs in data.items() if s != "fit"}}
    if clip is not None:
        info["clip"] = clip
        print(f"Ek analiz: standardize girdiler [-{clip:g}, {clip:g}] ile sınırlı", flush=True)
    rollouts = {"configs": configs, "splits": {s: [r["meta"] for r in rs] for s, rs in data.items()}}
    (scores / "rollouts.json").write_text(json.dumps(rollouts, indent=1))

    demo_cond = None
    if "logpzo_demo" in methods:
        path = scores / "demo_cond.npz"
        if not path.is_file():
            sys.exit(f"HATA: {path} yok. Önce detect/demo_features.py çalıştırın.")
        with np.load(path) as z:
            if str(z["policy_sha256"]) != info["policy_sha256"]:
                sys.exit(f"HATA: {path} başka bir policy ile üretilmiş")
            demo_cond = z["cond"]
    for method in methods:
        for seed in seeds:
            path = scores / method / f"seed_{seed}.npz"
            if path.is_file():
                with np.load(path) as z:
                    if json.loads(str(z["info"])) != info:
                        sys.exit(f"HATA: {path} farklı ayar ya da veriyle üretilmiş; silip yeniden çalıştırın.")
                print(f"{method} seed {seed}: hazır", flush=True)
                continue
            t0 = time.time()
            score, losses = train(method, data, seed, device, epochs, down_dims, demo_cond, clip)
            out = {s: np.stack([score(r) for r in rs]).astype(np.float32) for s, rs in data.items() if s != "fit"}
            if not all(np.isfinite(x).all() for x in out.values()):
                raise RuntimeError(f"{method} seed {seed}: skorlarda NaN/Inf var")
            save(path, {**out, "losses": np.array(losses), "info": json.dumps(info)})
            print(f"{method} seed {seed}: kayıp {losses[0]:.3f} -> {losses[-1]:.3f}, "
                  f"{time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--clip", type=float, default=None)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device}")
    run(PROJECT_DIR / "results", args.methods, args.seeds, args.epochs, device=device, clip=args.clip)


if __name__ == "__main__":
    main()
