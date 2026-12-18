"""Dondurulmuş policy ile rollout toplama. Dedektörlerin bütün verisi buradan gelir.

Her rollout bir dosyadır: results/rollouts/<küme>/<seed>.npz
  hist     (50, 8, 137)         her sorguda son 8 adımın policy encoder özellikleri, eskiden yeniye
  actions  (50, K, 16, 10)      policy'nin normalize uzaydaki K aksiyon örneği; robot 0. örneği uygular
  reward   (400,)               adım başına ödül (1: somun çubukta)
  frames   (200, 2, 84, 84, 3)  iki adımda bir agentview ve bilek kamerası, uint8
  states   (50, S)              sorgu anlarındaki simülatör durumu
  meta     json                 seed, success, success_step, değişiklik bilgisi

Ortam başarıda durmaz (robomimic is_done hep False), her rollout 400 adım, yani 50 sorgudur.
Gürültü her rollout için yalnız kendi seed'inden gelir, gruplamaya ve yarıda kalmaya bağlı değildir.
Var olan seed'ler atlanır: yarıda kalan toplama aynı komutla devam eder.

Kullanım (proje kökünden):
  bash colab/run.sh python collect/collect_rollouts.py --split fit --n_success 80
  bash colab/run.sh python collect/collect_rollouts.py --split calib --n_success 90
  bash colab/run.sh python collect/collect_rollouts.py --split test_id --n 200
  bash colab/run.sh python collect/collect_rollouts.py --split test_camera --n 150
  bash colab/run.sh python collect/collect_rollouts.py --split shift_pilot --shift friction --shift_value 0.3 --n 16
"""
import argparse
import functools
import json
import os
import pathlib
import sys
import time

import dill
import numpy as np
import torch

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from collect import shifts  # noqa: E402
from configs.splits import get_seeds  # noqa: E402

K = 4
HISTORY = 8
MAX_STEPS = 400
FRAME_EVERY = 2
# Değişikliğin uygulandığı adım (sorgu başında, o sorgunun aksiyonlarından önce).
#   camera    FAIL-Detect gibi 50. adımdan sonraki ilk sorguda (eval_together.py:115), yani 56'da.
#   friction  proposal'daki gibi bölümün başında: reset'ten hemen sonra, ilk aksiyondan önce.
#             Reset modeli yeniden kurabildiği için reset'ten önce değil sonra uygulanır.
SHIFT_STEP = {"camera": 56, "friction": 0}
CAMERA_DELTA = 0.1
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
SPLIT_SHIFT = {"fit": None, "calib": None, "test_id": None,
               "test_camera": "camera", "test_friction": "friction"}


# ---------------------------------------------------------------- policy
def encode(policy, obs):
    """obs: {ad: (B, T, ...)} -> (B, T, 137), predict_action'daki encoder adımının aynısı."""
    nobs = policy.normalizer.normalize(obs)
    b, t = next(iter(nobs.values())).shape[:2]
    return policy.obs_encoder({k: v.reshape(-1, *v.shape[2:]) for k, v in nobs.items()}).reshape(b, t, -1)


def sample_actions(policy, cond, noise):
    """conditional_sample'ın aynısı; gürültü dışarıdan verilir, log-olasılık hesabı yapılmaz."""
    n = policy.num_inference_steps
    steps = torch.linspace(1, 0, n + 1, device=noise.device) * policy.noise_scheduler.config.num_train_timesteps
    x = noise
    for t in steps.long()[:-1]:
        x = x - policy.model(x, t * torch.ones(len(x), device=x.device), local_cond=None, global_cond=cond) / n
    return x


def executed_chunk(policy, sample):
    """Normalize aksiyon tahmini -> ortamda uygulanan 8 adım."""
    start = policy.n_obs_steps - 1
    return policy.normalizer["action"].unnormalize(sample)[:, start:start + policy.n_action_steps]


@torch.no_grad()
def check_against_policy(policy, obs, k=K, tol=1e-3):
    """encode + sample_actions, policy.predict_action ile aynı sonucu veriyor mu? Vermiyorsa durur."""
    recent = {key: v[:, -policy.n_obs_steps:] for key, v in obs.items()}
    b = len(next(iter(recent.values())))
    device = next(iter(recent.values())).device
    old_rep, old_kwargs = policy.num_rep, policy.kwargs
    policy.global_eps = None        # ilk çağrının grup boyutunda saklanıyor; boyut değişirse hata veriyor
    try:
        policy.num_rep = k
        policy.kwargs = {**old_kwargs, "generator": torch.Generator(device).manual_seed(0)}
        ref = policy.predict_action(recent)
    finally:
        policy.num_rep, policy.kwargs, policy.global_eps = old_rep, old_kwargs, None
    cond = encode(policy, obs)[:, -policy.n_obs_steps:].reshape(b, -1).repeat_interleave(k, 0)
    noise = torch.randn((b * k, policy.horizon, policy.action_dim), device=device,
                        generator=torch.Generator(device).manual_seed(0))
    ours = executed_chunk(policy, sample_actions(policy, cond, noise))
    for name, x, y in (("gözlem özellikleri", cond, ref["global_cond"]), ("aksiyon", ours, ref["action"])):
        diff = (x - y).abs().max().item()
        if not diff < tol:
            raise RuntimeError(f"Kendi {name} hesabımız policy ile uyuşmuyor (en büyük fark {diff:.2e})")
    print("Policy kontrolü geçti: özellikler ve aksiyonlar predict_action ile aynı.", flush=True)


# ---------------------------------------------------------------- rollout
def _run_each(env, fns):
    return env.call_each("run_dill_function", args_list=[(dill.dumps(f),) for f in fns])


def run_group(env, policy, init_fns, seeds, device, to_env=lambda a: a, shift=None, shift_value=None, check=False):
    """seeds'i paralel koşar, rollout başına bir sözlük döndürür. Ortam sayısından az seed varsa
    kalan ortamlar ilk seed'i tekrarlar ve kaydedilmez."""
    n = env.num_envs
    padded = list(seeds) + [seeds[0]] * (n - len(seeds))
    _run_each(env, [shifts.restore] * n)
    env.call_each("run_dill_function", args_list=[(init_fns[s],) for s in padded])
    gens = [torch.Generator().manual_seed(int(s)) for s in padded]
    obs = env.reset()
    policy.reset()
    hist, actions, frames, states = [], [], [], []
    for step in range(0, MAX_STEPS, policy.n_action_steps):
        if shift is not None and step == SHIFT_STEP[shift]:
            _run_each(env, [functools.partial(shifts.apply_shift, kind=shift, value=shift_value)] * n)
        states.append(np.stack(_run_each(env, [shifts.sim_state] * n)))
        obs_t = {k: torch.from_numpy(np.asarray(v)).to(device) for k, v in obs.items()}
        if check and step == 0:
            check_against_policy(policy, obs_t)
        with torch.no_grad():
            feats = encode(policy, obs_t)
            cond = feats[:, -policy.n_obs_steps:].reshape(n, -1).repeat_interleave(K, 0)
            noise = torch.cat([torch.randn((K, policy.horizon, policy.action_dim), generator=g) for g in gens])
            sample = sample_actions(policy, cond, noise.to(device))
            chunk = executed_chunk(policy, sample[::K]).cpu().numpy()
        if not np.isfinite(chunk).all():
            raise RuntimeError(f"Aksiyonda NaN/Inf var (adım {step})")
        hist.append(feats.cpu().numpy())
        actions.append(sample.reshape(n, K, *sample.shape[1:]).cpu().numpy())
        obs, _, _, _ = env.step(to_env(chunk))
        # Gözlem penceresi tam olarak bu sorguda atılan 8 adımdır.
        img = np.stack([np.asarray(obs[c])[:, FRAME_EVERY - 1::FRAME_EVERY] for c in CAMERAS], axis=2)
        frames.append(np.rint(img * 255).clip(0, 255).astype(np.uint8).transpose(0, 1, 2, 4, 5, 3))
    rewards = env.call("get_attr", "reward")
    hist, actions, states = (np.stack(x, 1).astype(d) for x, d in
                             ((hist, np.float32), (actions, np.float32), (states, np.float64)))
    frames = np.concatenate(frames, 1)
    out = []
    for i, seed in enumerate(seeds):
        r = np.asarray(rewards[i], np.float32)
        if len(r) != MAX_STEPS:
            raise RuntimeError(f"Seed {seed}: {MAX_STEPS} adım bekleniyordu, {len(r)} geldi")
        hit = np.flatnonzero(r >= 1 - 1e-6)
        meta = {"seed": int(seed), "success": bool(len(hit)), "success_step": int(hit[0]) + 1 if len(hit) else None,
                "shift": shift, "shift_value": shift_value, "shift_step": SHIFT_STEP[shift] if shift else None}
        out.append({"hist": hist[i], "actions": actions[i], "reward": r, "frames": frames[i],
                    "states": states[i], "meta": meta})
    return out


# ---------------------------------------------------------------- dosyalar
def save_rollout(directory, r):
    """Önce geçici dosyaya yazar: oturum ortada koparsa yarım .npz kalmaz."""
    path = directory / f"{r['meta']['seed']}.npz"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **{k: v for k, v in r.items() if k != "meta"}, meta=json.dumps(r["meta"]))
    os.replace(tmp, path)


def load_meta(path):
    with np.load(path) as z:
        return json.loads(str(z["meta"]))


def check_config(directory, config):
    """Aynı klasöre farklı policy ya da ayarla toplanmış rollout karışmasın."""
    path = directory / "config.json"
    if path.is_file():
        old = json.loads(path.read_text())
        if old != config:
            diff = {k: (old.get(k), config.get(k)) for k in {*old, *config} if old.get(k) != config.get(k)}
            sys.exit(f"HATA: {directory} farklı ayarlarla toplanmış (eski, yeni): {diff}")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2))


def collect(directory, seeds, run, n_envs, n_success=None):
    """Seed'leri sırayla koşar. n_success verilirse o kadar başarı toplanınca durur."""
    done = {s: load_meta(directory / f"{s}.npz")["success"] for s in seeds if (directory / f"{s}.npz").is_file()}
    todo = [s for s in seeds if s not in done]
    print(f"{directory.name}: {len(done)} rollout hazır ({sum(done.values())} başarılı)", flush=True)
    while todo and (n_success is None or sum(done.values()) < n_success):
        group, todo = todo[:n_envs], todo[n_envs:]
        t0 = time.time()
        for r in run(group):
            save_rollout(directory, r)
            done[r["meta"]["seed"]] = r["meta"]["success"]
        wall = time.time() - t0
        print(f"  {len(done)} rollout, {sum(done.values())} başarılı | bu grup {wall:.0f} s "
              f"({len(group) / wall * 3600:.0f} rollout/saat)", flush=True)
    if n_success is not None and sum(done.values()) < n_success:
        sys.exit(f"HATA: {len(done)} rollout'ta {sum(done.values())} başarı, hedef {n_success}. --n'i büyütün.")
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=[*SPLIT_SHIFT, "shift_pilot"])
    p.add_argument("--n", type=int, help="rollout sayısı; --n_success ile birlikte üst sınır")
    p.add_argument("--n_success", type=int, help="bu kadar başarılı rollout toplanınca dur")
    p.add_argument("--shift", choices=shifts.KINDS, help="yalnız shift_pilot için")
    p.add_argument("--shift_value", type=float, help="kamera: metre, sürtünme: çarpan")
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--policy", default="results/policy.json", help="freeze_policy.py çıktısı")
    args = p.parse_args()
    if args.n is None and args.n_success is None:
        p.error("--n ya da --n_success verin")
    if args.split == "shift_pilot":
        if args.shift is None:
            p.error("shift_pilot için --shift gerekli")
        shift = args.shift
    else:
        if args.shift is not None:
            p.error("--shift yalnız shift_pilot ile kullanılır; diğer kümelerde değişiklik sabittir")
        shift = SPLIT_SHIFT[args.split]
    value = args.shift_value
    if shift is None and value is not None:
        p.error(f"{args.split} kümesinde ortam değişikliği yok")
    if shift == "camera" and value is None:
        value = CAMERA_DELTA
    if shift == "friction" and value is None:
        p.error("sürtünme için --shift_value gerekli (önce shift_pilot ile seçin)")

    frozen = json.loads((PROJECT_DIR / args.policy).read_text())
    seeds = get_seeds(args.split, args.n)
    name = args.split if args.split != "shift_pilot" else f"shift_pilot_{shift}_{value:g}"
    directory = PROJECT_DIR / "results" / "rollouts" / name
    check_config(directory, {"split": args.split, "shift": shift, "shift_value": value,
                             "shift_step": SHIFT_STEP[shift] if shift else None, "k": K, "max_steps": MAX_STEPS,
                             "policy_sha256": frozen["sha256"]})

    from collect.policy_load import load_policy, make_runner
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tmp_out = PROJECT_DIR / "results" / "rollouts" / "_runner_tmp"
    tmp_out.mkdir(parents=True, exist_ok=True)
    policy, cfg, _ = load_policy(frozen["frozen_checkpoint"], device, tmp_out, frozen["num_inference_steps"])
    runner = make_runner(cfg, seeds[0], len(seeds), args.n_envs, tmp_out, MAX_STEPS, n_obs_steps=HISTORY)
    init_fns = dict(zip(runner.env_seeds, runner.env_init_fn_dills))
    to_env = runner.undo_transform_action if runner.abs_action else (lambda a: a)
    first = [True]

    def run(group):
        check, first[0] = first[0], False
        return run_group(runner.env, policy, init_fns, group, device, to_env, shift, value, check)

    try:
        done = collect(directory, seeds, run, args.n_envs, args.n_success)
    finally:
        runner.env.close()
    print(f"Bitti: {directory} | {len(done)} rollout, {sum(done.values())} başarılı")


if __name__ == "__main__":
    main()
