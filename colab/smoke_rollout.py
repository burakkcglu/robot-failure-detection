"""Faz 1 duman testi: birkaç rollout, her policy sorgusunda logpZO skoru ve verim ölçümü.

Repodaki UQ_test/eval_together.py'yi kullanmıyoruz: o script 6 dedektörün hepsinin
eğitilmiş olmasını istiyor ve her sorguda 256 STAC örneği üretiyor. Burada:
  - policy, eval_together.get_policy ile aynı şekilde yüklenir (EMA modeli, flow için 1 inference adımı)
  - ortamlar repodaki RobomimicImageRunner (FAIL-Detect sürümü) ile kurulur, ama döngü bizimdir
  - skor: eval_load_baseline.logpZO_UQ (repodaki fonksiyonun aynısı, import edilir)
  - verim: duvar saati, rollout/saat, sorgu başına policy+skor ve env.step süreleri
third_party/ içinde hiçbir dosya değiştirilmez veya yazılmaz.

Kullanım (proje kökünden):
    bash colab/run.sh python colab/smoke_rollout.py --task can --n_rollouts 4 --n_envs 2
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
FD_DIR = PROJECT_DIR / "third_party" / "FAIL-Detect"
sys.path[:0] = [str(FD_DIR), str(FD_DIR / "UQ_test"), str(FD_DIR / "UQ_baselines" / "CFM")]

import dill  # noqa: E402
import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from diffusion_policy.common.pytorch_util import dict_apply  # noqa: E402
import eval_load_baseline as elb  # noqa: E402  (UQ_test/eval_load_baseline.py)
import net_CFM  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)

FD_RUNNER = "diffusion_policy.env_runner.robomimic_image_runner_FAIL-Detect.RobomimicImageRunner"
FLOW_POLICY = "diffusion_policy.policy.flow_unet_hybrid_image_policy.DiffusionUnetHybridImagePolicy"


def load_policy(ckpt_path, device, num_inference_steps, out_dir):
    """eval_together.py:51-85 ile aynı mantık."""
    payload = torch.load(open(ckpt_path, "rb"), pickle_module=dill)
    cfg = payload["cfg"]
    cfg.policy._target_ = FLOW_POLICY
    cfg.policy.num_inference_steps = num_inference_steps
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=str(out_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(device)
    policy.eval()
    return policy, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="can")
    parser.add_argument("--n_rollouts", type=int, default=4)
    parser.add_argument("--n_envs", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=400)  # config değeri
    parser.add_argument("--test_start_seed", type=int, default=100000)  # config değeri
    parser.add_argument("--num_inference_steps", type=int, default=1)  # eval_together.py:36-45 (flow)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = PROJECT_DIR / "results" / "smoke" / f"rollout_{args.task}_envs{args.n_envs}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- policy ---
    ckpt = FD_DIR / "data" / "outputs" / f"train_flow_unet_visual_{args.task}_image" / "checkpoints" / "latest.ckpt"
    if not ckpt.is_file():
        sys.exit(f"HATA: policy checkpoint'i yok: {ckpt}")
    policy, cfg = load_policy(ckpt, device, args.num_inference_steps, out_dir)
    print(f"Policy yüklendi: {ckpt}")

    # --- logpZO ---
    det_path = PROJECT_DIR / "results" / "smoke" / f"logpzo_{args.task}_flow.ckpt"
    if not det_path.is_file():
        sys.exit(f"HATA: logpZO checkpoint'i yok: {det_path}")
    det = torch.load(det_path)
    logpzo = net_CFM.get_unet(det["in_dim"])
    logpzo.load_state_dict(det["model"])
    logpzo.to(device).eval()
    print(f"logpZO yüklendi: {det_path} ({det['epochs']} epoch)")

    # --- ortamlar ---
    # Checkpoint'teki cfg eğitim sırasındaki değerleri taşır (duman testinde max_steps
    # kısaltılmıştı); burada hepsi açıkça yeniden verilir.
    rc = cfg.task.env_runner
    rc._target_ = FD_RUNNER
    rc.n_train, rc.n_train_vis = 0, 0
    rc.n_test, rc.n_test_vis = args.n_rollouts, 0
    rc.n_envs = args.n_envs
    rc.max_steps = args.max_steps
    rc.test_start_seed = args.test_start_seed
    t_setup = time.time()
    runner = hydra.utils.instantiate(rc, output_dir=str(out_dir))
    print(f"{args.n_envs} paralel ortam kuruldu ({time.time() - t_setup:.1f} s). "
          f"CPU sayısı: {os.cpu_count()}, render: {os.environ.get('FD_RENDER_BACKEND', '?')}")

    env = runner.env
    n_envs = len(runner.env_fns)
    n_inits = len(runner.env_init_fn_dills)
    n_chunks = math.ceil(n_inits / n_envs)

    all_scores, all_success, all_steps = [], [], []
    t_policy, t_env = [], []
    t_start = time.time()
    for chunk in range(n_chunks):
        start, end = chunk * n_envs, min(n_inits, (chunk + 1) * n_envs)
        n_active = end - start
        init_fns = runner.env_init_fn_dills[start:end]
        init_fns += [runner.env_init_fn_dills[0]] * (n_envs - len(init_fns))
        env.call_each("run_dill_function", args_list=[(x,) for x in init_fns])
        obs = env.reset()
        policy.reset()

        scores, done, steps = [], False, 0
        while not done:
            obs_dict = dict_apply(dict(obs), lambda x: torch.from_numpy(x).to(device))
            t0 = time.time()
            with torch.no_grad():
                action_dict = policy.predict_action(obs_dict)
                score = elb.logpZO_UQ(logpzo, action_dict["global_cond"], task_name=args.task)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            action = action_dict["action"].detach().cpu().numpy()
            if not np.all(np.isfinite(action)):
                raise RuntimeError("Aksiyonda NaN/Inf var")
            if runner.abs_action:
                action = runner.undo_transform_action(action)
            obs, _, done, _ = env.step(action)
            t2 = time.time()
            done = np.all(done)
            scores.append(score.cpu().numpy())
            steps += action.shape[1]
            t_policy.append(t1 - t0)
            t_env.append(t2 - t1)

        rewards = env.call("get_attr", "reward")[:n_active]
        all_success += [float(np.max(r)) for r in rewards]
        all_scores += list(np.stack(scores, axis=1)[:n_active])  # (n_active, sorgu)
        all_steps.append(steps)
        print(f"chunk {chunk + 1}/{n_chunks}: {steps} adım, başarı {all_success[-n_active:]}, "
              f"geçen {time.time() - t_start:.0f} s", flush=True)
    elapsed = time.time() - t_start
    env.reset()
    env.close()

    # Skor dizilerini ortak uzunluğa getir: kısa kalanlar son değerle uzatılır.
    n_q = max(len(s) for s in all_scores)
    scores_arr = np.stack([np.pad(s, (0, n_q - len(s)), mode="edge") for s in all_scores])

    summary = {
        "task": args.task,
        "n_rollouts": args.n_rollouts,
        "n_envs": args.n_envs,
        "cpu_count": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "render_backend": os.environ.get("FD_RENDER_BACKEND"),
        "max_steps": args.max_steps,
        "success_rate": float(np.mean(all_success)),
        "elapsed_s": elapsed,
        "rollouts_per_hour": args.n_rollouts / elapsed * 3600,
        "policy_plus_score_s_median": float(np.median(t_policy)),
        "env_step_8_actions_s_median": float(np.median(t_env)),
        "queries": len(t_policy),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(out_dir / "scores.npz", scores=scores_arr, success=np.array(all_success))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(n_q) * 8
    for s, ok in zip(scores_arr, all_success):
        ax.plot(x, s, color="tab:blue" if ok else "tab:red", alpha=0.7)
    ax.set_xlabel("Simülatör adımı")
    ax.set_ylabel("logpZO skoru")
    ax.set_title(f"Duman testi ({args.task}): mavi başarı, kırmızı hata")
    fig.tight_layout()
    fig.savefig(out_dir / "scores.png", dpi=120)

    print("\n===== Özet =====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"Çıktılar: {out_dir}")


if __name__ == "__main__":
    main()
