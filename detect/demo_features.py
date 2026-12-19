"""Yazarların logpZO'sunun eğitim verisi: demolardaki son 2 gözlemin policy özellikleri.

FAIL-Detect'teki save_data.py ile aynı veri (policy'nin eğitim kümesindeki bütün pencereler), bizim
dondurulmuş policy'mizle. Çıktı: results/scores/demo_cond.npz

  bash colab/run.sh python detect/demo_features.py
"""
import json
import os
import pathlib
import sys

import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

OUT = PROJECT_DIR / "results" / "scores" / "demo_cond.npz"


def main():
    frozen = json.loads((PROJECT_DIR / "results" / "policy.json").read_text())
    if OUT.is_file():
        with np.load(OUT) as z:
            if str(z["policy_sha256"]) != frozen["sha256"]:
                sys.exit(f"HATA: {OUT} başka bir policy ile üretilmiş; silip yeniden çalıştırın.")
            print(f"Hazır: {OUT} {z['cond'].shape}")
        return

    import hydra
    import torch
    from collect.collect_rollouts import encode
    from collect.policy_load import dataset_path, load_policy
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tmp_out = PROJECT_DIR / "results" / "scores" / "_tmp"
    tmp_out.mkdir(parents=True, exist_ok=True)
    policy, cfg, _ = load_policy(frozen["frozen_checkpoint"], device, tmp_out, frozen["num_inference_steps"])
    cfg.task.dataset.dataset_path = str(dataset_path("square"))
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)
    out = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            obs = {k: v[:, :policy.n_obs_steps].to(device) for k, v in batch["obs"].items()}
            out.append(encode(policy, obs).flatten(1).cpu().numpy())
            if i % 50 == 0:
                print(f"  {i}/{len(loader)} grup", flush=True)
    cond = np.concatenate(out).astype(np.float32)
    if cond.shape[1] != 274 or not np.isfinite(cond).all():
        sys.exit(f"HATA: beklenmeyen özellikler, şekil {cond.shape}, sonlu: {np.isfinite(cond).all()}")
    tmp = OUT.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, cond=cond, policy_sha256=frozen["sha256"])
    os.replace(tmp, OUT)
    print(f"Yazıldı: {OUT} {cond.shape}")


if __name__ == "__main__":
    main()
