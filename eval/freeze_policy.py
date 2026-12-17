"""Faz 2: daraltma sonucundan en iyi checkpoint'i seç, pilot_confirm'de değerlendir, dondur.

1. results/phase2/eval/<run>/pilot_select/ altındaki ilk N_PILOT seed'i tamamlanmış checkpoint'ler
   sıralanır (başarı oranı, Wilson alt sınırı, eşitlikte erken epoch). Seçim yalnız pilot_select'e bakar.
2. Seçilen checkpoint pilot_confirm'ün ilk N_CONFIRM seed'inde değerlendirilir (eval_checkpoints.Evaluator).
   Raporlanan başarı oranı budur; seçimde kullanılan seed'lerle kesişmez.
3. Checkpoint results/policy/square_flow.ckpt'e kopyalanır, sha256 kaynakla karşılaştırılır.
4. results/policy.json: hash, kaynak yol ve epoch, cfg (checkpoint'teki), eğitim override'ları,
   inference adımı, select/confirm başarı oranları ve Wilson aralıkları, seed aralıkları, platform, commit'ler.
Var olan policy.json farklı bir checkpoint'e işaret ediyorsa --force olmadan durur.

Kullanım (proje kökünden):
  bash colab/run.sh python eval/freeze_policy.py --run_dir results/phase2/train_seed42 --n_pilot 100 --n_confirm 100
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from configs.splits import get_seeds, load_splits  # noqa: E402
from eval.eval_checkpoints import (Evaluator, ckpt_epoch, eval_dir, list_checkpoints,  # noqa: E402
                                   rank_key, read_rows, summarize)

POLICY_DIR = PROJECT_DIR / "results" / "policy"
POLICY_JSON = PROJECT_DIR / "results" / "policy.json"


def sha256(path, bufsize=2 ** 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_head(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--n_pilot", type=int, default=100)
    p.add_argument("--n_confirm", type=int, default=100)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--name", default="square_flow")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (PROJECT_DIR / run_dir).resolve()

    # 1. seçim (yalnız pilot_select, ilk n_pilot seed'i tamam olanlar)
    sel_seeds = get_seeds("pilot_select", args.n_pilot)
    items = []
    for c in list_checkpoints(run_dir):
        s = summarize(read_rows(eval_dir(run_dir, "pilot_select", c)), sel_seeds)
        if s["complete"]:
            items.append({"ckpt": c, "epoch": ckpt_epoch(c), "summary": s})
    if not items:
        sys.exit(f"HATA: pilot_select'te {args.n_pilot} seed'i tamamlanmış checkpoint yok. "
                 "Önce eval_checkpoints.py narrow.")
    items.sort(key=rank_key)
    best = items[0]
    print("Aday checkpoint'ler (pilot_select, {} seed):".format(args.n_pilot))
    for it in items:
        s = it["summary"]
        print(f"  {it['ckpt'].name}: {s['success_rate']:.3f} [{s['wilson95'][0]:.3f}, {s['wilson95'][1]:.3f}]")
    print(f"Seçilen: {best['ckpt'].name}")

    dst = POLICY_DIR / f"{args.name}.ckpt"
    if POLICY_JSON.is_file() and not args.force:
        old = json.loads(POLICY_JSON.read_text())
        if old.get("source_checkpoint") != str(best["ckpt"]):
            sys.exit(f"HATA: {POLICY_JSON} başka bir checkpoint'i dondurmuş ({old.get('source_checkpoint')}). "
                     "Bilerek değiştiriyorsanız --force.")

    # 2. onay değerlendirmesi
    conf_seeds = get_seeds("pilot_confirm", args.n_confirm)
    sys.path.insert(0, str(PROJECT_DIR / "third_party" / "FAIL-Detect"))
    ev = Evaluator(best["ckpt"], args.n_envs, run_dir)
    try:
        conf = ev.evaluate(best["ckpt"], "pilot_confirm", conf_seeds)
    finally:
        ev.close()
    if not conf["complete"]:
        sys.exit("HATA: pilot_confirm değerlendirmesi eksik kaldı")

    # 3. kopya ve hash
    src_hash = sha256(best["ckpt"])
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    if not (dst.is_file() and sha256(dst) == src_hash):
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(best["ckpt"], tmp)
        os.replace(tmp, dst)
    dst_hash = sha256(dst)
    if dst_hash != src_hash:
        sys.exit(f"HATA: kopyanın hash'i kaynakla uyuşmuyor ({dst_hash} != {src_hash})")

    # 4. policy.json
    import dill
    import torch
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    payload = torch.load(open(dst, "rb"), pickle_module=dill, map_location="cpu")
    cfg = OmegaConf.to_container(payload["cfg"], resolve=False)
    epoch_payload = dill.loads(payload["pickles"]["epoch"]) if "epoch" in payload["pickles"] else None
    del payload
    sessions_file = run_dir / "phase2_sessions.jsonl"
    sessions = [json.loads(l) for l in sessions_file.read_text().splitlines() if l.strip()] \
        if sessions_file.is_file() else []
    latest_json = run_dir / "checkpoints" / "latest.json"
    splits = load_splits()["splits"]
    sel = best["summary"]
    policy = {
        "task": "square",
        "policy_type": "flow",
        "frozen_checkpoint": str(dst),
        "sha256": dst_hash,
        "source_checkpoint": str(best["ckpt"]),
        "epoch_completed": best["epoch"],
        "epoch_in_payload": epoch_payload,
        "num_inference_steps": ev.pl.FLOW_INFERENCE_STEPS,
        "inference_steps_source": "UQ_test/eval_together.py:36-45 (flow)",
        "select": {"split": "pilot_select", "seed_range": [sel_seeds[0], sel_seeds[-1] + 1],
                   "n": sel["n"], "successes": sel["successes"], "success_rate": sel["success_rate"],
                   "wilson95": sel["wilson95"], "n_candidates": len(items),
                   "candidates": {it["ckpt"].name: it["summary"]["success_rate"] for it in items}},
        "confirm": {"split": "pilot_confirm", "seed_range": [conf_seeds[0], conf_seeds[-1] + 1],
                    "n": conf["n"], "successes": conf["successes"], "success_rate": conf["success_rate"],
                    "wilson95": conf["wilson95"], "done_question": conf["done_question"]},
        "reported_success_rate": conf["success_rate"],
        "reported_note": "Raporlanan oran pilot_confirm'dendir; pilot_select seçim için kullanıldı.",
        "split_ranges": {k: list(v) for k, v in splits.items()},
        "training": {
            "run_dir": str(run_dir),
            "target_epochs": json.loads(latest_json.read_text()).get("target_epochs") if latest_json.is_file() else None,
            "sessions": [{"start": s.get("start"), "overrides": s.get("overrides"), "args": s.get("args"),
                          "project_commit": s.get("project_commit")} for s in sessions],
        },
        "eval_platform": {"gpu": conf.get("gpu"), "cpu_count": conf.get("cpu_count"),
                          "render_backend": conf.get("render_backend"), "n_envs": conf.get("n_envs")},
        "cfg": cfg,
        "project_commit": git_head(PROJECT_DIR),
        "fail_detect_commit": git_head(PROJECT_DIR / "third_party" / "FAIL-Detect"),
        "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    POLICY_JSON.write_text(json.dumps(policy, indent=2, default=str))
    print(f"\nDonduruldu: {dst}\n  sha256 {dst_hash}\n  pilot_select {sel['success_rate']:.3f} (n={sel['n']}), "
          f"pilot_confirm {conf['success_rate']:.3f} [{conf['wilson95'][0]:.3f}, {conf['wilson95'][1]:.3f}] "
          f"(n={conf['n']})\nYazıldı: {POLICY_JSON}")


if __name__ == "__main__":
    main()
