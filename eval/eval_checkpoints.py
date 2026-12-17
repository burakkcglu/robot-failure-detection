"""Faz 2: policy checkpoint'lerini pilot seed'lerde değerlendirme (iki aşamalı) ve done sorusu.

Alt komutlar:
  plan   : değerlendirilecek checkpoint'ler, aşama başına ve toplam rollout sayısı, tahmini süre.
           Hiçbir şey çalıştırmaz. Diğer alt komutlar da işe başlamadan önce aynı planı yazar.
  screen : run_dir/checkpoints/epoch=*.ckpt'lerin hepsi, pilot_select'in ilk N_SCREEN seed'i.
  narrow : tarama sonucuna göre en iyi TOP_M checkpoint, pilot_select'in ilk N_PILOT seed'i
           (taramadaki seed'ler yeniden kullanılır, sadece eksikler koşulur).
  (pilot_confirm değerlendirmesi eval/freeze_policy.py'de.)

Her checkpoint ve split için:
  results/phase2/eval/<run>/<split>/<ckpt>/rollouts.csv   rollout başına bir satır, her grup sonrası eklenir
  results/phase2/eval/<run>/<split>/<ckpt>/summary.json   başarı oranı, Wilson aralığı, done istatistikleri
Var olan seed'ler atlanır, yani yarıda kalan değerlendirme aynı komutla devam eder.

Done sorusu: rollout bitince her ortamın MultiStepWrapper'ındaki simülatör adımı bazlı reward ve done
listeleri okunur (runner'ın kendisi de reward'ı böyle okuyor, robomimic_image_runner_FAIL-Detect.py:486).
  success_step : reward'ın ilk 1 olduğu adım (1 tabanlı), yoksa boş
  done_step    : done'ın ilk True olduğu adım. MultiStepWrapper max_steps'te done'ı kendisi True yapar
                 (multistep_wrapper.py:113-116); done_step < max_steps ise done ortamdan gelmiştir.
  done_at_success : done_step == success_step

Policy: collect/policy_load.load_policy (EMA, flow için 1 inference adımı, eval_together.py:36-45).
Kullanım (proje kökünden):
  bash colab/run.sh python eval/eval_checkpoints.py plan   --run_dir results/phase2/train_seed42
  bash colab/run.sh python eval/eval_checkpoints.py screen --run_dir results/phase2/train_seed42 --n_screen 20
  bash colab/run.sh python eval/eval_checkpoints.py narrow --run_dir results/phase2/train_seed42 --top_m 3 --n_pilot 100
"""
import argparse
import csv
import datetime
import json
import math
import os
import pathlib
import re
import sys
import time

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from configs.splits import get_seeds  # noqa: E402
from eval.metrics import wilson_interval  # noqa: E402

FAZ1_ROLLOUTS_PER_HOUR = 154.8  # ROADMAP Faz 1: Can, T4, 8 vCPU, 8 ortam, OSMesa, 400 adım
MAX_STEPS = 400
FIELDS = ["seed", "success", "max_reward", "success_step", "done_step", "n_steps", "done_at_success",
          "n_queries", "chunk_first_seed", "chunk_wall_s", "n_envs"]


# ---------------------------------------------------------------- yardımcılar
def ckpt_epoch(path):
    m = re.search(r"epoch=(\d+)", pathlib.Path(path).name)
    return int(m.group(1)) if m else None


def list_checkpoints(run_dir):
    ckpts = sorted((pathlib.Path(run_dir) / "checkpoints").glob("epoch=*.ckpt"), key=ckpt_epoch)
    if not ckpts:
        sys.exit(f"HATA: {run_dir}/checkpoints altında epoch=*.ckpt yok")
    return ckpts


def eval_dir(run_dir, split, ckpt):
    return PROJECT_DIR / "results" / "phase2" / "eval" / pathlib.Path(run_dir).name / split / pathlib.Path(ckpt).stem


def read_rows(d):
    f = d / "rollouts.csv"
    if not f.is_file():
        return {}
    with open(f, newline="") as fh:
        return {int(r["seed"]): r for r in csv.DictReader(fh)}


def summarize(rows, seeds):
    """seeds içindeki satırlardan özet. Eksik seed varsa n küçük olur (complete=False)."""
    rs = [rows[s] for s in seeds if s in rows]
    n = len(rs)
    k = sum(int(r["success"]) for r in rs)
    lo, hi = wilson_interval(k, n)
    succ = [r for r in rs if int(r["success"])]
    done_at_succ = sum(r["done_at_success"] == "1" for r in succ)
    done_early = sum(bool(r["done_step"]) and int(r["done_step"]) < MAX_STEPS for r in rs)
    walls = {r["chunk_first_seed"]: float(r["chunk_wall_s"]) for r in rs}   # grup başına bir süre
    total_wall = sum(walls.values())
    return {
        "n": n, "n_requested": len(seeds), "complete": n == len(seeds),
        "successes": k, "success_rate": k / n if n else None,
        "wilson95": [lo, hi],
        "done_question": {
            "successes": len(succ),
            "successes_with_done_at_success_step": done_at_succ,
            "rollouts_with_done_before_max_steps": done_early,
            "max_steps": MAX_STEPS,
        },
        "measured_rollouts_per_hour": n / total_wall * 3600 if total_wall > 0 else None,
    }


def rank_key(item):
    """En iyi önce: başarı oranı, sonra Wilson alt sınırı, eşitlikte erken epoch."""
    s = item["summary"]
    return (-(s["success_rate"] or 0), -(s["wilson95"][0] if s["n"] else 0), item["epoch"])


def measured_rph(run_dir):
    vals = []
    base = PROJECT_DIR / "results" / "phase2" / "eval" / pathlib.Path(run_dir).name
    for f in base.glob("*/*/summary.json"):
        v = json.loads(f.read_text()).get("measured_rollouts_per_hour")
        if v:
            vals.append(v)
    return (sorted(vals)[len(vals) // 2], f"ölçülen (bu koşunun {len(vals)} değerlendirmesinin medyanı)") if vals \
        else (FAZ1_ROLLOUTS_PER_HOUR, "TAHMİN: Faz 1 Can ölçümü (T4, 8 ortam); Square için doğrulanmadı")


def print_plan(args, ckpts):
    sel_screen = get_seeds("pilot_select", args.n_screen)
    get_seeds("pilot_select", args.n_pilot)      # aralık yetmezse burada durur
    get_seeds("pilot_confirm", args.n_confirm)
    todo_screen = sum(len([s for s in sel_screen if s not in read_rows(eval_dir(args.run_dir, "pilot_select", c))])
                      for c in ckpts)
    m = min(args.top_m, len(ckpts))
    narrow = m * max(0, args.n_pilot - args.n_screen)
    total = todo_screen + narrow + args.n_confirm
    rph, src = measured_rph(args.run_dir)
    print("===== Değerlendirme planı =====")
    print(f"checkpoint'ler ({len(ckpts)}): {', '.join(c.name for c in ckpts)}")
    print(f"tarama  : {len(ckpts)} x {args.n_screen} seed (pilot_select)  -> kalan {todo_screen} rollout")
    print(f"daraltma: en iyi {m} x {args.n_pilot} seed (taramadakiler hariç) -> en fazla {narrow} rollout")
    print(f"onay    : 1 x {args.n_confirm} seed (pilot_confirm, freeze_policy.py) -> {args.n_confirm} rollout")
    print(f"toplam  : en fazla {total} rollout")
    print(f"verim   : {rph:.1f} rollout/saat [{src}]")
    print(f"süre    : tarama ~{todo_screen / rph:.1f} sa, daraltma ~{narrow / rph:.1f} sa, "
          f"onay ~{args.n_confirm / rph:.1f} sa, toplam ~{total / rph:.1f} sa (tahmin)")
    print(f"paralel ortam: {args.n_envs}, CPU: {os.cpu_count()}")
    print("================================", flush=True)


# ---------------------------------------------------------------- değerlendirme
class Evaluator:
    """Ortamları bir kez kurar (AsyncVectorEnv fork'u pahalı), checkpoint'leri sırayla değerlendirir."""

    def __init__(self, first_ckpt, n_envs, run_dir):
        import torch
        from collect import policy_load
        self.torch = torch
        self.pl = policy_load
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.n_envs = n_envs
        self.run_dir = pathlib.Path(run_dir)
        self.tmp_out = PROJECT_DIR / "results" / "phase2" / "eval" / "_runner_tmp"
        self.tmp_out.mkdir(parents=True, exist_ok=True)
        # Ortamlar ilk checkpoint'in cfg'iyle kurulur; bütün checkpoint'ler aynı config'ten gelir.
        _, cfg, _ = policy_load.load_policy(first_ckpt, "cpu", self.tmp_out)
        self.cfg = cfg
        self.runner = None
        self.runner_range = None

    def _ensure_runner(self, seeds):
        lo, hi = min(seeds), max(seeds) + 1
        if self.runner is not None and self.runner_range[0] <= lo and hi <= self.runner_range[1]:
            return
        if self.runner is not None:
            self.runner.env.close()
        t0 = time.time()
        self.runner = self.pl.make_runner(self.cfg, lo, hi - lo, self.n_envs, self.tmp_out, MAX_STEPS)
        self.runner_range = (lo, hi)
        self.seed_to_init = dict(zip(self.runner.env_seeds, self.runner.env_init_fn_dills))
        print(f"{self.n_envs} paralel ortam kuruldu ({time.time() - t0:.1f} s), seed aralığı [{lo}, {hi}), "
              f"render: {os.environ.get('FD_RENDER_BACKEND', '?')}", flush=True)

    def evaluate(self, ckpt, split, seeds):
        """Eksik seed'leri koşar, rollouts.csv'ye ekler, summary.json yazar. Özeti döndürür."""
        import numpy as np
        from diffusion_policy.common.pytorch_util import dict_apply
        torch = self.torch
        out = eval_dir(self.run_dir, split, ckpt)
        out.mkdir(parents=True, exist_ok=True)
        rows = read_rows(out)
        todo = [s for s in seeds if s not in rows]
        print(f"\n>>> {pathlib.Path(ckpt).name} / {split}: {len(seeds)} seed, {len(seeds) - len(todo)} hazır, "
              f"{len(todo)} koşulacak", flush=True)
        if todo:
            self._ensure_runner(todo)
            policy, _, _ = self.pl.load_policy(ckpt, self.device, out)
            env, n_envs = self.runner.env, self.n_envs
            csv_path = out / "rollouts.csv"
            new_file = not csv_path.is_file()
            with open(csv_path, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new_file:
                    w.writeheader()
                for start in range(0, len(todo), n_envs):
                    chunk = todo[start:start + n_envs]
                    init_fns = [self.seed_to_init[s] for s in chunk]
                    init_fns += [init_fns[0]] * (n_envs - len(init_fns))   # dolgu, kaydedilmez
                    torch.manual_seed(1103 + chunk[0])
                    np.random.seed(1103 + chunk[0])
                    t0 = time.time()
                    env.call_each("run_dill_function", args_list=[(x,) for x in init_fns])
                    obs = env.reset()
                    policy.reset()
                    done, n_q = False, 0
                    while not done:
                        obs_dict = dict_apply(dict(obs), lambda x: torch.from_numpy(x).to(self.device))
                        with torch.no_grad():
                            action = policy.predict_action(obs_dict)["action"].detach().cpu().numpy()
                        if not np.all(np.isfinite(action)):
                            raise RuntimeError("Aksiyonda NaN/Inf var")
                        if self.runner.abs_action:
                            action = self.runner.undo_transform_action(action)
                        obs, _, done, _ = env.step(action)
                        done = np.all(done)
                        n_q += 1
                    wall = time.time() - t0
                    rewards = env.call("get_attr", "reward")
                    dones = env.call("get_attr", "done")
                    for i, seed in enumerate(chunk):
                        r = np.asarray(rewards[i], dtype=float)
                        d = np.asarray(dones[i], dtype=bool)
                        succ_idx = np.flatnonzero(r >= 1.0 - 1e-6)
                        done_idx = np.flatnonzero(d)
                        success_step = int(succ_idx[0]) + 1 if len(succ_idx) else None
                        done_step = int(done_idx[0]) + 1 if len(done_idx) else None
                        row = {"seed": seed, "success": int(success_step is not None),
                               "max_reward": float(r.max()) if len(r) else 0.0,
                               "success_step": success_step if success_step else "",
                               "done_step": done_step if done_step else "",
                               "n_steps": len(r),
                               "done_at_success": int(success_step is not None and done_step == success_step),
                               "n_queries": math.ceil(len(r) / self.runner.n_action_steps),
                               "chunk_first_seed": chunk[0], "chunk_wall_s": round(wall, 2),
                               "n_envs": n_envs}
                        w.writerow(row)
                        rows[seed] = {k: str(v) for k, v in row.items()}
                    fh.flush()
                    k = sum(int(rows[s]["success"]) for s in chunk)
                    print(f"  grup {start // n_envs + 1}/{math.ceil(len(todo) / n_envs)}: seed {chunk[0]}..{chunk[-1]}, "
                          f"başarı {k}/{len(chunk)}, {wall:.0f} s, {n_q} sorgu", flush=True)
            del policy
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        s = summarize(rows, seeds)
        s.update({"checkpoint": str(ckpt), "epoch_from_name": ckpt_epoch(ckpt), "split": split,
                  "seed_first": seeds[0], "seed_last": seeds[-1],
                  "num_inference_steps": self.pl.FLOW_INFERENCE_STEPS, "n_envs": self.n_envs,
                  "cpu_count": os.cpu_count(),
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "render_backend": os.environ.get("FD_RENDER_BACKEND"),
                  "time": datetime.datetime.now().isoformat(timespec="seconds")})
        (out / "summary.json").write_text(json.dumps(s, indent=2))
        print(f"  => başarı {s['successes']}/{s['n']} = {s['success_rate']:.3f}, "
              f"Wilson95 [{s['wilson95'][0]:.3f}, {s['wilson95'][1]:.3f}] | "
              f"done başarıda: {s['done_question']['successes_with_done_at_success_step']}/"
              f"{s['done_question']['successes']}", flush=True)
        return s

    def close(self):
        if self.runner is not None:
            self.runner.env.close()


def screen_ranking(run_dir, ckpts, n_screen):
    seeds = get_seeds("pilot_select", n_screen)
    items = []
    for c in ckpts:
        s = summarize(read_rows(eval_dir(run_dir, "pilot_select", c)), seeds)
        if not s["complete"]:
            sys.exit(f"HATA: {c.name} taraması eksik ({s['n']}/{n_screen}). Önce 'screen' çalıştırın.")
        items.append({"ckpt": c, "epoch": ckpt_epoch(c), "summary": s})
    return sorted(items, key=rank_key)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["plan", "screen", "narrow"])
    p.add_argument("--run_dir", required=True)
    p.add_argument("--n_screen", type=int, default=20)
    p.add_argument("--n_pilot", type=int, default=100)
    p.add_argument("--top_m", type=int, default=3)
    p.add_argument("--n_confirm", type=int, default=100)
    p.add_argument("--n_envs", type=int, default=8)
    args = p.parse_args()
    if args.n_pilot < args.n_screen:
        sys.exit("HATA: --n_pilot, --n_screen'den küçük olamaz")
    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (PROJECT_DIR / run_dir).resolve()
    args.run_dir = str(run_dir)
    ckpts = list_checkpoints(run_dir)
    print_plan(args, ckpts)
    if args.command == "plan":
        return

    sys.path.insert(0, str(PROJECT_DIR / "third_party" / "FAIL-Detect"))
    ev = Evaluator(ckpts[0], args.n_envs, run_dir)
    try:
        if args.command == "screen":
            seeds = get_seeds("pilot_select", args.n_screen)
            for c in ckpts:
                ev.evaluate(c, "pilot_select", seeds)
            ranking = screen_ranking(run_dir, ckpts, args.n_screen)
            title = f"Tarama sıralaması (pilot_select, {args.n_screen} seed)"
        else:
            ranking = screen_ranking(run_dir, ckpts, args.n_screen)
            seeds = get_seeds("pilot_select", args.n_pilot)
            top = ranking[:args.top_m]
            print("Daraltmaya girenler: " + ", ".join(f"{t['ckpt'].name} ({t['summary']['success_rate']:.2f})"
                                                     for t in top))
            ranking = []
            for t in top:
                s = ev.evaluate(t["ckpt"], "pilot_select", seeds)
                ranking.append({"ckpt": t["ckpt"], "epoch": t["epoch"], "summary": s})
            ranking.sort(key=rank_key)
            title = f"Daraltma sıralaması (pilot_select, {args.n_pilot} seed)"
    finally:
        ev.close()

    print(f"\n===== {title} =====")
    for i, it in enumerate(ranking, 1):
        s = it["summary"]
        print(f"{i}. {it['ckpt'].name}: {s['successes']}/{s['n']} = {s['success_rate']:.3f} "
              f"[{s['wilson95'][0]:.3f}, {s['wilson95'][1]:.3f}]")
    out = PROJECT_DIR / "results" / "phase2" / "eval" / run_dir.name / f"ranking_{args.command}.json"
    out.write_text(json.dumps([{"checkpoint": str(it["ckpt"]), "epoch": it["epoch"], **it["summary"]}
                               for it in ranking], indent=2))
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
