"""Faz 2: Square flow policy eğitimi (repodaki train.py + workspace), bizim tarafta yamalarla.

third_party/ içinde hiçbir dosya değiştirilmez. Bu launcher repodaki train.py'yi (runpy ile __main__ olarak) çalıştırır;
çalıştırmadan önce workspace modülünde (train_diffusion_unet_hybrid_workspace) üç şeyi değiştirir:

1. get_scheduler: cosine LR'nin toplam adımı her zaman  len(train_loader) * TARGET_EPOCHS.
   Repoda bu değer cfg.training.num_epochs'tan hesaplanıyor (:88-97) ve resume, num_epochs kadar
   DAHA eğitiyor (yerel sayaç, :153). Kalan epoch'u num_epochs olarak verince LR eğrisi bozulurdu;
   yama sayesinde num_epochs = bu oturumda koşulacak epoch, LR eğrisi ise hedefe göre sabit.
2. Epoch sonu kancası (JsonLogger.log sarmalanır; epoch sonu kaydı 'val_loss' içeren tek kayıttır,
   bu yüzden training.val_every=1 zorunlu):
     - epoch süresi (kayıt süresi hariç)
     - checkpoint kaydı: KEEP_EVERY'de bir checkpoints/epoch=XXXX.ckpt (XXXX = tamamlanan epoch
       sayısı, silinmez), LATEST_EVERY'de bir ve oturumun son epoch'unda checkpoints/latest.ckpt.
       Kayıt sırasında payload'a epoch+1 ve global_step+1 yazılır (workspace bunları kancadan hemen
       sonra artırıyor), böylece resume son epoch'u tekrar eğitmez. Yazma .tmp + os.replace ile
       atomik; yanına latest.json (epoch, hedef, seed) yazılır.
     - doğrulama: LR = kapalı form cosine+warmup(adım, warmup, len*TARGET); scheduler adımı =
       global_step+1. Uyuşmazlıkta eğitim açık bir mesajla durur.
   Repodaki kendi checkpoint kaydı kapatılır (save_last_ckpt=false, topk.k=0), böylece
   test_mean_score'a hiç bakılmaz (Faz 1'deki KeyError tekrar olmaz).
3. Eğitim içi rollout: epoch 0'da her zaman bir rollout var (epoch % rollout_every == 0, :214).
   Varsayılan (--rollout_every 0) bunu 1 ortam / 1 test / 8 adıma indirir ve sonra hiç rollout
   yapmaz. --rollout_every N verilirse N epoch'ta bir --n_test rollout (sadece izleme; checkpoint
   seçimi yine pilot seed'lerde, eval/eval_checkpoints.py ile).

Modlar:
  train  : RUN_DIR'de resume açık. latest.json'dan tamamlanan epoch okunur, kalan epoch koşulur
           (--max_epochs_session ile oturum başına sınırlanabilir). Hedefe ulaşılmışsa çıkar.
  timing : yeni bir dizinde, resume kapalı, --num_epochs (3-5) epoch. Sonuç
           results/phase2_epoch_timing.json'a EKLENİR (GPU başına ayrı kayıt). Son epoch'ta bir
           checkpoint hem Drive'a hem yerel diske yazılır; boyut ve süreler kaydedilir.

Kullanım: colab/train_policy.sh üzerinden (ayarlar orada).
"""
import argparse
import datetime
import json
import math
import os
import pathlib
import runpy
import shutil
import statistics
import subprocess
import sys
import time

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
FD_DIR = PROJECT_DIR / "third_party" / "FAIL-Detect"
CONFIG_PATH = FD_DIR / "diffusion_policy" / "configs_robomimic"
CONFIG_NAME = "image_square_ph_visual_flow_policy_cnn.yaml"
DATASET = PROJECT_DIR / "data" / "robomimic" / "datasets" / "square" / "ph" / "image_abs.hdf5"
NEVER = 10 ** 6  # rollout_every / checkpoint_every için "bir daha asla" (yalnız epoch 0)


def die(msg):
    print(f"\nHATA: {msg}", flush=True)
    sys.exit(1)


def git_head(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def cosine_lambda(step, warmup, total, num_cycles=0.5):
    """diffusers 0.11.1 get_cosine_schedule_with_warmup'taki lr_lambda'nın aynısı (kontrol için)."""
    if step < warmup:
        return float(step) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total - warmup))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))


def read_progress(ckpt_dir):
    """latest.json'dan (yoksa latest.ckpt'den) tamamlanan epoch ve kayıtlı ayarlar."""
    side = ckpt_dir / "latest.json"
    if side.is_file():
        return json.loads(side.read_text())
    ckpt = ckpt_dir / "latest.ckpt"
    if not ckpt.is_file():
        return None
    import dill
    import torch
    payload = torch.load(ckpt.open("rb"), pickle_module=dill, map_location="cpu")
    return {"epoch": dill.loads(payload["pickles"]["epoch"]), "target_epochs": None, "seed": None}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "timing"], required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--target_epochs", type=int, required=True,
                   help="LR eğrisinin ve eğitimin hedef epoch sayısı (timing'de de LR buna göre)")
    p.add_argument("--num_epochs", type=int, default=4, help="timing: koşulacak epoch")
    p.add_argument("--max_epochs_session", type=int, default=0, help="train: oturum başına üst sınır (0: yok)")
    p.add_argument("--keep_every", type=int, default=50)
    p.add_argument("--latest_every", type=int, default=5)
    p.add_argument("--rollout_every", type=int, default=0)
    p.add_argument("--n_test", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--timing_json", default=str(PROJECT_DIR / "results" / "phase2_epoch_timing.json"))
    p.add_argument("--local_tmp", default="/content/phase2_ckpt_local_test")
    p.add_argument("--allow_target_change", action="store_true")
    args, hydra_extra = p.parse_known_args()
    if args.keep_every < 1 or args.latest_every < 1:
        die("--keep_every ve --latest_every en az 1 olmalı")
    return args, hydra_extra


def main():
    args, hydra_extra = parse_args()
    run_dir = pathlib.Path(args.run_dir).resolve()
    ckpt_dir = run_dir / "checkpoints"
    if not DATASET.is_file():
        die(f"Square veri seti yok: {DATASET}. Önce: bash colab/download_data.sh square")
    zarr_existed = pathlib.Path(str(DATASET) + ".zarr.zip").exists()

    # ---------- bu oturumda kaç epoch ----------
    done_epochs = 0
    if args.mode == "timing":
        if ckpt_dir.exists() and any(ckpt_dir.iterdir()):
            die(f"timing dizini boş değil: {run_dir}. Her timing koşusu yeni bir dizin kullanır.")
        n_run = args.num_epochs
        if n_run > args.target_epochs:
            die("--num_epochs, --target_epochs'tan büyük olamaz")
    else:
        prog = read_progress(ckpt_dir)
        if prog is not None:
            done_epochs = int(prog["epoch"])
            if prog.get("target_epochs") not in (None, args.target_epochs) and not args.allow_target_change:
                die(f"Bu koşu target_epochs={prog['target_epochs']} ile başlamış, şimdi {args.target_epochs} "
                    "verildi. LR eğrisi değişir. Bilerek yapıyorsanız --allow_target_change.")
            if prog.get("seed") not in (None, args.seed):
                die(f"Bu koşu seed={prog['seed']} ile başlamış, şimdi {args.seed} verildi.")
            print(f"Devam: {done_epochs} epoch tamamlanmış ({ckpt_dir / 'latest.ckpt'})")
        remaining = args.target_epochs - done_epochs
        if remaining <= 0:
            print(f"Hedefe ulaşılmış ({done_epochs}/{args.target_epochs} epoch). Eğitilecek bir şey yok.")
            return
        n_run = remaining if args.max_epochs_session <= 0 else min(remaining, args.max_epochs_session)
    last_epoch_this_session = done_epochs + n_run  # tamamlanan epoch sayısı olarak
    print(f"Bu oturumda {n_run} epoch: {done_epochs} -> {last_epoch_this_session} (hedef {args.target_epochs})")

    # ---------- hydra komut satırı ----------
    if args.rollout_every > 0:
        rollout_every, n_test, max_steps = args.rollout_every, args.n_test, 400
    else:
        rollout_every, n_test, max_steps = NEVER, 1, 8   # yalnız epoch 0, en ucuz hali
    overrides = [
        f"hydra.run.dir={run_dir}",
        f"training.seed={args.seed}", "training.device=cuda:0",
        f"training.resume={args.mode == 'train'}",
        f"training.num_epochs={n_run}",
        f"training.rollout_every={rollout_every}", f"training.checkpoint_every={rollout_every}",
        "training.val_every=1", "training.gradient_accumulate_every=1",
        "checkpoint.topk.k=0", "checkpoint.save_last_ckpt=false", "checkpoint.save_last_snapshot=false",
        "logging.mode=offline",
        f"dataloader.num_workers={args.num_workers}", f"val_dataloader.num_workers={args.num_workers}",
        f"task.dataset_path={DATASET}", f"task.dataset.dataset_path={DATASET}",
        f"task.env_runner.dataset_path={DATASET}",
        "task.env_runner.n_train=0", "task.env_runner.n_train_vis=0",
        f"task.env_runner.n_test={n_test}", "task.env_runner.n_test_vis=0",
        f"task.env_runner.n_envs={min(n_test, os.cpu_count() or 1)}",
        f"task.env_runner.max_steps={max_steps}",
    ] + hydra_extra
    for o in hydra_extra:
        if o.split("=")[0].lstrip("+~") in ("training.val_every", "training.gradient_accumulate_every",
                                              "training.num_epochs", "training.lr_scheduler"):
            die(f"'{o}' bu launcher'da değiştirilemez (kanca ve LR kontrolü buna dayanıyor)")
    print("Hydra override'ları:\n  " + "\n  ".join(overrides), flush=True)

    # ---------- repo modüllerini yükle ve yama yap ----------
    os.chdir(FD_DIR)
    sys.path.insert(0, str(FD_DIR))
    import torch
    from torch.utils.data import DataLoader
    import diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace as ws_mod

    state = {
        "ws": None, "loaders": [], "sched": None, "sched_args": None,
        "t_loop_start": None, "t_last_end": None, "epochs": [], "saves": [], "lr_checks": [],
    }

    class RecordingDataLoader(DataLoader):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            state["loaders"].append(self)   # ilk oluşturulan: train, ikinci: val (workspace sırası)

    def patched_get_scheduler(name, optimizer, num_warmup_steps=None, num_training_steps=None, **kw):
        if str(name) != "cosine":
            raise RuntimeError(f"LR kontrolü yalnız cosine için yazıldı, config: {name}")
        n_batches = len(state["loaders"][0])
        repo_value = num_training_steps
        expected_repo = n_batches * n_run          # repodaki formül (gradient_accumulate_every=1)
        if repo_value != expected_repo:
            raise RuntimeError(f"Scheduler yaması: train loader tanınamadı (repo {repo_value}, "
                               f"beklenen {n_batches}*{n_run}={expected_repo})")
        ours = n_batches * args.target_epochs
        state["sched_args"] = {"name": str(name), "n_batches_per_epoch": n_batches,
                               "warmup": num_warmup_steps, "total_steps_patched": ours,
                               "total_steps_repo_would_use": repo_value,
                               "last_epoch_arg": kw.get("last_epoch")}
        print(f"[yama] LR: toplam adım {repo_value} (repo, num_epochs={n_run}) -> {ours} "
              f"(= {n_batches} batch x TARGET_EPOCHS {args.target_epochs}), warmup {num_warmup_steps}",
              flush=True)
        sched = orig_get_scheduler(name, optimizer, num_warmup_steps=num_warmup_steps,
                                   num_training_steps=ours, **kw)
        state["sched"] = sched
        return sched

    def fsync(path):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def save_ckpt(ws, path, kind):
        """Senkron, atomik kayıt; payload'a tamamlanan epoch yazılır. Süre ve boyut döner."""
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        ws.epoch += 1
        ws.global_step += 1
        try:
            t0 = time.time()
            ws.save_checkpoint(path=str(tmp), use_thread=False)
            t1 = time.time()
            fsync(tmp)
            t2 = time.time()
            os.replace(tmp, path)
        finally:
            ws.epoch -= 1
            ws.global_step -= 1
        rec = {"kind": kind, "path": str(path), "epoch_completed": ws.epoch + 1,
               "size_mb": path.stat().st_size / 2 ** 20,
               "write_s": t1 - t0, "write_plus_fsync_s": t2 - t0}
        state["saves"].append(rec)
        print(f"[kanca] kayıt {kind}: {path.name} {rec['size_mb']:.0f} MB, yazma {rec['write_s']:.1f} s, "
              f"+fsync {rec['write_plus_fsync_s']:.1f} s", flush=True)
        return rec

    def on_epoch_end(ws):
        t_end = time.time()
        completed = ws.epoch + 1
        if not state["epochs"] and ws.epoch != done_epochs:
            raise RuntimeError(f"Resume tutarsız: workspace epoch {ws.epoch}'dan başladı, latest.json "
                               f"{done_epochs} diyor ({ckpt_dir})")
        t_prev = state["t_last_end"] if state["t_last_end"] is not None else state["t_loop_start"]
        # --- LR kontrolü ---
        sched, sa = state["sched"], state["sched_args"]
        step = sched.last_epoch
        base = ws.optimizer.param_groups[0]["initial_lr"]
        lr = ws.optimizer.param_groups[0]["lr"]
        lr_ours = base * cosine_lambda(step, sa["warmup"], sa["total_steps_patched"])
        lr_repo = base * cosine_lambda(step, sa["warmup"], sa["total_steps_repo_would_use"])
        ok_lr = math.isclose(lr, lr_ours, rel_tol=1e-6, abs_tol=1e-12)
        ok_step = (step == ws.global_step + 1)
        state["lr_checks"].append({"epoch_completed": completed, "sched_step": step,
                                   "global_step": ws.global_step, "lr": lr,
                                   "lr_expected_target": lr_ours, "lr_if_unpatched": lr_repo,
                                   "ok": ok_lr and ok_step})
        print(f"[kanca] epoch {completed} bitti: {t_end - t_prev:.1f} s | LR {lr:.3e} "
              f"(beklenen {lr_ours:.3e}, yamasız olsaydı {lr_repo:.3e}) | sched adımı {step}, "
              f"global_step {ws.global_step}", flush=True)
        if not ok_lr:
            raise RuntimeError(f"LR yaması doğrulanamadı: LR {lr} != beklenen {lr_ours} (adım {step})")
        if not ok_step:
            raise RuntimeError(f"Scheduler adımı {step} != global_step+1 {ws.global_step + 1}")
        state["epochs"].append({"epoch_completed": completed, "seconds": t_end - t_prev})
        # --- kayıtlar ---
        is_session_last = completed == last_epoch_this_session
        if args.mode == "timing":
            if is_session_last:
                rec = save_ckpt(ws, ckpt_dir / f"epoch={completed:04d}.ckpt", "drive")
                local = save_ckpt(ws, pathlib.Path(args.local_tmp) / "local_test.ckpt", "local")
                state["ckpt_measure"] = {"drive": rec, "local": local}
                shutil.rmtree(args.local_tmp, ignore_errors=True)
        else:
            if completed % args.keep_every == 0 or completed == args.target_epochs:
                save_ckpt(ws, ckpt_dir / f"epoch={completed:04d}.ckpt", "keep")
            if completed % args.latest_every == 0 or is_session_last:
                save_ckpt(ws, ckpt_dir / "latest.ckpt", "latest")
                (ckpt_dir / "latest.json").write_text(json.dumps(
                    {"epoch": completed, "global_step": ws.global_step + 1,
                     "target_epochs": args.target_epochs, "seed": args.seed,
                     "time": datetime.datetime.now().isoformat(timespec="seconds")}, indent=2))
        state["t_last_end"] = time.time()

    class HookedJsonLogger(ws_mod.JsonLogger):
        def start(self):
            state["t_loop_start"] = time.time()
            return super().start()

        def log(self, data):
            super().log(data)
            if "val_loss" in data:          # epoch sonu kaydı
                on_epoch_end(state["ws"])

    orig_run = ws_mod.TrainDiffusionUnetHybridWorkspace.run

    def patched_run(self):
        state["ws"] = self
        state["t_run_start"] = time.time()
        return orig_run(self)

    orig_get_scheduler = ws_mod.get_scheduler
    ws_mod.get_scheduler = patched_get_scheduler
    ws_mod.DataLoader = RecordingDataLoader
    ws_mod.JsonLogger = HookedJsonLogger
    ws_mod.TrainDiffusionUnetHybridWorkspace.run = patched_run

    run_dir.mkdir(parents=True, exist_ok=True)
    session = {"start": datetime.datetime.now().isoformat(timespec="seconds"), "args": vars(args),
               "overrides": overrides, "done_epochs_before": done_epochs, "n_run": n_run,
               "project_commit": git_head(PROJECT_DIR), "fail_detect_commit": git_head(FD_DIR)}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sys.argv = [str(FD_DIR / "train.py"), f"--config-path={CONFIG_PATH}", f"--config-name={CONFIG_NAME}"] + overrides
    # train.py '__main__' olarak çalıştırılır: Hydra, @hydra.main fonksiyonu bir modüldeyse (import)
    # --config-path'i paket yolu sayıyor ("Primary config module '.content.project...' not found",
    # Colab'da görüldü). __main__'de ise dosya yolu olarak kullanıyor (Faz 1 duman testi gibi).
    # Yamalar workspace modülünde olduğu için bundan etkilenmez.
    runpy.run_path(str(FD_DIR / "train.py"), run_name="__main__")

    # ---------- oturum sonu doğrulaması ----------
    got = [e["epoch_completed"] for e in state["epochs"]]
    expected = list(range(done_epochs + 1, last_epoch_this_session + 1))
    hook_ok = got == expected
    print(f"[kontrol] kanca çağrılan epoch'lar {got}, beklenen {expected}: {'TAMAM' if hook_ok else 'UYUŞMUYOR'}")
    sa = state["sched_args"] or {}
    sched_ok = sa.get("total_steps_patched") == sa.get("n_batches_per_epoch", -1) * args.target_epochs
    print(f"[kontrol] LR toplam adımı {sa.get('total_steps_patched')} = {sa.get('n_batches_per_epoch')} x "
          f"{args.target_epochs}: {'TAMAM' if sched_ok else 'UYUŞMUYOR'}; "
          f"epoch sonu LR kontrolleri: {sum(c['ok'] for c in state['lr_checks'])}/{len(state['lr_checks'])} TAMAM")
    session.update(end=datetime.datetime.now().isoformat(timespec="seconds"), epochs=state["epochs"],
                   saves=state["saves"], lr_checks=state["lr_checks"], scheduler=sa,
                   hook_ok=hook_ok, sched_ok=sched_ok)
    with open(run_dir / "phase2_sessions.jsonl", "a") as f:
        f.write(json.dumps(session) + "\n")
    if not (hook_ok and sched_ok):
        die("Yama kontrolü başarısız (yukarıdaki [kontrol] satırları). Sonuçlar kullanılmamalı.")

    if args.mode == "timing":
        write_timing(args, state, run_dir, zarr_existed, n_run, session, torch)


def write_timing(args, state, run_dir, zarr_existed, n_run, session, torch):
    secs = [e["seconds"] for e in state["epochs"]]
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    ws = state["ws"]
    entry = {
        "time": session["end"],
        "gpu_name": props.name if props else None,
        "gpu_total_memory_gb": props.total_memory / 2 ** 30 if props else None,
        "gpu_max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if props else None,
        "gpu_max_memory_reserved_gb": torch.cuda.max_memory_reserved() / 2 ** 30 if props else None,
        "cpu_count": os.cpu_count(),
        "batch_size": int(ws.cfg.dataloader.batch_size),
        "num_workers": args.num_workers,
        "batches_per_epoch": state["sched_args"]["n_batches_per_epoch"],
        "epochs_run": n_run,
        "setup_s": state["t_loop_start"] - state["t_run_start"],
        "epoch_s": secs,
        "epoch0_s_note": "epoch 0: ilk epoch, eğitim içi rollout (1 ortam, 8 adım) ve ısınma dahil",
        "epoch_s_median_excl_epoch0": statistics.median(secs[1:]) if len(secs) > 1 else None,
        "zarr_cache_existed_before": zarr_existed,
        "rollout_every": args.rollout_every,
        "checkpoint": state.get("ckpt_measure"),
        "checkpoint_note": "write_s: torch.save süresi; write_plus_fsync_s: ardından fsync. Drive FUSE "
                           "arka planda yüklemeye devam edebilir; bu süreye dahil olduğu doğrulanmadı.",
        "lr_patch_checks_ok": all(c["ok"] for c in state["lr_checks"]),
        "hook_ok": session["hook_ok"],
        "target_epochs_for_lr": args.target_epochs,
        "run_dir": str(run_dir),
        "project_commit": session["project_commit"],
        "fail_detect_commit": session["fail_detect_commit"],
    }
    path = pathlib.Path(args.timing_json)
    data = json.loads(path.read_text()) if path.is_file() else {"entries": []}
    data["entries"].append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    print("\n===== Timing =====")
    for k, v in entry.items():
        print(f"{k}: {v}")
    print(f"Yazıldı: {path} ({len(data['entries'])} kayıt)")


if __name__ == "__main__":
    main()
