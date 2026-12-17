"""Colab ortam kontrolü. Her test için GEÇTİ/KALDI yazar.

Kullanım (proje kökünden):
    bash colab/run.sh python colab/check_env.py
    bash colab/run.sh python colab/check_env.py --only render   # setup.sh'ın kullandığı hızlı test

Testler sırayla:
    1. gpu     : PyTorch GPU'yu görüyor mu, GPU'da küçük bir matris çarpımı
    2. mujoco  : mujoco_py import'u (ilk seferde C eklentisini derler)
    3. can_env : robomimic Can ortamının oluşturulup reset edilmesi
    4. render  : agentview kamerasından 84x84 görüntü

Bir test kalsa da diğerleri çalışmaya devam eder. Herhangi biri kalırsa çıkış kodu 1 olur.
Bu dosya Colab'da henüz çalıştırılmadı.
"""
import argparse
import os
import pathlib
import sys
import time
import traceback

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
CAN_DATASET = PROJECT_DIR / "data" / "robomimic" / "datasets" / "can" / "ph" / "image_abs.hdf5"
IMG_SIZE = 84

RESULTS = []
_STATE = {}  # testler arasında paylaşılan nesneler (ör. Can ortamı ve ilk gözlem)


def run_test(name, func):
    print(f"\n--- {name} ---", flush=True)
    start = time.time()
    try:
        detail = func()
        ok = True
    except Exception as exc:  # her hatayı yakalayıp raporlamak istiyoruz
        traceback.print_exc()
        detail = f"{type(exc).__name__}: {exc}"
        ok = False
    elapsed = time.time() - start
    status = "GEÇTİ" if ok else "KALDI"
    print(f"[{status}] {name} ({elapsed:.1f} s) {detail or ''}", flush=True)
    RESULTS.append((name, ok, detail))
    return ok


def test_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch.cuda.is_available() False (torch {torch.__version__})")
    device = torch.device("cuda:0")
    a = torch.randn(256, 256, device=device)
    b = torch.randn(256, 256, device=device)
    c = (a @ b).sum().item()
    # CPU sonucuyla karşılaştır: L4 (sm_89) gibi yeni GPU'larda PyTorch 1.12.1 + cu116
    # çekirdeklerinin doğru çalıştığını kabaca kontrol eder.
    c_cpu = (a.cpu() @ b.cpu()).sum().item()
    if abs(c - c_cpu) > 1e-2 * max(1.0, abs(c_cpu)):
        raise RuntimeError(f"GPU ve CPU sonucu farklı: {c} vs {c_cpu}")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {name}, sm_{cap[0]}{cap[1]}"


def test_mujoco():
    import mujoco_py
    # Derlenen eklentinin dosya adı derleme tipini (GPU/CPU) gösterir.
    # Adlandırmanın bu şekilde olduğu doğrulanmadı, sadece bilgi amaçlı yazdırılıyor.
    ext = pathlib.Path(getattr(mujoco_py.cymj, "__file__", "?")).name
    return f"mujoco_py {mujoco_py.__version__}, eklenti: {ext}"


def _make_env_from_dataset():
    """Runner'daki create_env ile aynı yol (robomimic_image_runner_FAIL-Detect.py:26-38)."""
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils

    env_meta = FileUtils.get_env_metadata_from_dataset(str(CAN_DATASET))
    env_meta["env_kwargs"]["camera_heights"] = IMG_SIZE
    env_meta["env_kwargs"]["camera_widths"] = IMG_SIZE
    env_meta["env_kwargs"]["use_object_obs"] = False
    ObsUtils.initialize_obs_modality_mapping_from_dict({
        "low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
        "rgb": ["agentview_image", "robot0_eye_in_hand_image"],
    })
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=True, use_image_obs=True)
    return env, "robomimic (veri seti metadata'sı)"


def _make_env_direct():
    """Veri seti yoksa: doğrudan robosuite ile Can (PickPlaceCan) ortamı."""
    import robosuite
    env = robosuite.make(
        "PickPlaceCan",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview"],
        camera_heights=IMG_SIZE,
        camera_widths=IMG_SIZE,
    )
    return env, "robosuite.make (veri seti yok)"


def test_can_env():
    if CAN_DATASET.is_file():
        env, source = _make_env_from_dataset()
    else:
        env, source = _make_env_direct()
    obs = env.reset()
    _STATE["env"] = env
    _STATE["obs"] = obs
    return f"{source}, gözlem anahtarları: {sorted(obs.keys())}"


def test_render():
    import numpy as np
    if "obs" not in _STATE:
        # --only render ile çağrıldıysa ortamı burada kur.
        test_can_env()
    img = np.asarray(_STATE["obs"]["agentview_image"])
    # robomimic görüntüyü (3, H, W) float [0,1], robosuite (H, W, 3) uint8 döndürür.
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.moveaxis(img, 0, -1)
    if img.shape != (IMG_SIZE, IMG_SIZE, 3):
        raise RuntimeError(f"beklenen ({IMG_SIZE}, {IMG_SIZE}, 3), gelen {img.shape}")
    if float(img.std()) < 1e-3:
        raise RuntimeError("görüntü sabit renk, render boş olabilir")
    backend = os.environ.get("FD_RENDER_BACKEND", "?")
    out = PROJECT_DIR / "colab" / "render_check.png"
    try:
        import imageio
        arr = img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255).astype(np.uint8)
        imageio.imwrite(out, arr)
        saved = f", kaydedildi: {out}"
    except Exception:
        saved = ""
    return f"şekil {img.shape}, std {float(img.std()):.3f}, arka uç {backend}{saved}"


TESTS = [
    ("gpu", test_gpu),
    ("mujoco", test_mujoco),
    ("can_env", test_can_env),
    ("render", test_render),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[n for n, _ in TESTS], default=None)
    args = parser.parse_args()

    print(f"Python {sys.version.split()[0]}, MUJOCO_GL={os.environ.get('MUJOCO_GL')}, "
          f"PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM')}")
    for name, func in TESTS:
        if args.only and name != args.only:
            continue
        run_test(name, func)

    print("\n===== Özet =====")
    for name, ok, _ in RESULTS:
        print(f"{'GEÇTİ' if ok else 'KALDI'}  {name}")
    sys.exit(0 if all(ok for _, ok, _ in RESULTS) else 1)


if __name__ == "__main__":
    main()
