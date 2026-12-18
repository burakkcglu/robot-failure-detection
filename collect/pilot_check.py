"""Ortam değişikliklerinin gerçek simülatördeki kontrolü. Policy çalıştırmaz, birkaç dakika sürer.

Toplamadan önce şunlara bakar:
  1. sürtünme geom'ları: parmak ve somun geom'larının adları ve sürtünmeleri bulunuyor mu
  2. sürtünme: apply_shift parmak ve somunun sürtünmesini çarpıyor, başka geom'a dokunmuyor mu
  3. kamera: agentview x'te tam CAMERA_DELTA kayıyor mu, görüntü gerçekten değişiyor mu
  4. restore: değişiklikten sonra model ilk haline dönüyor mu (sonraki rollout'a taşınmamalı)
Bir kontrol tutmazsa hata verir. Önce/sonra agentview görüntüleri results/pilot_check/ altına yazılır.

Kullanım (proje kökünden):
  bash colab/run.sh python collect/pilot_check.py
"""
import functools
import json
import pathlib
import sys

import dill
import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from collect import shifts  # noqa: E402
from collect.collect_rollouts import CAMERA_DELTA  # noqa: E402
from configs.splits import get_seeds  # noqa: E402

FRICTION_TEST = 0.3
IMG = 84


def inspect(env):
    """Değişikliğin dokunduğu geom'lar, sürtünmeler ve kamera konumu."""
    model = env.unwrapped.env.env.sim.model
    fingers, nut = shifts.grip_geoms(model)
    name = lambda i: model.geom_id2name(i) or f"<adsız {i}, body {model.body_id2name(int(model.geom_bodyid[i]))}>"
    return {"fingers": [name(i) for i in fingers], "nut": [name(i) for i in nut],
            "friction": model.geom_friction.copy(), "grip_idx": fingers + nut,
            "cam_pos": model.cam_pos[model.camera_name2id(shifts.CAMERA)].copy()}


def render(env):
    """agentview görüntüsü, gözlemlerle aynı çözünürlükte (MuJoCo görüntüyü ters verir)."""
    sim = env.unwrapped.env.env.sim
    sim.forward()
    return sim.render(width=IMG, height=IMG, camera_name=shifts.CAMERA)[::-1].copy()


def call(env, fn):
    return env.call_each("run_dill_function", args_list=[(dill.dumps(fn),)])[0]


def main():
    from omegaconf import OmegaConf
    from PIL import Image
    from collect.policy_load import make_runner
    OmegaConf.register_new_resolver("eval", eval, replace=True)

    frozen = json.loads((PROJECT_DIR / "results" / "policy.json").read_text())
    cfg = OmegaConf.create(frozen["cfg"])
    out = PROJECT_DIR / "results" / "pilot_check"
    out.mkdir(parents=True, exist_ok=True)
    seed = get_seeds("shift_pilot", 1)[0]
    runner = make_runner(cfg, seed, 1, 1, out, 400)
    env = runner.env
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  TAMAM  " if cond else "  HATA   ") + msg, flush=True)
        ok &= bool(cond)

    try:
        env.call_each("run_dill_function", args_list=[(runner.env_init_fn_dills[0],)])
        env.reset()
        call(env, shifts.restore)
        base = call(env, inspect)
        print(f"Parmak geom'ları ({len(base['fingers'])}): {base['fingers']}")
        print(f"Somun geom'ları ({len(base['nut'])}): {base['nut']}")
        idx = base["grip_idx"]
        print("Sürtünmeler (kayma, dönme, yuvarlanma):")
        for n, i in zip(base["fingers"] + base["nut"], idx):
            print(f"  {n:40s} {np.round(base['friction'][i], 4).tolist()}")
        check(len(base["fingers"]) >= 2, "en az iki parmak geom'u bulundu")
        img0 = call(env, render)

        # Sürtünme
        call(env, functools.partial(shifts.apply_shift, kind="friction", value=FRICTION_TEST))
        fr = call(env, inspect)["friction"]
        others = np.setdiff1d(np.arange(len(fr)), idx)
        check(np.allclose(fr[idx], base["friction"][idx] * FRICTION_TEST),
              f"parmak ve somun sürtünmesi x{FRICTION_TEST}")
        check(np.array_equal(fr[others], base["friction"][others]), "diğer geom'lar değişmedi")

        # Kamera
        call(env, functools.partial(shifts.apply_shift, kind="camera", value=CAMERA_DELTA))
        shifted = call(env, inspect)
        check(np.array_equal(shifted["friction"], base["friction"]), "kamera değişikliği sürtünmeyi geri aldı")
        d = shifted["cam_pos"] - base["cam_pos"]
        print(f"Kamera konumu {np.round(base['cam_pos'], 4).tolist()} -> {np.round(shifted['cam_pos'], 4).tolist()}")
        check(np.allclose(d, [CAMERA_DELTA, 0, 0]), f"agentview x'te {CAMERA_DELTA} m kaydı")
        img1 = call(env, render)
        diff = np.abs(img1.astype(int) - img0.astype(int)).mean()
        check(diff > 2, f"görüntü değişti (ortalama piksel farkı {diff:.1f})")

        # Restore
        call(env, shifts.restore)
        back = call(env, inspect)
        check(np.array_equal(back["friction"], base["friction"]) and np.array_equal(back["cam_pos"], base["cam_pos"]),
              "restore ilk hale döndürdü")
        img2 = call(env, render)
        check(np.array_equal(img2, img0), "restore sonrası görüntü ilk görüntüyle aynı")
    finally:
        env.close()

    big = lambda a: Image.fromarray(a).resize((IMG * 4, IMG * 4), Image.NEAREST)
    side = Image.new("RGB", (IMG * 8 + 8, IMG * 4), "white")
    side.paste(big(img0), (0, 0))
    side.paste(big(img1), (IMG * 4 + 8, 0))
    side.save(out / "camera_before_after.png")
    print(f"\nGörüntü (sol: normal, sağ: kamera +{CAMERA_DELTA} m): {out / 'camera_before_after.png'}")
    if not ok:
        sys.exit("HATA: kontrollerden en az biri tutmadı, toplamaya geçmeyin.")
    print("Bütün kontroller geçti.")


if __name__ == "__main__":
    main()
