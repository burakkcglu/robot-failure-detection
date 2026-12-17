"""Rollout ortasında ortam değişiklikleri (kamera, sürtünme). third_party'ye dokunmaz.

Fonksiyonlar env.call_each("run_dill_function", ...) ile ortam süreçlerinin içinde çalışır; env
MultiStepWrapper'dır, env.unwrapped ise RobomimicImageWrapper.

  camera    agentview kamerası x ekseninde `value` metre kayar
            (robomimic_image_wrapper.py, modify_environment ile aynı değişiklik)
  friction  tutucu parmakların ve kare somunun sürtünmesi `value` ile çarpılır. MuJoCo bir temasta
            iki geom'un büyük olan sürtünmesini kullanır, bu yüzden ikisi birlikte değişmeli.
            Masa ve çubuk değişmediği için somunun onlarla teması neredeyse aynı kalır.
"""
KINDS = ("camera", "friction")
CAMERA = "agentview"
NUT = "SquareNut"


def grip_geoms(model):
    """Tutuşu belirleyen geom'ların indeksleri: (parmaklar, somun)."""
    fingers, nut = [], []
    for i in range(model.ngeom):
        name = model.geom_id2name(i) or ""
        body = model.body_id2name(int(model.geom_bodyid[i])) or ""
        if "finger" in name and "collision" in name:
            fingers.append(i)
        elif NUT in body:
            nut.append(i)
    if not fingers or not nut:
        raise RuntimeError(f"Sürtünme geom'ları bulunamadı (parmak {len(fingers)}, somun {len(nut)})")
    return fingers, nut


def restore(env):
    """Modeli ilk haline döndürür. İlk çağrıda (değişiklikten önce) özgün değerleri saklar."""
    base = env.unwrapped
    model = base.env.env.sim.model
    if not hasattr(base, "_original_model"):
        base._original_model = (model.cam_pos.copy(), model.geom_friction.copy())
    model.cam_pos[:], model.geom_friction[:] = base._original_model


def apply_shift(env, kind, value):
    restore(env)
    model = env.unwrapped.env.env.sim.model
    if kind == "camera":
        model.cam_pos[model.camera_name2id(CAMERA), 0] += value
    elif kind == "friction":
        fingers, nut = grip_geoms(model)
        model.geom_friction[fingers + nut] *= value
    else:
        raise ValueError(f"Bilinmeyen değişiklik: {kind}")


def sim_state(env):
    """Simülatör durumu; sonradan yüksek çözünürlükte yeniden çizmek için saklanır."""
    return env.unwrapped.env.env.sim.get_state().flatten()
