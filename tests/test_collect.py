"""Rollout toplayıcının testleri. Simülatör yerine sahte ortam, policy olarak FAIL-Detect'in gerçek
predict_action / conditional_sample kodu (küçük ağlarla) kullanılır."""
import json
import pathlib
import sys
import types
from unittest import mock

import dill
import numpy as np
import pytest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "FAIL-Detect")]

from collect import collect_rollouts as cr  # noqa: E402
from collect import shifts  # noqa: E402


# ---------------------------------------------------------------- sahte simülatör
class Model:
    names = ["table_collision", "gripper0_finger1_pad_collision", "gripper0_finger2_collision", None, None, "peg1"]
    bodies = ["world", "SquareNut_main", "RoundNut_main", "gripper"]
    geom_bodyid = np.array([0, 3, 3, 1, 2, 0])
    ngeom = 6

    def __init__(self):
        self.geom_friction = np.ones((6, 3)) * [1, 0.5, 0.1]
        self.cam_pos = np.array([[0.5, 0, 1.0], [0, 0, 0]])

    def geom_id2name(self, i):
        return self.names[i]

    def body_id2name(self, i):
        return self.bodies[i]

    def camera_name2id(self, name):
        return {"agentview": 0}[name]


class Env:
    """MultiStepWrapper arayüzü. Görüntü değeri kamera konumuna, konum aksiyonlara bağlıdır."""

    def __init__(self):
        sim = types.SimpleNamespace(model=Model())
        sim.get_state = lambda: types.SimpleNamespace(flatten=lambda: np.array([self.t, self.x], float))
        self.env = types.SimpleNamespace(env=types.SimpleNamespace(sim=sim))
        self.unwrapped, self.sim, self.log = self, sim, []

    def run_dill_function(self, f):
        return dill.loads(f)(self)

    def _obs(self):
        img = np.full((3, 84, 84), self.sim.model.cam_pos[0, 0] * 0.5 + self.t * 1e-3, np.float32)
        return {"agentview_image": img, "robot0_eye_in_hand_image": img * 0.5,
                "pos": np.array([self.x, self.t / 400, self.sim.model.geom_friction[3, 0]], np.float32)}

    def _window(self):
        w = [self.obs[0]] * (8 - len(self.obs)) + self.obs[-8:]
        return {k: np.stack([o[k] for o in w]) for k in w[0]}

    def reset(self):
        self.t, self.x, self.reward = 0, float(np.random.RandomState(self.seed).rand()), []
        self.obs = [self._obs()]
        return self._window()

    def step(self, actions):
        for a in actions:
            self.t += 1
            self.x = 0.9 * self.x + 0.1 * float(a[0])
            self.obs.append(self._obs())
            self.reward.append(float(self.seed % 2 == 0 and self.t >= 120))
            self.log.append((self.t, self.sim.model.cam_pos[0, 0], self.sim.model.geom_friction[3, 0]))
        return self._window()


class VecEnv:
    def __init__(self, n):
        self.envs, self.num_envs = [Env() for _ in range(n)], n

    def call_each(self, name, args_list):
        return [getattr(e, name)(*a) for e, a in zip(self.envs, args_list)]

    def call(self, name, attr):
        return [getattr(e, attr) for e in self.envs]

    def _stack(self, obs):
        return {k: np.stack([o[k] for o in obs]) for k in obs[0]}

    def reset(self):
        return self._stack([e.reset() for e in self.envs])

    def step(self, a):
        return self._stack([e.step(x) for e, x in zip(self.envs, a)]), None, None, None


def init_fns(seeds):
    out = {}
    for s in seeds:
        def f(env, seed=s):
            env.seed = seed
        out[s] = dill.dumps(f)
    return out


# ---------------------------------------------------------------- gerçek policy kodu, küçük ağlar
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(5, 137)

    def forward(self, o):
        return torch.tanh(self.lin(torch.cat([o["agentview_image"].mean((1, 2, 3))[:, None],
                                              o["robot0_eye_in_hand_image"].mean((1, 2, 3))[:, None], o["pos"]], 1)))


@pytest.fixture(scope="module")
def policy():
    stubs = ["diffusers", "diffusers.schedulers", "diffusers.schedulers.scheduling_ddpm", "robomimic",
             "robomimic.algo", "robomimic.algo.algo", "robomimic.utils", "robomimic.utils.obs_utils",
             "robomimic.models", "robomimic.models.base_nets", "robomimic.models.obs_core",
             "robomimic.utils.tensor_utils", "robomimic.config", "robomimic.scripts", "robomimic.scripts.config_gen",
             "robomimic.scripts.config_gen.helper", "robomimic.utils.hyperparam_utils",
             "diffusion_policy.common.robomimic_config_util", "diffusion_policy.model.vision",
             "diffusion_policy.model.vision.crop_randomizer"]
    with mock.patch.dict(sys.modules, {m: mock.MagicMock() for m in stubs}):
        from diffusion_policy.policy import flow_unet_hybrid_image_policy as up
    from diffusion_policy.model.common.normalizer import LinearNormalizer
    from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
    torch.manual_seed(0)
    p = up.DiffusionUnetHybridImagePolicy.__new__(up.DiffusionUnetHybridImagePolicy)
    nn.Module.__init__(p)
    p.obs_encoder = Encoder()
    p.model = ConditionalUnet1D(input_dim=10, global_cond_dim=274, diffusion_step_embed_dim=16,
                                down_dims=[16, 32], kernel_size=5, n_groups=8, cond_predict_scale=True)
    p.normalizer = LinearNormalizer()
    p.normalizer.fit({"action": torch.rand(50, 10) * 3 - 1, "pos": torch.rand(50, 3) * 2,
                      "agentview_image": torch.rand(50, 1), "robot0_eye_in_hand_image": torch.rand(50, 1)})
    p.noise_scheduler = types.SimpleNamespace(config=types.SimpleNamespace(num_train_timesteps=100))
    for k, v in dict(horizon=16, n_action_steps=8, n_obs_steps=2, action_dim=10, obs_feature_dim=137, num_rep=1,
                     obs_as_global_cond=True, global_eps=None, kwargs={}, num_inference_steps=1).items():
        setattr(p, k, v)
    return p.eval()


def run(policy, seeds, n_envs=3, vec=None, **kw):
    vec = vec or VecEnv(n_envs)
    return vec, cr.run_group(vec, policy, init_fns(seeds), seeds, torch.device("cpu"), **kw)


@pytest.mark.parametrize("steps", [1, 3])
def test_sampler_matches_upstream(policy, steps):
    policy.num_inference_steps = steps
    env = VecEnv(2)
    env.call_each("run_dill_function", [(f,) for f in init_fns([1, 2]).values()])
    obs = {k: torch.from_numpy(v) for k, v in env.reset().items()}
    try:
        cr.check_against_policy(policy, obs)
        assert policy.num_rep == 1 and policy.kwargs == {}
        with mock.patch.object(cr, "sample_actions", lambda p, c, n: n), pytest.raises(RuntimeError):
            cr.check_against_policy(policy, obs)
    finally:
        policy.num_inference_steps = 1


def test_shapes_and_feature_builder(policy):
    from faildet.features import FeatureBuilder, step_sequence
    _, rs = run(policy, [510000, 510001], check=True)
    r = rs[0]
    assert r["hist"].shape == (50, 8, 137) and r["actions"].shape == (50, 4, 16, 10)
    assert r["frames"].shape == (200, 2, 84, 84, 3) and r["frames"].dtype == np.uint8
    assert r["states"].shape == (50, 2) and list(r["states"][:3, 0]) == [0, 8, 16]
    assert r["meta"]["success"] and r["meta"]["success_step"] == 120 and not rs[1]["meta"]["success"]
    assert len(step_sequence(r["hist"])) == 393
    assert FeatureBuilder("A").fit(rs).transform(r).shape[:2] == (50, 4)
    # ilk pencere ilk gözlemin tekrarı; sonrakiler her adımda değişir
    assert np.allclose(r["hist"][0], r["hist"][0][-1], atol=1e-6)
    assert not np.allclose(r["hist"][1][0], r["hist"][1][-1], atol=1e-6)


def test_frames_are_consecutive(policy):
    _, rs = run(policy, [1], n_envs=1)
    v = rs[0]["frames"][:, 0, 0, 0, 0].astype(float)
    assert np.allclose(v, 255 * (0.25 + np.arange(2, 401, 2) * 1e-3), atol=0.51)


def test_rollout_independent_of_grouping(policy):
    _, together = run(policy, [1, 2, 3])
    _, alone = run(policy, [2])
    for k in ("hist", "actions", "reward", "states"):
        assert np.allclose(together[1][k], alone[0][k], atol=1e-4), k
    assert len(alone) == 1


@pytest.mark.parametrize("kind,value,column,before,after", [("camera", 0.1, 1, 0.5, 0.6), ("friction", 0.3, 2, 1, 0.3)])
def test_shift_timing_and_restore(policy, kind, value, column, before, after):
    vec, shifted = run(policy, [1, 2], n_envs=2, shift=kind, shift_value=value)
    step = cr.SHIFT_STEP[kind]
    for t, *vals in vec.envs[0].log:
        assert np.isclose(vals[column - 1], after if t > step else before), t
    assert shifted[0]["meta"]["shift_step"] == step
    _, again = run(policy, [1, 2], vec=vec)                 # aynı ortamlar, değişiklik geri alınmış olmalı
    _, fresh = run(policy, [1, 2], n_envs=2)
    assert np.allclose(again[0]["hist"], fresh[0]["hist"], atol=1e-5)
    q = step // 8                                           # değişikliğin yapıldığı sorgu
    assert np.allclose(shifted[0]["hist"][:q + 1], fresh[0]["hist"][:q + 1], atol=1e-5)
    assert not np.allclose(shifted[0]["hist"][q + 1], fresh[0]["hist"][q + 1], atol=1e-5)


def test_shift_steps():
    # Kamera FAIL-Detect'teki gibi 56. adımda, sürtünme proposal'daki gibi bölümün başında.
    assert cr.SHIFT_STEP == {"camera": 56, "friction": 0}


def test_friction_touches_only_grip():
    env = Env()
    shifts.apply_shift(env, "friction", 0.5)
    shifts.apply_shift(env, "friction", 0.5)                # iki kez uygulamak birikmez
    assert list(env.sim.model.geom_friction[:, 0]) == [1, 0.5, 0.5, 0.5, 1, 1]
    env.sim.model.bodies = ["world"] * 4
    with pytest.raises(RuntimeError):
        shifts.grip_geoms(env.sim.model)


def fake_run(calls):
    def f(group):
        calls.append(list(group))
        return [{"hist": np.zeros(1), "meta": {"seed": s, "success": s % 2 == 0}} for s in group]
    return f


def test_collect_resumes_and_stops_at_target(tmp_path):
    calls = []
    cr.collect(tmp_path, list(range(6)), fake_run(calls), 4)
    assert calls == [[0, 1, 2, 3], [4, 5]] and not list(tmp_path.glob("*.tmp"))
    (tmp_path / "3.npz").unlink()
    calls.clear()
    done = cr.collect(tmp_path, list(range(40)), fake_run(calls), 4, n_success=6)
    assert calls == [[3, 6, 7, 8], [9, 10, 11, 12]] and sum(done.values()) == 7
    with pytest.raises(SystemExit):
        cr.collect(tmp_path, list(range(8)), fake_run(calls), 4, n_success=30)


def test_config_mismatch_stops(tmp_path):
    d = tmp_path / "fit"
    cr.check_config(d, {"policy_sha256": "a", "k": 4})
    cr.check_config(d, {"policy_sha256": "a", "k": 4})
    with pytest.raises(SystemExit):
        cr.check_config(d, {"policy_sha256": "b", "k": 4})
    assert json.loads((d / "config.json").read_text())["policy_sha256"] == "a"
