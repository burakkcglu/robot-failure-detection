"""Dedektör eğitimi ve değerlendirmesi: uydurma rollout dosyalarıyla uçtan uca."""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
pytest.importorskip("torch")

from detect import evaluate as ev  # noqa: E402
from detect import run_detectors as rd  # noqa: E402
from faildet.baselines import RNDDetector, demo_input, recent  # noqa: E402
from faildet.detector import FAIL_DETECT  # noqa: E402
from test_features_detector import rollout  # noqa: E402

needs_upstream = pytest.mark.skipif(not (FAIL_DETECT / "diffusion_policy").is_dir(),
                                    reason="third_party/FAIL-Detect yok")
SHIFT = {"test_camera": (0.1, 56), "test_friction": (0.02, 0)}


def write_split(root, name, n, fail=lambda i: False, first_seed=0):
    rng = np.random.default_rng(first_seed)
    d = root / "rollouts" / name
    d.mkdir(parents=True)
    value, step = SHIFT.get(name, (None, None))
    (d / "config.json").write_text(json.dumps({"policy_sha256": "x", "shift_value": value, "shift_step": step}))
    for i in range(n):
        bad = fail(i)
        r = rollout(rng, drift=3.0 if bad else 0.0)
        meta = {"seed": first_seed + i, "success": not bad, "success_step": None if bad else 40}
        np.savez(d / f"{first_seed + i}.npz", hist=r["hist"], actions=r["actions"], meta=json.dumps(meta))


def test_load_split_takes_first_successes_in_seed_order(tmp_path):
    write_split(tmp_path, "fit", 12, fail=lambda i: i % 3 == 0, first_seed=95)      # 95..106: metin sırası farklı
    got = [r["meta"]["seed"] for r in rd.load_split(tmp_path / "rollouts" / "fit", 5)]
    assert got == [96, 97, 99, 100, 102]
    with pytest.raises(SystemExit):
        rd.load_split(tmp_path / "rollouts" / "fit", 9)


def test_baseline_inputs_match_upstream():
    import torch
    sys.path.insert(0, str(FAIL_DETECT / "UQ_baselines"))
    data_loader = pytest.importorskip("data_loader")
    hist = np.random.default_rng(0).normal(size=(5, 8, 137)).astype(np.float32)
    c = recent(hist)
    np.testing.assert_array_equal(c, np.concatenate([hist[:, 6], hist[:, 7]], 1))
    np.testing.assert_array_equal(demo_input(c)[:, 0], data_loader.adjust_xshape(torch.from_numpy(c), 10).numpy())


@needs_upstream
def test_rnd_learns_and_keeps_target_frozen():
    rng = np.random.default_rng(1)
    cond, act = rng.normal(size=(32, 274)), rng.normal(size=(32, 2, 16, 10))
    det = RNDDetector(0)
    target = [p.clone() for p in det.net.target.parameters()]
    det.fit(cond, act, epochs=3)
    assert det.losses[-1] < det.losses[0]
    assert all((a == b).all() for a, b in zip(target, det.net.target.parameters()))
    s = det.score(cond, act)
    assert s.shape == (32, 2)
    np.testing.assert_allclose(det.score(cond[3:4], act[3:4])[0], s[3], rtol=1e-3)


@needs_upstream
def test_train_score_evaluate(tmp_path, monkeypatch):
    write_split(tmp_path, "fit", 30, first_seed=1000)
    write_split(tmp_path, "calib", 60, first_seed=2000)
    for i, c in enumerate(rd.TESTS):
        write_split(tmp_path, c, 20, fail=lambda j: j % 2 == 0, first_seed=3000 + 1000 * i)
    (tmp_path / "scores").mkdir()
    np.savez(tmp_path / "scores" / "demo_cond.npz", policy_sha256="x",
             cond=np.random.default_rng(0).normal(size=(64, 274)).astype(np.float32))
    kw = dict(seeds=(0, 1), down_dims=(16, 32), n_fit=30, n_calib=60)
    rd.run(tmp_path, ["base", "A", "T", "S"], epochs=15, **kw)
    with np.load(tmp_path / "scores" / "A" / "seed_0.npz") as z:
        assert z["calib"].shape == (60, 12, 4) and z["test_camera"].shape == (20, 12, 4)

    rows, diffs, configs = ev.evaluate(tmp_path, n_boot=200, n_band=20)
    get = {(r["mode"], r["method"], r["condition"], r["alpha"]): r for r in rows}
    r = get["ana", "base", "test_id", 0.05]
    assert r["n_failure"] == r["n_success"] == 10 and r["tpr"] > 0.8 and r["fpr"] < 0.5
    assert ("tek_ornek", "A", "test_id", 0.05) in get and ("tek_ornek", "base", "test_id", 0.05) not in get
    assert "sürtünme x0.02" in ev.markdown(rows, diffs, configs)

    # Var olan skorlar yeniden eğitilmez; farklı ayarla karışmaz.
    monkeypatch.setattr(rd, "train", lambda *a: pytest.fail("yeniden eğitmemeliydi"))
    rd.run(tmp_path, ["base"], epochs=15, **kw)
    with pytest.raises(SystemExit):
        rd.run(tmp_path, ["base"], epochs=16, **kw)


@needs_upstream
def test_demo_baseline_runs(tmp_path):
    for i, c in enumerate(("fit", "calib", *rd.TESTS)):
        write_split(tmp_path, c, 3, first_seed=1000 * i)
    (tmp_path / "scores").mkdir()
    np.savez(tmp_path / "scores" / "demo_cond.npz", policy_sha256="x", cond=np.zeros((8, 274), np.float32))
    rd.run(tmp_path, ["logpzo_demo", "rnd"], seeds=(0,), epochs=1, down_dims=(16, 32), n_fit=3, n_calib=3)
    with np.load(tmp_path / "scores" / "rnd" / "seed_0.npz") as z:
        assert z["calib"].shape == (3, 12, 4)
    with np.load(tmp_path / "scores" / "logpzo_demo" / "seed_0.npz") as z:
        assert z["calib"].shape == (3, 12, 1)


def synthetic_scores(n, horizon=50):
    return np.random.default_rng(0).normal(size=(n, horizon, 1))


def test_stop_at_success_ignores_later_queries():
    ok = {"success": True, "success_step": 80}                       # 10 sorgu
    metas = {"calib": [ok] * 90, **{c: [ok, {"success": False, "success_step": None}] for c in ev.CONDITIONS}}
    scores = {"calib": synthetic_scores(90), **{c: np.zeros((2, 50, 1)) for c in ev.CONDITIONS}}
    for c in ev.CONDITIONS:
        scores[c][:, 10:] = 1e3                                      # yükselme başarıdan sonra
    assert ev.alarms(scores, metas, 0.05)["test_id"].tolist() == [10, 10]
    assert ev.alarms(scores, metas, 0.05, "basarida_dur")["test_id"].tolist() == [-1, 10]


def test_summary_averages_seeds():
    first = np.array([[3, -1, -1, 5], [7, 2, -1, -1]])
    failure = np.array([True, True, False, False])
    r = ev.summarize(first, failure)
    assert r["tpr"] == 0.75 and (r["tpr_seed_min"], r["tpr_seed_max"]) == (0.5, 1.0)
    assert r["fpr"] == 0.25 and r["median_alarm_step"] == 24
