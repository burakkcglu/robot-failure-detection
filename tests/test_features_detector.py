"""Özellikler ve dedektör: uydurma rollout'larla, küçük ağla, CPU'da."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")

from faildet.calibration import first_alarms, fit_band, pad_scores  # noqa: E402
from faildet.detector import FAIL_DETECT, FlowDetector  # noqa: E402
from faildet.features import (PROPRIO, VISUAL, FeatureBuilder, GRUEncoder, PCA,  # noqa: E402
                              step_sequence)

needs_upstream = pytest.mark.skipif(not (FAIL_DETECT / "diffusion_policy").is_dir(),
                                    reason="third_party/FAIL-Detect yok")
MIX = np.random.default_rng(99).normal(size=(6, 137))
ACT = np.random.default_rng(98).normal(size=(6, 160))


def rollout(rng, q=12, k=4, drift=0.0, odd_action=0.0):
    """Düşük boyutlu yumuşak bir hareketten gözlem ve aksiyon. drift: ikinci yarıda sapma."""
    steps = 8 * (q - 1) + 1
    t = np.linspace(0, 3, steps)[:, None]
    latent = np.sin(t + rng.uniform(0, 2 * np.pi, 6)) + 0.05 * rng.normal(size=(steps, 6))
    obs = latent @ MIX + 0.05 * rng.normal(size=(steps, 137))
    obs[steps // 2:] += drift
    padded = np.concatenate([np.repeat(obs[:1], 7, 0), obs])
    hist = np.stack([padded[8 * i:8 * i + 8] for i in range(q)])
    act = (latent[::8] @ ACT)[:, None] + 0.1 * rng.normal(size=(q, k, 160)) + odd_action
    return {"hist": hist.astype(np.float32), "actions": act.reshape(q, k, 16, 10).astype(np.float32),
            "obs": obs}


def test_dimensions_split_covers_everything():
    assert len(VISUAL) == 128 and len(PROPRIO) == 9
    assert sorted(np.r_[VISUAL, PROPRIO]) == list(range(137))


def test_step_sequence_recovers_every_step():
    r = rollout(np.random.default_rng(0))
    np.testing.assert_allclose(step_sequence(r["hist"]), r["obs"], rtol=1e-5)


def test_pca_reconstructs_low_rank_data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 40)) + 3
    p = PCA(5).fit(x)
    np.testing.assert_allclose(p(x) @ p.components + p.mean, x, atol=1e-8)


def test_shapes_and_shared_recent_block():
    rng = np.random.default_rng(2)
    fit = [rollout(rng) for _ in range(10)]
    gru = GRUEncoder(hidden=16, epochs=2).fit([r["hist"] for r in fit])
    out = {v: FeatureBuilder(v, n_pca=20, gru=gru).fit(fit).transform(fit[0]) for v in ("base", "A", "T", "S")}
    assert out["base"].shape == (12, 1, 28, 10)
    assert out["A"].shape == (12, 4, 44, 10)
    assert out["T"].shape == (12, 1, 36, 10)        # 20 PCA + 54 robot durumu = 74 -> 8 satır
    assert out["S"].shape == (12, 1, 32, 10)        # 16 gizli boyut -> 2 satır + dolgu
    for v in "ATS":                                  # son iki gözlemin ön işlemesi her varyantta aynı
        np.testing.assert_array_equal(out[v][:, 0, :28], out["base"][:, 0])


def test_only_history_variants_see_old_observations():
    rng = np.random.default_rng(3)
    fit = [rollout(rng) for _ in range(10)]
    gru = GRUEncoder(hidden=16, epochs=2).fit([r["hist"] for r in fit])
    changed = {k: v.copy() for k, v in fit[0].items()}
    changed["hist"][:, 0] += 1                       # yalnızca en eski gözlem
    for v, sees in (("base", False), ("A", False), ("T", True), ("S", True)):
        b = FeatureBuilder(v, n_pca=20, gru=gru).fit(fit)
        assert (not np.array_equal(b.transform(fit[0]), b.transform(changed))) == sees


def test_gru_learns_and_does_not_collapse():
    rng = np.random.default_rng(4)
    hists = [rollout(rng)["hist"] for _ in range(20)]
    gru = GRUEncoder(hidden=32, epochs=15).fit(hists)
    assert gru.losses[-1] < 0.5 * gru.losses[0]
    assert np.median(gru.encode(np.concatenate(hists)).std(0)) > 0.05


@needs_upstream
def test_detector_is_reproducible():
    x = np.random.default_rng(5).normal(size=(64, 2, 28, 10))
    a, b = (FlowDetector(7, down_dims=(16, 32)).fit(x, epochs=2).score(x) for _ in range(2))
    assert a.shape == (64, 2)
    np.testing.assert_array_equal(a, b)


@needs_upstream
def test_end_to_end_catches_the_right_failures():
    """Eğit, kalibre et, dene: gözlem sapmasını base, tuhaf aksiyonu yalnızca A yakalamalı."""
    rng = np.random.default_rng(6)
    fit = [rollout(rng) for _ in range(40)]
    cal = [rollout(rng) for _ in range(60)]
    tests = {"normal": [rollout(rng) for _ in range(30)],
             "sapma": [rollout(rng, drift=2.0) for _ in range(30)],
             "aksiyon": [rollout(rng, odd_action=4.0) for _ in range(30)]}
    rate = {}
    for v in ("base", "A"):
        fb = FeatureBuilder(v).fit(fit)
        det = FlowDetector(0, down_dims=(32, 64)).fit(
            np.concatenate([fb.transform(r) for r in fit]), epochs=60, lr=1e-3)

        def scores(rs):
            return [det.score(fb.transform(r)).mean(1) for r in rs]
        c = pad_scores(scores(cal), 12)
        band = fit_band(c[:20], c[20:], 0.05)
        for name, rs in tests.items():
            rate[v, name] = (first_alarms(scores(rs), band.threshold) >= 0).mean()
    print(rate)
    assert rate["base", "normal"] <= 0.25 and rate["A", "normal"] <= 0.25
    assert rate["base", "sapma"] >= 0.9
    assert rate["A", "aksiyon"] >= 0.9 and rate["base", "aksiyon"] <= 0.25


def test_clip_bounds_nearly_dead_dimension():
    """Fit'te neredeyse hep 0 olan boyut sınırsız halde onlarca std'ye çıkar; clip yalnız aşanı değiştirir."""
    rng = np.random.default_rng(0)
    fit = [rollout(rng) for _ in range(5)]
    for r in fit:
        r["hist"][:, :, 3] = 0.001 * rng.random(r["hist"].shape[:2])
    test = rollout(rng)
    test["hist"][:, :, 3] = 0.08
    gru = GRUEncoder(hidden=16, epochs=2, clip=5.0).fit([r["hist"] for r in fit])
    plain = FeatureBuilder("base").fit(fit).transform(test)
    assert plain.max() > 50
    np.testing.assert_array_equal(FeatureBuilder("base", clip=5.0).fit(fit).transform(test), np.clip(plain, -5, 5))
    for v in ("A", "T", "S"):
        assert np.abs(FeatureBuilder(v, n_pca=20, gru=gru, clip=5.0).fit(fit).transform(test)).max() <= 5


def test_ha_combines_history_and_actions():
    rng = np.random.default_rng(3)
    fit = [rollout(rng) for _ in range(4)]
    out = {v: FeatureBuilder(v, n_pca=20).fit(fit).transform(fit[0]) for v in ("base", "A", "T", "HA")}
    extra = lambda v: out[v].shape[2] - out["base"].shape[2]  # noqa: E731
    assert out["HA"].shape[1] == out["A"].shape[1] == 4
    assert abs(extra("HA") - extra("T") - extra("A")) <= 3                 # yalnız 4'e tamamlama farkı
    np.testing.assert_array_equal(out["HA"][:, 0, :out["T"].shape[2] - 3], out["T"][:, 0, :out["T"].shape[2] - 3])


def test_pca_kmeans_scores_far_points_higher():
    from faildet.baselines import PCAKMeans
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(c, 0.1, size=(100, 274)) for c in (0.0, 1.0)])
    det = PCAKMeans(0, n_components=5, n_clusters=4).fit(x)
    near, far = det.score(x[:10]), det.score(x[:10] + 5.0)
    assert near.shape == (10, 1) and far.min() > 10 * near.max()
    np.testing.assert_array_equal(PCAKMeans(0, n_components=5, n_clusters=4).fit(x).score(x[:10]), near)
