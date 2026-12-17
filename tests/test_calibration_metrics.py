"""Alarm eşiği ve ölçüler: simülasyon gerektirmeyen testler."""
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from faildet.calibration import conformal_rank, first_alarms, fit_band, pad_scores  # noqa: E402
from faildet.metrics import episode_metrics, paired_bootstrap, wilson_interval  # noqa: E402

UQ_TEST = ROOT / "third_party" / "FAIL-Detect" / "UQ_test"


def rollouts(rng, n, horizon=50):
    """Rollout başına rastgele seviye + zamanda ilişkili gürültü, zamanla artan oynaklık."""
    walk = rng.normal(size=(n, horizon)).cumsum(axis=1) / math.sqrt(horizon)
    return 10 + rng.normal(size=(n, 1)) + walk * np.linspace(0.5, 2, horizon)


def test_conformal_rank():
    assert conformal_rank(60, 0.05) == 58
    assert conformal_rank(39, 0.025) == 39      # 40*0.975 kayan noktada 39'u aşmamalı
    assert conformal_rank(38, 0.025) == 39      # 38 rollout yetmez


@pytest.mark.parametrize("n_band,n_quant,alpha", [(30, 60, 0.05), (20, 40, 0.05), (30, 60, 0.10)])
def test_false_alarm_rate_matches_theory(n_band, n_quant, alpha):
    """Başarılı rollout'larda boşa alarm oranı: beklenen değer tam olarak 1 - k/(m+1)."""
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(1500):
        band = fit_band(rollouts(rng, n_band), rollouts(rng, n_quant), alpha)
        rates.append((first_alarms(rollouts(rng, 40), band.threshold) >= 0).mean())
    expected = 1 - conformal_rank(n_quant, alpha) / (n_quant + 1)
    se = np.std(rates) / math.sqrt(len(rates))
    assert expected <= alpha
    assert abs(np.mean(rates) - expected) < 4 * se


def test_too_few_rollouts_never_alarms():
    rng = np.random.default_rng(1)
    band = fit_band(rollouts(rng, 20), rollouts(rng, 10), 0.05)
    assert np.isinf(band.threshold).all()
    assert (first_alarms(rollouts(rng, 5) + 1e6, band.threshold) == -1).all()


def test_matches_fail_detect_up_to_quantile_rule():
    if not (UQ_TEST / "timeseries_cp").is_dir():
        pytest.skip("third_party/FAIL-Detect yok")
    sys.path.insert(0, str(UQ_TEST))
    from timeseries_cp.methods.functional_predictor import FunctionalPredictor, ModulationType
    from timeseries_cp.utils.data_utils import RegressionType
    rng = np.random.default_rng(2)
    a, b = rollouts(rng, 300), rollouts(rng, 4000)
    ours = fit_band(a, b, 0.05)
    ref = FunctionalPredictor(ModulationType.Tfunc, RegressionType.Mean)
    theirs = ref.get_one_sided_prediction_band(a, b, alpha=0.05, lower_bound=False).ravel()
    sup = ((b - ours.mean) / ours.modulation).max(axis=1)
    np.testing.assert_allclose(theirs, ours.mean + np.quantile(sup, 0.95) * ours.modulation, rtol=1e-10)
    np.testing.assert_allclose(theirs, ours.threshold, rtol=5e-3)


def test_padding_and_alarms_ignore_queries_after_the_end():
    padded = pad_scores([[1, 2], [3, 4, 5]], horizon=4)
    np.testing.assert_array_equal(padded, [[1, 2, 2, 2], [3, 4, 5, 5]])
    threshold = np.array([10, 10, 1, 1])
    np.testing.assert_array_equal(first_alarms([[2, 2], [2, 2, 2]], threshold), [-1, 2])
    with pytest.raises(ValueError):
        first_alarms([[1, math.nan]], threshold)


def test_wilson_known_values():
    assert wilson_interval(0, 10) == pytest.approx((0, 0.2775), abs=1e-4)
    assert wilson_interval(50, 100) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def test_episode_metrics():
    m = episode_metrics([1, 1, 0, 1, 0, 0], [1, 1, 1, 0, 0, 0])
    assert (m["tp"], m["fp"]) == (2, 1)
    assert m["balanced_accuracy"] == pytest.approx(2 / 3)
    m = episode_metrics([1, 0], [0, 0])
    assert math.isnan(m["tpr"]) and math.isnan(m["balanced_accuracy"]) and m["fpr"] == 0.5


def test_paired_bootstrap():
    rng = np.random.default_rng(3)
    failure = rng.random(200) < 0.4
    b = rng.random((3, 200)) < np.where(failure, 0.5, 0.05)
    a = b | (failure & (rng.random((3, 200)) < 0.6))        # A: daha çok hata, aynı boşa alarm
    r = paired_bootstrap(a, b, failure, n_boot=2000)
    expected = a[:, failure].mean() - b[:, failure].mean()
    assert r["tpr"]["diff"] == pytest.approx(expected)
    assert r["tpr"]["ci95"][0] > 0 and r["fpr"]["ci95"] == (0, 0)
    same = paired_bootstrap(b, b, failure, n_boot=200)
    assert same["balanced_accuracy"] == {"diff": 0.0, "ci95": (0.0, 0.0)}
    assert paired_bootstrap(a, b, np.zeros(200, bool))["n_boot_used"] == 0
