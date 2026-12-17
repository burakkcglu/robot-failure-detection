"""Rollout düzeyinde değerlendirme. Pozitif sınıf: başarısız rollout.

  TPR: başarısız rollout'ların alarm verilen oranı (yakalanan hata)
  FPR: başarılı rollout'ların alarm verilen oranı (boşa alarm)
  BA : (TPR + 1 - FPR) / 2; sınıflardan biri yoksa nan (tanımsız)
"""
import math

import numpy as np

_Z95 = 1.959963984540054


def wilson_interval(k, n, z=_Z95):
    """k/n oranı için Wilson güven aralığı. n=0 ise (nan, nan)."""
    if not 0 <= k <= n:
        raise ValueError(f"Geçersiz k={k}, n={n}")
    if n == 0:
        return math.nan, math.nan
    p, z2 = k / n, z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (0.0 if k == 0 else center - half), (1.0 if k == n else center + half)


def episode_metrics(alarm, failure):
    """alarm, failure: (n,) bool. Sayılar, oranlar ve Wilson aralıkları."""
    alarm, failure = np.asarray(alarm, bool), np.asarray(failure, bool)
    if alarm.shape != failure.shape or alarm.ndim != 1:
        raise ValueError(f"Şekiller uyuşmuyor: {alarm.shape}, {failure.shape}")
    n_fail, n_succ = int(failure.sum()), int((~failure).sum())
    tp, fp = int((alarm & failure).sum()), int((alarm & ~failure).sum())
    tpr = tp / n_fail if n_fail else math.nan
    fpr = fp / n_succ if n_succ else math.nan
    return {
        "n_failure": n_fail, "n_success": n_succ, "tp": tp, "fp": fp,
        "tpr": tpr, "tpr_ci95": wilson_interval(tp, n_fail),
        "fpr": fpr, "fpr_ci95": wilson_interval(fp, n_succ),
        "balanced_accuracy": (tpr + 1 - fpr) / 2,
    }


def paired_bootstrap(alarm_a, alarm_b, failure, n_boot=10000, seed=0):
    """A - B farkları ve %95 aralıkları. Aynı rollout'lar iki dedektör için birlikte örneklenir.

    alarm_a, alarm_b: (n,) ya da (dedektör_seed, n). Seed'ler varsa oranlar seed'ler üzerinden
    ortalanır; seed'ler yeniden örneklenmez, yani aralık yalnızca rollout belirsizliğini gösterir.
    Bir sınıfın hiç çıkmadığı örneklemler atılır ve sayısı raporlanır.
    """
    failure = np.asarray(failure, bool)
    a = np.atleast_2d(np.asarray(alarm_a, float)).mean(axis=0)
    b = np.atleast_2d(np.asarray(alarm_b, float)).mean(axis=0)
    if not a.shape == b.shape == failure.shape:
        raise ValueError(f"Şekiller uyuşmuyor: {a.shape}, {b.shape}, {failure.shape}")
    d, n = a - b, len(failure)
    nan = {"diff": math.nan, "ci95": (math.nan, math.nan)}
    if not failure.any() or failure.all():
        return {"tpr": dict(nan), "fpr": dict(nan), "balanced_accuracy": dict(nan), "n_boot_used": 0}

    def diffs(w):
        wf, ws = w * failure, w * ~failure
        with np.errstate(invalid="ignore", divide="ignore"):
            t, f = (wf @ d) / wf.sum(-1), (ws @ d) / ws.sum(-1)
        return t, f, (t - f) / 2

    point = diffs(np.ones(n))
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
    boot = np.stack(diffs(w))
    boot = boot[:, np.isfinite(boot).all(axis=0)]
    out = {"n_boot_used": boot.shape[1]}
    for name, p, s in zip(("tpr", "fpr", "balanced_accuracy"), point, boot):
        lo, hi = np.quantile(s, [0.025, 0.975])
        out[name] = {"diff": float(p), "ci95": (float(lo), float(hi))}
    return out
