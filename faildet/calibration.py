"""Zamana bağlı alarm eşiği (tek taraflı fonksiyonel conformal bant).

Yalnızca başarılı rollout'ların skorlarından öğrenilir:
  1. Bant grubu   : ortalama skor eğrisi ve her sorgudaki oynaklık (modülasyon).
  2. Quantile grubu: her rollout'un ortalamadan en büyük standardize yukarı sapması.
     Bu sapmaların ceil((m+1)(1-alpha))'ıncı küçüğü bant genişliğidir.
  eşik(t) = ortalama(t) + genişlik * modülasyon(t),  alarm: skor(t) > eşik(t)

Modülasyon FAIL-Detect'teki Tfunc ile aynıdır. Fark genişlikte: orada interpolasyonlu
np.quantile kullanılıyor, burada sonlu örnek garantisi veren sıra istatistiği.
"""
import math
from dataclasses import dataclass

import numpy as np

_EPS = 1e-8


def conformal_rank(n, alpha):
    """ceil((n+1)(1-alpha)), kayan nokta artığına dayanıklı (ör. 40*0.975 = 39)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha (0, 1) aralığında olmalı: {alpha}")
    return math.ceil((n + 1) * (1.0 - alpha) - 1e-9)


def pad_scores(scores, horizon):
    """Farklı uzunluktaki skor dizilerini (n, horizon) matrise çevirir; son skor ufka taşınır."""
    out = np.empty((len(scores), horizon), dtype=float)
    for i, s in enumerate(scores):
        s = np.asarray(s, dtype=float)
        if s.ndim != 1 or not 0 < len(s) <= horizon:
            raise ValueError(f"{i}. skor dizisinin uzunluğu 1..{horizon} olmalı, şekli {s.shape}")
        if not np.isfinite(s).all():
            raise ValueError(f"{i}. skor dizisinde NaN/Inf var")
        out[i, :len(s)] = s
        out[i, len(s):] = s[-1]
    return out


@dataclass(frozen=True)
class Band:
    mean: np.ndarray
    modulation: np.ndarray
    width: float
    alpha: float

    @property
    def threshold(self):
        if math.isinf(self.width):
            return np.full_like(self.mean, np.inf)
        return self.mean + self.width * self.modulation


def _modulation(scores, mean, alpha):
    dev = np.abs(scores - mean)
    peak = dev.max(axis=1)
    k = conformal_rank(len(scores), alpha)
    if k <= len(scores):
        dev = dev[peak <= np.sort(peak)[k - 1]]
    return dev.max(axis=0) + _EPS


def fit_band(band_scores, quantile_scores, alpha):
    """İki ayrı başarılı rollout grubundan bant. Girdiler (n, T) ve (m, T).

    m bu alpha için çok küçükse garanti verilemez; genişlik sonsuz olur ve hiç alarm verilmez.
    """
    a, b = np.asarray(band_scores, float), np.asarray(quantile_scores, float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Şekiller uyuşmuyor: {a.shape}, {b.shape}")
    if len(a) < 2 or len(b) < 1:
        raise ValueError("Bant grubu en az 2, quantile grubu en az 1 rollout içermeli")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Kalibrasyon skorlarında NaN/Inf var")
    mean = a.mean(axis=0)
    mod = _modulation(a, mean, alpha)
    sup = ((b - mean) / mod).max(axis=1)
    k = conformal_rank(len(b), alpha)
    width = float(np.sort(sup)[k - 1]) if k <= len(b) else math.inf
    return Band(mean=mean, modulation=mod, width=width, alpha=alpha)


def first_alarms(scores, threshold):
    """Her rollout'un ilk alarm sorgusu, alarm yoksa -1. Yalnızca gerçek sorgulara bakılır
    (scores doldurulmamış, farklı uzunlukta diziler olabilir)."""
    threshold = np.asarray(threshold, float)
    out = np.full(len(scores), -1, dtype=int)
    for i, s in enumerate(scores):
        s = np.asarray(s, dtype=float)
        if len(s) > len(threshold):
            raise ValueError(f"{i}. rollout ({len(s)} sorgu) eşikten ({len(threshold)}) uzun")
        if not np.isfinite(s).all():
            raise ValueError(f"{i}. rollout skorlarında NaN/Inf var")
        hit = np.flatnonzero(s > threshold[:len(s)])
        if len(hit):
            out[i] = hit[0]
    return out
