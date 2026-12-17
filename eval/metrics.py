"""Değerlendirme metrikleri. Şimdilik: Wilson skor aralığı (Faz 2 başarı oranı, Faz 8 TPR/FPR)."""
import math

# İki taraflı %95 için standart normal quantile'ı.
Z95 = 1.959963984540054


def wilson_interval(k, n, z=Z95):
    """k başarı / n deneme için Wilson skor aralığı (alt, üst). n=0 ise (nan, nan)."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Geçersiz k={k}, n={n}")
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)   # uçlarda kayan nokta artığı kalmasın
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)
