"""Faz 1 duman testi: repodaki FunctionalPredictor'ın faildetect ortamında çalıştığını kontrol eder.

Amaç SADECE bağımlılık ve arayüz kontrolü: sonuç anlamlı değil.
  - Duman testi policy'si kötü olduğu için başarılı rollout yok denecek kadar az. Gerçek
    kalibrasyon başarılı rollout'larla yapılır; o iş Faz 7'de.
  - Burada başarı etiketine bakılmadan rollout'ların yarısı "eğitim", yarısı "kalibrasyon"
    kümesi olarak kullanılır.

Kontrol edilenler:
  1. timeseries_cp paketinin, repodaki plot_with_CP_band.py ile aynı şekilde import edilmesi
  2. get_one_sided_prediction_band'ın (Tfunc modülasyonu, ortalama regresyonu; repoyla aynı
     ayarlar, plot_with_CP_band.py:207-210) hata vermeden çalışması
  3. çıkan bandın şeklinin (1, uzunluk) ve değerlerinin sonlu olması

Girdi: smoke_rollout.py'nin yazdığı results/smoke/rollout_*/scores.npz dosyaları.
Kullanım (proje kökünden):
    bash colab/run.sh python colab/smoke_calib_check.py
    bash colab/smoke_test.sh calib_check
"""
import argparse
import pathlib
import sys
import traceback

import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
FD_DIR = PROJECT_DIR / "third_party" / "FAIL-Detect"
sys.path.insert(0, str(FD_DIR / "UQ_test"))


def check_one(scores_path, alpha):
    from timeseries_cp.methods.functional_predictor import FunctionalPredictor, ModulationType
    from timeseries_cp.utils.data_utils import RegressionType

    data = np.load(scores_path)
    scores = np.asarray(data["scores"], dtype=float)  # (rollout, sorgu)
    success = np.asarray(data["success"])
    n, length = scores.shape
    if n < 2:
        raise RuntimeError(f"en az 2 rollout gerekli, {n} var")
    n_train = n // 2
    train, cal = scores[:n_train], scores[n_train:]

    predictor = FunctionalPredictor(modulation_type=ModulationType.Tfunc,
                                    regression_type=RegressionType.Mean)
    band = predictor.get_one_sided_prediction_band(train, cal, alpha=alpha, lower_bound=False)
    band = np.asarray(band)
    if band.shape != (1, length):
        raise RuntimeError(f"bant şekli (1, {length}) bekleniyordu, {band.shape} geldi")
    if not np.all(np.isfinite(band)):
        raise RuntimeError("bantta sonlu olmayan değer var")

    alarms = (scores > band).any(axis=1)  # logpZO'da yüksek skor = anomali (lb=False)
    return (f"{n} rollout ({int(success.sum())} başarılı), {length} sorgu, "
            f"eğitim/kalibrasyon {n_train}/{n - n_train}, bant [{band.min():.3g}, {band.max():.3g}], "
            f"alarm veren rollout: {int(alarms.sum())}/{n} (anlamlı değil)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    files = sorted((PROJECT_DIR / "results" / "smoke").glob("rollout_*/scores.npz"))
    if not files:
        sys.exit("KALDI: results/smoke/rollout_*/scores.npz bulunamadı. "
                 "Önce: bash colab/smoke_test.sh rollout")

    ok_all = True
    for f in files:
        try:
            detail = check_one(f, args.alpha)
            print(f"[GEÇTİ] {f.parent.name}: {detail}")
        except Exception as exc:
            traceback.print_exc()
            print(f"[KALDI] {f.parent.name}: {type(exc).__name__}: {exc}")
            ok_all = False
    print("\nFunctionalPredictor kontrolü:", "GEÇTİ" if ok_all else "KALDI")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
