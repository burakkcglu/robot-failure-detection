"""results/rollouts altındaki her kümenin rollout sayısı ve başarı oranı (Wilson %95 aralığıyla).

Kullanım (proje kökünden):
  bash colab/run.sh python collect/summary.py             # bütün kümeler
  bash colab/run.sh python collect/summary.py shift_pilot  # adı bununla başlayanlar
"""
import json
import pathlib
import sys

import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from faildet.metrics import wilson_interval  # noqa: E402

ROOT = PROJECT_DIR / "results" / "rollouts"


def summarize(directory):
    metas = []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path) as z:
            metas.append(json.loads(str(z["meta"])))
    n, k = len(metas), sum(m["success"] for m in metas)
    steps = [m["success_step"] for m in metas if m["success"]]
    return n, k, (int(np.median(steps)) if steps else None)


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    dirs = sorted(d for d in ROOT.glob(f"{prefix}*") if d.is_dir() and not d.name.startswith("_"))
    if not dirs:
        sys.exit(f"{ROOT} altında '{prefix}' ile başlayan küme yok")
    print(f"{'küme':34s} {'n':>5s} {'başarı':>7s} {'oran':>6s}  {'%95 aralık':13s} {'medyan adım':>11s}")
    for d in dirs:
        n, k, med = summarize(d)
        lo, hi = wilson_interval(k, n)
        rate = f"{k / n:.2f}" if n else "-"
        ci = f"[{lo:.2f}, {hi:.2f}]" if n else "-"
        print(f"{d.name:34s} {n:5d} {k:7d} {rate:>6s}  {ci:13s} {med if med is not None else '-':>11}")


if __name__ == "__main__":
    main()
