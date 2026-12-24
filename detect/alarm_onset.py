"""Alarm, hata başlangıcından (onset) önce mi sonra mı geliyor?

Etiketlenmiş başarısız rollout'larda (results/onset, varsa 2. set de) her yöntemin ilk alarmı onset ile karşılaştırılır:
  onset'e kadar   ilk alarm onset adımında ya da daha önce
  sonra           ilk alarm onset'ten sonra
  kaçan           hiç alarm yok
  fark            ilk alarm - onset, adım (eksi: alarm önce); yalnız alarm verilen rollout'larda
q. sorgunun alarmı 8q. adımda, o adıma kadarki gözlemlerle verilir. Onset'ten çok önceki alarmlar hatayla
ilgisiz olabilir; bu tablo aynı koşuldaki boşa alarm oranıyla (evaluate.py, FPR) birlikte okunmalıdır.

Çıktı: results/detection/alarm_onset.csv (--clip ile results/detection_clip/, bkz. evaluate.py)

  python detect/alarm_onset.py
"""
import argparse
import math
import pathlib
import sys

import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from detect.evaluate import CONDITIONS, MAIN_ALPHA, N_BAND, STEPS_PER_QUERY, alarms, load_scores, write_csv  # noqa: E402
from faildet.metrics import wilson_interval  # noqa: E402
from onset.agreement import load_onsets  # noqa: E402


def compare(alarm_query, onset):
    """alarm_query: (seed, n) ilk alarm sorgusu ya da -1; onset: (n,) adım. Oranlar seed ortalamasıdır."""
    alarm_query, onset = np.asarray(alarm_query), np.asarray(onset, float)
    hit = alarm_query >= 0
    diff = alarm_query * STEPS_PER_QUERY - onset
    by_onset = hit & (diff <= 0)
    n = len(onset)
    lo, hi = wilson_interval(float(by_onset.sum(1).mean()), n)
    d = diff[hit]
    q1, med, q3 = np.percentile(d, [25, 50, 75]) if len(d) else (math.nan,) * 3
    return {"n": n, "by_onset": float(by_onset.mean()), "by_onset_lo": lo, "by_onset_hi": hi,
            "after": float((hit & ~by_onset).mean()), "missed": float((~hit).mean()),
            "diff_median": float(med), "diff_q1": float(q1), "diff_q3": float(q3)}


def run(results, alpha=MAIN_ALPHA, n_band=N_BAND, clip=False):
    onsets, _ = load_onsets(results / "onset")
    scores, metas, _ = load_scores(results, clip)
    index = {c: {m["seed"]: i for i, m in enumerate(metas[c])} for c in CONDITIONS}
    for r in onsets:
        if metas[r["condition"]][index[r["condition"]][r["seed"]]]["success"]:
            raise SystemExit(f"HATA: {r['id']} başarılı bir rollout'a denk geliyor; key.json başka bir toplamaya ait")
    groups = {"hepsi": onsets, "ortak": [r for r in onsets if r["n_labelers"] > 1],
              **{c: [r for r in onsets if r["condition"] == c] for c in CONDITIONS},
              **{f"tür {t}": [r for r in onsets if r["type"] == t] for t in sorted({r["type"] for r in onsets})}}
    if any(r["set"] == 2 for r in onsets):
        groups["1. set"] = [r for r in onsets if r["set"] == 1]
    rows = []
    for method, by_seed in scores.items():
        first = [alarms(by_seed[s], metas, alpha, n_band=n_band) for s in sorted(by_seed)]
        for name, group in groups.items():
            q = [[f[r["condition"]][index[r["condition"]][r["seed"]]] for r in group] for f in first]
            rows.append({"method": method, "group": name, "alpha": alpha, **compare(q, [r["onset_step"] for r in group])})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", action="store_true")
    clip = p.parse_args().clip
    results = PROJECT_DIR / "results"
    rows = run(results, clip=clip)
    out = results / ("detection_clip" if clip else "detection")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "alarm_onset.csv", rows)
    print("| yöntem | grup | n | onset'e kadar | sonra | kaçan | fark, adım (çeyrekler) |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {r['group']} | {r['n']} | {r['by_onset']:.2f} [{r['by_onset_lo']:.2f}, {r['by_onset_hi']:.2f}] | "
              f"{r['after']:.2f} | {r['missed']:.2f} | {r['diff_median']:+.0f} ({r['diff_q1']:+.0f}, {r['diff_q3']:+.0f}) |")


if __name__ == "__main__":
    main()
