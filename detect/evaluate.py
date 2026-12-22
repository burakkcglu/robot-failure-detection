"""Skorlardan alarm eşiği ve sonuç tabloları. Yalnız results/scores okunur; GPU ve simülatör gerekmez.

Ana ayar: alfa 0.05, K örneğin ortalaması, bölümün 50 sorgusunun tamamı (ortam başarıda durmuyor).
Ek duyarlılık satırları:
  tek_ornek     yalnız uygulanan aksiyon örneği (A ve rnd)
  basarida_dur  başarılı rollout'lar başarı anında bitmiş sayılır; kalibrasyonda son skor ufka taşınır

Çıktı: results/detection/metrics.csv, differences.csv (eşli bootstrap), summary.md

--clip: ek analiz. Bizim varyantlar results/scores_clip'ten, karşılaştırma yöntemleri results/scores'tan okunur;
çıktı results/detection_clip/ altına yazılır.

  python detect/evaluate.py
  python detect/evaluate.py --clip
"""
import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from faildet.calibration import first_alarms, fit_band, pad_scores  # noqa: E402
from faildet.metrics import episode_metrics, paired_bootstrap, wilson_interval  # noqa: E402

ALPHAS, MAIN_ALPHA = (0.025, 0.05, 0.075, 0.10), 0.05
N_BAND = 30
STEPS_PER_QUERY = 8
METHODS = ("base", "A", "T", "S", "HA", "rnd", "logpzo_demo", "pca_kmeans")
BASELINES = ("rnd", "logpzo_demo", "pca_kmeans")
CONDITIONS = ("test_id", "test_camera", "test_friction")
PAIRS = (("A", "base"), ("T", "base"), ("S", "base"), ("S", "T"), ("base", "logpzo_demo"), ("A", "rnd"), ("HA", "T"))
MODES = ("ana", "tek_ornek", "basarida_dur")


def episode_lengths(metas, horizon, stop_at_success):
    """Her rollout'ta sayılan sorgu sayısı."""
    return [min(horizon, math.ceil(m["success_step"] / STEPS_PER_QUERY)) if stop_at_success and m["success"]
            else horizon for m in metas]


def alarms(scores, metas, alpha, mode="ana", n_band=N_BAND):
    """scores: {küme: (n, Q, K)} -> {koşul: ilk alarm sorgusu, alarm yoksa -1}"""
    x = {s: (v[..., 0] if mode == "tek_ornek" else v.mean(-1)).astype(float) for s, v in scores.items()}
    horizon = x["calib"].shape[1]

    def cut(split):
        n = episode_lengths(metas[split], horizon, mode == "basarida_dur")
        return [row[:k] for row, k in zip(x[split], n)]
    calib = pad_scores(cut("calib"), horizon)
    band = fit_band(calib[:n_band], calib[n_band:], alpha)
    return {c: first_alarms(cut(c), band.threshold) for c in CONDITIONS}


def load_scores(results, clip=False):
    root = results / ("scores_clip" if clip else "scores")
    info = json.loads((root / "rollouts.json").read_text())
    if clip and json.loads((results / "scores" / "rollouts.json").read_text())["splits"] != info["splits"]:
        sys.exit("HATA: scores ve scores_clip farklı rollout'lardan üretilmiş")
    metas = info["splits"]
    out = {}
    for method in METHODS:
        source = results / "scores" if clip and method in BASELINES else root
        for path in sorted((source / method).glob("seed_*.npz")):
            with np.load(path) as z:
                scores = {s: z[s] for s in ("calib", *CONDITIONS)}
            for s, v in scores.items():
                if len(v) != len(metas[s]):
                    sys.exit(f"HATA: {path} {s} için {len(v)} skor içeriyor, rollout sayısı {len(metas[s])}")
            out.setdefault(method, {})[int(path.stem.split("_")[1])] = scores
    if not out:
        sys.exit(f"HATA: {root} altında skor yok")
    counts = {m: sorted(v) for m, v in out.items()}
    if len({tuple(v) for v in counts.values()}) != 1:
        sys.exit(f"HATA: yöntemlerin seed'leri farklı, eğitim yarım kalmış olabilir: {counts}")
    return out, metas, info["configs"]


def summarize(first, failure):
    """first: (seed, n) ilk alarm sorgusu. Oranlar seed ortalaması, aralık bu ortalamanın Wilson aralığı."""
    per_seed = [episode_metrics(f >= 0, failure) for f in first]
    row = {"n_failure": per_seed[0]["n_failure"], "n_success": per_seed[0]["n_success"]}
    for name, count, n in (("tpr", "tp", row["n_failure"]), ("fpr", "fp", row["n_success"])):
        rates = [m[name] for m in per_seed]
        lo, hi = wilson_interval(float(np.mean([m[count] for m in per_seed])), n)
        row.update({name: float(np.mean(rates)), f"{name}_lo": lo, f"{name}_hi": hi,
                    f"{name}_seed_min": min(rates), f"{name}_seed_max": max(rates)})
    ba = [m["balanced_accuracy"] for m in per_seed]
    row.update(ba=float(np.mean(ba)), ba_seed_min=min(ba), ba_seed_max=max(ba))
    # Makaledeki ağırlıklı doğruluk: beta = başarılı oranı, WA = beta TPR + (1 - beta) TNR
    n = row["n_failure"] + row["n_success"]
    beta = row["n_success"] / n
    row["wa"] = float(np.mean([beta * m["tpr"] + (1 - beta) * (1 - m["fpr"]) for m in per_seed])) if 0 < beta < 1 else math.nan
    hit = first[:, failure]
    row["median_alarm_step"] = float(np.median(hit[hit >= 0]) * STEPS_PER_QUERY) if (hit >= 0).any() else math.nan
    return row


def evaluate(results, n_boot=10000, n_band=N_BAND, clip=False):
    scores, metas, configs = load_scores(results, clip)
    failure = {c: np.array([not m["success"] for m in metas[c]]) for c in CONDITIONS}
    rows, main = [], {}
    for mode in MODES:
        for method, by_seed in scores.items():
            if mode == "tek_ornek" and by_seed[min(by_seed)]["calib"].shape[-1] == 1:
                continue
            for alpha in ALPHAS:
                firsts = [alarms(by_seed[s], metas, alpha, mode, n_band) for s in sorted(by_seed)]
                for c in CONDITIONS:
                    first = np.stack([f[c] for f in firsts])
                    row = {"mode": mode, "method": method, "condition": c, "alpha": alpha, "n_seeds": len(first),
                           **summarize(first, failure[c])}
                    shift = configs[c]["shift_step"]
                    # Değişiklik sorgu başında yapılır; etkisi ilk kez bir sonraki sorgunun gözleminde görülür.
                    row["alarm_before_shift"] = (float(((first >= 0) & (first * STEPS_PER_QUERY <= shift)).mean())
                                                 if shift else math.nan)
                    rows.append(row)
                    if mode == "ana" and alpha == MAIN_ALPHA:
                        main[method, c] = first >= 0
    diffs = []
    for a, b in PAIRS:
        for c in CONDITIONS:
            if (a, c) in main and (b, c) in main:
                d = paired_bootstrap(main[a, c], main[b, c], failure[c], n_boot)
                for name in ("tpr", "fpr", "balanced_accuracy"):
                    lo, hi = d[name]["ci95"]
                    diffs.append({"a": a, "b": b, "condition": c, "metric": name, "diff": d[name]["diff"],
                                  "lo": lo, "hi": hi})
    return rows, diffs, configs


def markdown(rows, diffs, configs):
    def rate(r, k):
        return f"{r[k]:.2f} [{r[k + '_lo']:.2f}, {r[k + '_hi']:.2f}]"

    def table(selected):
        lines = ["| yöntem | TPR | FPR | BA (seed min-max) | WA | medyan ilk alarm adımı |", "|---|---|---|---|---|---|"]
        for r in selected:
            lines.append(f"| {r['method']} | {rate(r, 'tpr')} | {rate(r, 'fpr')} | {r['ba']:.2f} "
                         f"({r['ba_seed_min']:.2f}-{r['ba_seed_max']:.2f}) | {r['wa']:.2f} | {r['median_alarm_step']:.0f} |")
        return lines
    out = ["# Dedektör sonuçları", "",
           f"Kamera kayması {configs['test_camera']['shift_value']} m (adım {configs['test_camera']['shift_step']}), "
           f"sürtünme x{configs['test_friction']['shift_value']} (adım {configs['test_friction']['shift_step']}). "
           "TPR: yakalanan başarısız rollout oranı. FPR: boşa alarm verilen başarılı rollout oranı. "
           "Köşeli parantez: Wilson %95, seed ortalaması üzerinden. WA: makaledeki ağırlıklı doğruluk."]
    for mode in MODES:
        for c in CONDITIONS:
            sel = [r for r in rows if r["mode"] == mode and r["condition"] == c and r["alpha"] == MAIN_ALPHA]
            if sel:
                few = " (20'den az başarısız: keşifsel)" if sel[0]["n_failure"] < 20 else ""
                out += ["", f"## {c}, {mode}, alfa {MAIN_ALPHA}: {sel[0]['n_failure']} başarısız, "
                            f"{sel[0]['n_success']} başarılı{few}", "", *table(sel)]
    out += ["", f"## Farklar (A - B), alfa {MAIN_ALPHA}, eşli bootstrap %95", "",
            "| A - B | koşul | TPR | FPR | BA |", "|---|---|---|---|---|"]
    by = {(d["a"], d["b"], d["condition"], d["metric"]): d for d in diffs}
    for a, b, c in dict.fromkeys((d["a"], d["b"], d["condition"]) for d in diffs):
        cells = [by[a, b, c, m] for m in ("tpr", "fpr", "balanced_accuracy")]
        out.append(f"| {a} - {b} | {c} | " + " | ".join(
            f"{d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" for d in cells) + " |")
    out += ["", "## Alfa taraması (ana ayar): TPR / FPR", "",
            "| yöntem | koşul | " + " | ".join(map(str, ALPHAS)) + " |", "|---|---|" + "---|" * len(ALPHAS)]
    grid = {(r["method"], r["condition"], r["alpha"]): r for r in rows if r["mode"] == "ana"}
    for m, c in dict.fromkeys(k[:2] for k in grid):
        out.append(f"| {m} | {c} | " + " | ".join(
            f"{grid[m, c, a]['tpr']:.2f} / {grid[m, c, a]['fpr']:.2f}" for a in ALPHAS) + " |")
    out += ["", "## Kamera değişikliğinden önce alarm verilen rollout oranı (ana ayar)", ""]
    out += [f"- {r['method']}: {r['alarm_before_shift']:.2f}" for r in rows
            if r["mode"] == "ana" and r["condition"] == "test_camera" and r["alpha"] == MAIN_ALPHA]
    return "\n".join(out) + "\n"


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", action="store_true")
    clip = p.parse_args().clip
    results = PROJECT_DIR / "results"
    rows, diffs, configs = evaluate(results, clip=clip)
    out = results / ("detection_clip" if clip else "detection")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "metrics.csv", rows)
    if diffs:
        write_csv(out / "differences.csv", diffs)
    text = markdown(rows, diffs, configs)
    if clip:
        text = ("**Ek analiz (test sonuçları görüldükten sonra):** base, A, T ve S'de standardize girdiler sınırlandı.\n\n"
                + text)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
