"""Etiketlerin uyumu ve ortak onset'ler.

Girdi: results/onset/labels/*.json (kişi başına bir dosya), results/onset/key.json
Çıktı: results/onset/agreement.json, results/onset/onsets.csv

  python onset/agreement.py
"""
import csv
import itertools
import json
import math
import pathlib

import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
STEPS_PER_QUERY = 8


def fleiss_kappa(ratings):
    """ratings: (n, kişi) kategori. Herkes hep aynı kategoriyi verdiyse tanımsızdır (nan)."""
    ratings = np.asarray(ratings)
    n, r = ratings.shape
    counts = np.stack([(ratings == c).sum(1) for c in np.unique(ratings)], 1)
    expected = ((counts.sum(0) / (n * r)) ** 2).sum()
    observed = ((counts ** 2).sum(1) - r).mean() / (r * (r - 1))
    return math.nan if expected == 1 else float((observed - expected) / (1 - expected))


def load_labels(directory, set_id):
    out = {}
    for path in sorted(directory.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["set_id"] != set_id:
            raise SystemExit(f"HATA: {path.name} başka bir etiketleme setine ait")
        if d["labeler"] in out:
            raise SystemExit(f"HATA: {d['labeler']} için birden fazla dosya var; yalnız sonuncusunu bırakın")
        out[d["labeler"]] = d["labels"]
    return out


def analyze(key, labels):
    missing = [f"{name}: {item['id']}" for item in key["items"] for name in item["labelers"]
               if item["id"] not in labels.get(name, {})]
    if missing:
        raise SystemExit(f"HATA: {len(missing)} etiket eksik: " + ", ".join(missing[:20]))
    rows, steps, flags = [], [], []
    for item in key["items"]:
        mine = [labels[name][item["id"]] for name in item["labelers"]]
        s, f = [m["step"] for m in mine], [bool(m["ambiguous"]) for m in mine]
        rows.append({"id": item["id"], "condition": item["condition"], "seed": item["seed"], "n_labelers": len(mine),
                     "onset_step": float(np.median(s)), "ambiguous": sum(f) * 2 > len(f)})
        if len(mine) > 1:
            steps.append(s)
            flags.append(f)
    steps = np.array(steps)
    pairs = np.abs(np.stack([steps[:, a] - steps[:, b] for a, b in itertools.combinations(range(steps.shape[1]), 2)]))
    return rows, {"n_shared": len(steps), "labelers": steps.shape[1],
                  "median_abs_diff_steps": float(np.median(pairs)),
                  "within_2_queries": float((np.ptp(steps, axis=1) <= 2 * STEPS_PER_QUERY).mean()),
                  "fleiss_kappa_ambiguous": fleiss_kappa(flags), "ambiguous_rate": float(np.mean(flags))}


def main():
    root = PROJECT_DIR / "results" / "onset"
    key = json.loads((root / "key.json").read_text())
    rows, stats = analyze(key, load_labels(root / "labels", key["set_id"]))
    (root / "agreement.json").write_text(json.dumps(stats, indent=1))
    with open(root / "onsets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Ortak rollout: {stats['n_shared']}, etiketleyen: {stats['labelers']}")
    print(f"Onset farkı (ikili, medyan): {stats['median_abs_diff_steps']:.0f} adım")
    print(f"Üç etiketi de 2 sorgu (16 adım) içinde kalan rollout oranı: {stats['within_2_queries']:.2f}")
    print(f"Belirsizlik bayrağı: Fleiss kappa {stats['fleiss_kappa_ambiguous']:.2f}, işaretlenme oranı {stats['ambiguous_rate']:.2f}")


if __name__ == "__main__":
    main()
