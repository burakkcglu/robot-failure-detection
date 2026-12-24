"""Onset etiketleme sayfasını üretir: tek HTML dosyası, kurulum gerektirmez, tarayıcıda açılır.

Başarısız test rollout'larından sabit tohumla seçim yapılır (koşul başına eşit). Ortak olanları herkes,
kalanları tek kişi etiketler. Sayfada koşul, seed ve dedektör çıktısı yoktur; eşleme key.json'dadır.

Çıktı: results/onset/etiketleme.html, results/onset/key.json

İkinci set (--set2): 1. sette olmayan başarısız rollout'lardan koşul başına 15 tane, hepsi tek kişilik
(kişi başına koşul başına 5). Uyum 1. setin ortak kayıtlarıyla ölçülür; 2. set onset ve hata türü sayısını artırır.
Çıktı: results/onset/set2/etiketleme_2.html, results/onset/set2/key.json, etiketler results/onset/set2/labels/

  python onset/build.py
  python onset/build.py --set2
"""
import argparse
import base64
import hashlib
import io
import json
import pathlib

import numpy as np
from PIL import Image

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE = pathlib.Path(__file__).resolve().parent / "template.html"
CONDITIONS = ("test_id", "test_camera", "test_friction")
LABELERS = ("Burak", "Kudret", "Enes")
FRAME_EVERY = 2     # collect_rollouts.py: i. kare, (i+1)*2 adım sonrasını gösterir
COLS = 20


def select(splits, labelers=LABELERS, n_shared=5, n_extra=5, seed=0):
    """Koşul başına n_shared ortak ve n_extra tek kişilik başarısız rollout; sıra karıştırılır."""
    rng = np.random.default_rng(seed)
    shared, extra = [], []
    for c in CONDITIONS:
        failed = sorted(m["seed"] for m in splits[c] if not m["success"])
        if len(failed) < n_shared + n_extra:
            raise SystemExit(f"HATA: {c} içinde {len(failed)} başarısız rollout var, {n_shared + n_extra} gerekli")
        picked = [(c, int(s)) for s in rng.permutation(failed)[:n_shared + n_extra]]
        shared += picked[:n_shared]
        extra += picked[n_shared:]
    items = [{"condition": c, "seed": s, "labelers": list(labelers)} for c, s in (shared[i] for i in rng.permutation(len(shared)))]
    items += [{"condition": c, "seed": s, "labelers": [labelers[i % len(labelers)]]}
              for i, (c, s) in enumerate(extra[j] for j in rng.permutation(len(extra)))]
    return [{"id": f"R{i + 1:02d}", **item} for i, item in enumerate(items)]


def select_more(splits, exclude, labelers=LABELERS, n=15, seed=1):
    """2. set: koşul başına n yeni başarısız rollout (exclude hariç), her biri tek kişiye; sıra karıştırılır."""
    rng = np.random.default_rng(seed)
    picked = []
    for c in CONDITIONS:
        failed = sorted(m["seed"] for m in splits[c] if not m["success"] and (c, m["seed"]) not in exclude)
        if len(failed) < n:
            raise SystemExit(f"HATA: {c} içinde 1. sette olmayan {len(failed)} başarısız rollout var, {n} gerekli")
        picked += [(c, int(s), [labelers[k % len(labelers)]]) for k, s in enumerate(rng.permutation(failed)[:n])]
    return [{"id": f"S{i + 1:02d}", "condition": c, "seed": s, "labelers": who}
            for i, (c, s, who) in enumerate(picked[j] for j in rng.permutation(len(picked)))]


def sprite(frames, quality=88):
    """(F, 84, 84, 3) uint8 -> bütün kareleri yan yana içeren JPEG, base64."""
    n, h, w, _ = frames.shape
    rows = -(-n // COLS)
    sheet = np.zeros((rows * h, COLS * w, 3), np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, COLS)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = f
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, "JPEG", quality=quality, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode()


def build(results, labelers=LABELERS, n_shared=5, n_extra=5, seed=0, second=False):
    out = results / "onset"
    meta_path = results / "scores" / "rollouts.json"
    if not meta_path.is_file():
        raise SystemExit(f"HATA: {meta_path} yok. Önce detect/run_detectors.py çalışmalı.")
    splits = json.loads(meta_path.read_text())["splits"]
    if second:
        first = json.loads((out / "key.json").read_text())["items"]
        items = select_more(splits, {(i["condition"], i["seed"]) for i in first}, labelers)
        out = out / "set2"
    else:
        items = select(splits, labelers, n_shared, n_extra, seed)
    set_id = hashlib.sha256(json.dumps(items).encode()).hexdigest()[:12]
    key_path = out / "key.json"
    if key_path.is_file() and json.loads(key_path.read_text())["set_id"] != set_id:
        raise SystemExit(f"HATA: {key_path} farklı bir seçime ait. Etiketleme başladıysa seçimi değiştirmeyin.")
    runs = []
    for item in items:
        with np.load(results / "rollouts" / item["condition"] / f"{item['seed']}.npz") as z:
            frames = z["frames"]
        runs.append({"id": item["id"], "labelers": item["labelers"], "n": len(frames), "cams": [sprite(frames[:, c]) for c in (0, 1)]})
        print(f"  {item['id']} hazır", flush=True)
    data = {"set_id": set_id, "labelers": list(labelers), "cols": COLS, "size": int(frames.shape[2]),
            "frame_every": FRAME_EVERY, "runs": runs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    key_path.write_text(json.dumps({"set_id": set_id, "items": items}, indent=1))
    page = out / ("etiketleme_2.html" if second else "etiketleme.html")
    page.write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
    print(f"Yazıldı: {page} ({page.stat().st_size / 1e6:.0f} MB), {len(items)} rollout")
    return page


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labelers", nargs="+", default=list(LABELERS))
    p.add_argument("--set2", action="store_true", help="1. sette olmayan başarısız rollout'lardan ikinci set")
    args = p.parse_args()
    build(PROJECT_DIR / "results", tuple(args.labelers), second=args.set2)


if __name__ == "__main__":
    main()
