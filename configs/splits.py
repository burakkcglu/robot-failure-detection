"""configs/splits.yaml okuyucusu.

Her aralık yarı açık [start, end). Yükleme sırasında şunlar kontrol edilir:
  - start < end, ikisi de tam sayı
  - split'ler birbiriyle kesişmiyor
  - hiçbir split ayrılmış (reserved) aralıklarla kesişmiyor (ör. repo'nun test seed'leri)
Bir kontrol başarısız olursa ValueError atılır.
"""
import pathlib

import yaml

SPLITS_PATH = pathlib.Path(__file__).resolve().parent / "splits.yaml"


def _check_range(name, r):
    if (not isinstance(r, (list, tuple)) or len(r) != 2
            or not all(isinstance(x, int) for x in r)):
        raise ValueError(f"'{name}' aralığı [start, end] biçiminde iki tam sayı olmalı: {r!r}")
    if not r[0] < r[1]:
        raise ValueError(f"'{name}' aralığı boş ya da ters: {r!r}")
    return tuple(r)


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def load_splits(path=SPLITS_PATH):
    """{'splits': {ad: (start, end)}, 'reserved': {ad: (start, end)}} döndürür."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    splits = {k: _check_range(k, v) for k, v in (raw.get("splits") or {}).items()}
    reserved = {k: _check_range(k, v) for k, v in (raw.get("reserved") or {}).items()}
    names = sorted(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if _overlaps(splits[a], splits[b]):
                raise ValueError(f"Split'ler kesişiyor: {a} {splits[a]} ve {b} {splits[b]}")
        for r, rr in reserved.items():
            if _overlaps(splits[a], rr):
                raise ValueError(f"Split '{a}' {splits[a]} ayrılmış aralık '{r}' {rr} ile kesişiyor")
    return {"splits": splits, "reserved": reserved}


def get_seeds(name, n=None, path=SPLITS_PATH):
    """Split'in ilk n seed'i (n=None ise hepsi). n aralıktan büyükse ValueError."""
    start, end = load_splits(path)["splits"][name]
    size = end - start
    if n is None:
        n = size
    if n > size:
        raise ValueError(f"'{name}' aralığında {size} seed var, {n} istendi")
    return list(range(start, start + n))
