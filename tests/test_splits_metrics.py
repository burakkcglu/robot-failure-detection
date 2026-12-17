"""Yerelde çalışan testler (simülasyon gerekmez):  python -m pytest tests  ya da  python tests/test_splits_metrics.py"""
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.splits import get_seeds, load_splits  # noqa: E402
from eval.metrics import wilson_interval  # noqa: E402


def test_repo_splits_valid():
    s = load_splits()
    assert "pilot_select" in s["splits"] and "pilot_confirm" in s["splits"]
    sel, conf = set(get_seeds("pilot_select")), set(get_seeds("pilot_confirm"))
    assert not sel & conf
    assert not any(100000 <= x < 110000 for x in sel | conf)


def _write(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
    f.write(text)
    f.close()
    return f.name


def _raises(text):
    try:
        load_splits(_write(text))
    except ValueError:
        return True
    return False


def test_overlap_detected():
    assert _raises("splits:\n  a: [0, 10]\n  b: [9, 20]\n")
    assert not _raises("splits:\n  a: [0, 10]\n  b: [10, 20]\n")  # yarı açık: değmesi serbest
    assert _raises("reserved:\n  r: [5, 6]\nsplits:\n  a: [0, 10]\n")
    assert _raises("splits:\n  a: [10, 10]\n")


def test_get_seeds_n():
    assert get_seeds("pilot_select", 3) == [500000, 500001, 500002]


def test_wilson():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.29          # bilinen değer: 0.2775
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and 0.71 < lo < 0.73
    lo, hi = wilson_interval(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert all(x != x for x in wilson_interval(0, 0))  # nan


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("GEÇTİ", name)
