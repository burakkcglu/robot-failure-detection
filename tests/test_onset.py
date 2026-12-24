"""Onset etiketleme: seçim, sayfa üretimi ve uyum ölçüleri."""
import base64
import io
import json
import math
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
Image = pytest.importorskip("PIL.Image")

from onset import build as ob  # noqa: E402
from onset.agreement import analyze, fleiss_kappa, load_labels, load_onsets, majority_type  # noqa: E402

SPLITS = {c: [{"seed": 1000 * i + j, "success": j % 2 == 0} for j in range(40)] for i, c in enumerate(ob.CONDITIONS)}


def test_selection_is_balanced_failed_only_and_fixed():
    items = ob.select(SPLITS)
    assert items == ob.select(SPLITS) and len(items) == 30 == len({(i["condition"], i["seed"]) for i in items})
    assert all(i["seed"] % 2 == 1 for i in items)
    shared = [i for i in items if len(i["labelers"]) == 3]
    assert [i["id"] for i in shared] == [f"R{k:02d}" for k in range(1, 16)]
    for c in ob.CONDITIONS:
        assert sum(i["condition"] == c for i in shared) == 5 and sum(i["condition"] == c for i in items) == 10
    for name in ob.LABELERS:
        assert sum(name in i["labelers"] for i in items) == 20


def test_second_set_excludes_first_and_is_balanced():
    splits = {c: [{"seed": 1000 * i + j, "success": j % 2 == 0} for j in range(60)] for i, c in enumerate(ob.CONDITIONS)}
    first = ob.select(splits)
    items = ob.select_more(splits, {(i["condition"], i["seed"]) for i in first})
    assert items == ob.select_more(splits, {(i["condition"], i["seed"]) for i in first}) and len(items) == 45
    assert not {(i["condition"], i["seed"]) for i in items} & {(i["condition"], i["seed"]) for i in first}
    assert all(i["seed"] % 2 == 1 and len(i["labelers"]) == 1 and i["id"].startswith("S") for i in items)
    for name in ob.LABELERS:
        for c in ob.CONDITIONS:
            assert sum(i["labelers"] == [name] and i["condition"] == c for i in items) == 5
    with pytest.raises(SystemExit):
        ob.select_more(splits, {(i["condition"], i["seed"]) for i in first}, n=21)   # 30 - 10 = 20 kaldı


def test_page_has_frames_in_order_and_hides_the_key(tmp_path):
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "rollouts.json").write_text(json.dumps({"splits": SPLITS}))
    for c in ob.CONDITIONS:
        (tmp_path / "rollouts" / c).mkdir(parents=True)
    for item in ob.select(SPLITS):
        frames = np.zeros((30, 2, 84, 84, 3), np.uint8) + np.arange(30, dtype=np.uint8)[:, None, None, None, None] * 8
        np.savez(tmp_path / "rollouts" / item["condition"] / f"{item['seed']}.npz", frames=frames)
    text = ob.build(tmp_path).read_text(encoding="utf-8")
    data = json.loads(re.search(r"^const D = (.*);$", text, re.M).group(1))
    assert set(data["runs"][0]) == {"id", "labelers", "n", "cams"}
    assert not any(c in text for c in ob.CONDITIONS)
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(data["runs"][0]["cams"][0]))))
    assert abs(int(sheet[84 + 40, 84 * 3 + 40, 0]) - 23 * 8) <= 2        # 23. kare: 2. satır, 4. sütun
    key = json.loads((tmp_path / "onset" / "key.json").read_text())
    assert key["set_id"] == data["set_id"]
    with pytest.raises(SystemExit):
        ob.build(tmp_path, seed=1)                                       # seçim sonradan değişemez


def test_fleiss_kappa():
    assert fleiss_kappa([[1, 1, 1], [0, 0, 0]]) == 1
    assert math.isnan(fleiss_kappa([[0, 0, 0], [0, 0, 0]]))
    # p = 3/6; gözlenen uyum 1/3, beklenen 1/2
    assert np.isclose(fleiss_kappa([[1, 1, 0], [0, 0, 1]]), (1 / 3 - 1 / 2) / (1 / 2))


def test_agreement(tmp_path):
    names = list(ob.LABELERS)
    key = {"set_id": "x", "items": [{"id": "R01", "condition": "test_id", "seed": 1, "labelers": names},
                                    {"id": "R02", "condition": "test_id", "seed": 2, "labelers": names},
                                    {"id": "R03", "condition": "test_id", "seed": 3, "labelers": names[:1]}]}
    steps = {"R01": [100, 104, 116], "R02": [100, 110, 118], "R03": [50]}
    for i, name in enumerate(names):
        lab = {k: {"step": v[i], "type": "kayma", "ambiguous": k == "R02" and i < 2, "note": ""}
               for k, v in steps.items() if i < len(v)}
        (tmp_path / f"{name}.json").write_text(json.dumps({"set_id": "x", "labeler": name, "labels": lab}))
    labels = load_labels(tmp_path, "x")
    rows, stats = analyze(key, labels)
    assert [r["onset_step"] for r in rows] == [104, 110, 50] and [r["ambiguous"] for r in rows] == [False, True, False]
    assert stats["n_shared"] == 2 and stats["within_2_queries"] == 0.5
    assert stats["median_abs_diff_steps"] == np.median([4, 16, 12, 10, 18, 8])
    del labels["Enes"]["R02"]
    with pytest.raises(SystemExit):
        analyze(key, labels)
    with pytest.raises(SystemExit):
        load_labels(tmp_path, "y")


def test_majority_type():
    assert majority_type(["kayma"]) == "kayma" and majority_type(["kayma", "takilma", "kayma"]) == "kayma"
    assert majority_type(["kayma", "takilma", "kacirma"]) == "karisik"


def test_onsets_combine_sets_only_when_second_is_labelled(tmp_path, capsys):
    def write(folder, set_id, items, labels_by_name):
        (folder / "labels").mkdir(parents=True)
        (folder / "key.json").write_text(json.dumps({"set_id": set_id, "items": items}))
        for name, lab in labels_by_name.items():
            (folder / "labels" / f"{name}.json").write_text(json.dumps({"set_id": set_id, "labeler": name, "labels": lab}))
    names = list(ob.LABELERS)
    lab = lambda step, kind: {"step": step, "type": kind, "ambiguous": False, "note": ""}   # noqa: E731
    write(tmp_path, "a", [{"id": "R01", "condition": "test_id", "seed": 1, "labelers": names}],
          {n: {"R01": lab(40 + 8 * i, ["kayma", "kayma", "takilma"][i])} for i, n in enumerate(names)})
    second = [{"id": "S01", "condition": "test_camera", "seed": 7, "labelers": ["Enes"]}]
    (tmp_path / "set2").mkdir()
    (tmp_path / "set2" / "key.json").write_text(json.dumps({"set_id": "b", "items": second}))
    rows, stats = load_onsets(tmp_path)                                  # 2. set etiketsiz: yalnız 1. set
    assert [(r["id"], r["type"], r["set"]) for r in rows] == [("R01", "kayma", 1)] and stats["n_shared"] == 1
    assert "2. set" in capsys.readouterr().err
    (tmp_path / "set2" / "key.json").unlink()
    write(tmp_path / "set2", "b", second, {"Enes": {"S01": lab(96, "kacirma")}})
    rows, _ = load_onsets(tmp_path)
    assert [(r["id"], r["onset_step"], r["type"], r["set"]) for r in rows][1] == ("S01", 96, "kacirma", 2)
    (tmp_path / "set2" / "labels" / "Enes.json").write_text(json.dumps({"set_id": "b", "labeler": "Enes", "labels": {}}))
    with pytest.raises(SystemExit):                                      # eksik etiket sessizce atlanmaz
        load_onsets(tmp_path)
