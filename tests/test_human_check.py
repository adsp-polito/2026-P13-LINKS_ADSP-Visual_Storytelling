"""human_check.py: sampling, rater pages, reading the sheets back, Fleiss' kappa, summary."""

from __future__ import annotations

import csv
import json
import re

import numpy as np
import pytest
from PIL import Image

from p13 import cli
from p13.common.config import load_config
from p13.common.jsonl import write_jsonl
from p13.common.schema import GeneratedStory, StoryRecord
from p13.eval import human_check
from p13.eval.blinding import read_key

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ZS = (MODEL, None, "P2")
FT = (MODEL, "adapters/e1", "P2")


def _cfg(tmp_path, *overrides):
    return load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={tmp_path / 'processed'}",
            f"output.dir={tmp_path / 'outputs'}",
            "eval.human_check_n=4",
            "eval.human_check_raters=3",
            *overrides,
        ],
    )


def _image(path, colour):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), colour).save(path)
    return str(path)


def _write_data(tmp_path, ids=("1", "2", "3", "4", "5", "6"), dataset="vist", split="val"):
    records = [
        StoryRecord(
            id=i,
            dataset=dataset,
            split=split,
            images=[
                _image(tmp_path / "img" / f"{dataset}{i}_{k}.jpg", (k * 40, 0, 0)) for k in range(3)
            ],
            story=f"human story {i}.",
        )
        for i in ids
    ]
    write_jsonl(tmp_path / "processed" / f"{dataset}_{split}.jsonl", records)


def _write_stories(path, system, ids, dataset="vist", split="val", text="story {side} {i}."):
    model, adapter, prompt_id = system
    stories = [
        GeneratedStory(
            id=i,
            dataset=dataset,
            split=split,
            model=model,
            adapter=adapter,
            prompt_id=prompt_id,
            story=text.format(side="left" if adapter is None else "right", i=i),
        )
        for i in ids
    ]
    write_jsonl(path, stories)
    return path


def _export(tmp_path, cfg=None):
    cfg = cfg or _cfg(tmp_path)
    _write_data(tmp_path)
    ids = ["1", "2", "3", "4", "5", "6"]
    left = _write_stories(tmp_path / "zs.jsonl", ZS, ids)
    right = _write_stories(tmp_path / "ft.jsonl", FT, ids)
    return cfg, human_check.export_human_check(cfg, left, right)


def _page_data(page):
    text = page.read_text(encoding="utf-8")
    raw = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)
    return json.loads(raw.group(1))


def test_sample_keys_splits_evenly_over_datasets():
    keys = [("vist", "val", str(i)) for i in range(10)] + [
        ("vwp", "train", str(i)) for i in range(3)
    ]
    chosen = human_check.sample_keys(keys, 5, seed=42)
    assert chosen == sorted(chosen)
    assert [k[0] for k in chosen].count("vist") == 3
    assert [k[0] for k in chosen].count("vwp") == 2
    assert chosen == human_check.sample_keys(keys, 5, seed=42)
    with pytest.raises(ValueError, match="fewer than 4"):
        human_check.sample_keys(keys, 8, seed=42)
    with pytest.raises(ValueError, match="positive"):
        human_check.sample_keys(keys, 0, seed=42)


def test_export_writes_blind_pages_and_a_private_key(tmp_path):
    cfg, out = _export(tmp_path)
    assert out == cfg.run_dir / "human_check"
    pages = sorted((out / "raters").glob("rater_*.html"))
    assert [p.name for p in pages] == ["rater_1.html", "rater_2.html", "rater_3.html"]
    assert not list((out / "raters").glob("*key*"))
    key = read_key(out / "private" / "key.jsonl")
    assert len(key) == 4

    orders = []
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert "adapters/e1" not in text and MODEL not in text
        data = _page_data(page)
        assert data["columns"] == list(human_check.SHEET_COLUMNS)
        assert {i["item_id"] for i in data["items"]} == set(key)
        assert all(len(i["images"]) == 3 for i in data["items"])
        assert data["items"][0]["images"][0].startswith("data:image/jpeg;base64,")
        orders.append([i["item_id"] for i in data["items"]])
    assert len({tuple(o) for o in orders}) > 1


def test_page_survives_a_closing_script_tag_in_a_story():
    item = {"item_id": "x", "story_a": "</script><b>", "story_b": "b", "images": []}
    page = human_check.render_page("1", [item])
    assert page.count("</script>") == 2
    data = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))
    assert data["items"][0]["story_a"] == "</script><b>"


def test_export_needs_the_reference_images(tmp_path):
    cfg = _cfg(tmp_path)
    ids = ["1", "2", "3", "4"]
    left = _write_stories(tmp_path / "zs.jsonl", ZS, ids)
    right = _write_stories(tmp_path / "ft.jsonl", FT, ids)
    with pytest.raises(FileNotFoundError):
        human_check.export_human_check(cfg, left, right)


def _write_sheet(path, rater, answers):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(human_check.SHEET_COLUMNS))
        writer.writeheader()
        for item, verdict, a_flag, tags in answers:
            writer.writerow(
                {
                    "item_id": item,
                    "rater": rater,
                    "verdict": verdict,
                    "a_unsupported": a_flag,
                    "a_words": "a cake" if a_flag else "",
                    "b_unsupported": 0,
                    "b_words": "",
                    "tags": ";".join(tags),
                    "notes": "",
                }
            )
    return path


def _rate(tmp_path, out, verdicts_by_rater, flags=(1, 1, 0)):
    items = sorted(read_key(out / "private" / "key.jsonl"))
    sheets = tmp_path / "sheets"
    sheets.mkdir(exist_ok=True)
    for (rater, verdicts), flag in zip(verdicts_by_rater.items(), flags, strict=True):
        answers = [(item, v, flag, ["repetition"]) for item, v in zip(items, verdicts, strict=True)]
        _write_sheet(sheets / f"rater_{rater}.csv", rater, answers)
    return items, sheets


def test_import_unblinds_majorities_and_summarises(tmp_path):
    cfg, out = _export(tmp_path)
    items, sheets = _rate(
        tmp_path,
        out,
        {
            "1": ["A", "A", "tie", "B"],
            "2": ["A", "B", "tie", "both_bad"],
            "3": ["A", "A", "both_bad", "tie"],
        },
    )
    summary_path = human_check.import_human_check(cfg, [sheets])
    assert summary_path == out / human_check.SUMMARY_FILE
    key = read_key(out / "private" / "key.jsonl")

    rows = list(csv.DictReader((out / human_check.ITEMS_FILE).open(encoding="utf-8")))
    assert [r["majority"] for r in rows] == ["A", "A", "tie", "no_majority"]
    first = rows[0]
    assert first["winner"] == key[items[0]]["A"]
    assert rows[1]["winner"] == key[items[1]]["A"]
    assert (first["verdict_1"], first["verdict_2"], first["verdict_3"]) == ("A", "A", "A")
    assert float(first["a_unsupported_share"]) == pytest.approx(2 / 3)
    assert first["a_words"] == "a cake | a cake"
    assert first["tag_repetition"] == "3"

    (summary,) = list(csv.DictReader(summary_path.open(encoding="utf-8")))
    labels = sorted({key[items[0]]["A"], key[items[0]]["B"]})
    assert (summary["system_1"], summary["system_2"]) == tuple(labels)
    winners = [key[items[0]]["A"], key[items[1]]["A"]]
    assert (int(summary["wins_1"]), int(summary["wins_2"])) == (
        winners.count(labels[0]),
        winners.count(labels[1]),
    )
    assert (summary["ties"], summary["no_majority"], summary["n_raters"], summary["n_items"]) == (
        "1",
        "1",
        "3",
        "4",
    )
    assert float(summary["win_rate_1"]) == pytest.approx(winners.count(labels[0]) / 4)
    counts = np.array([[3, 0, 0, 0], [2, 1, 0, 0], [0, 0, 2, 1], [0, 1, 1, 1]])
    assert float(summary["fleiss_kappa"]) == pytest.approx(human_check.fleiss_kappa(counts))


def test_import_checks_the_sheets(tmp_path):
    cfg, out = _export(tmp_path)
    items, sheets = _rate(tmp_path, out, {"1": ["A"] * 4, "2": ["B"] * 4, "3": ["tie"] * 4})
    (sheets / "rater_3.csv").unlink()
    _write_sheet(sheets / "rater_3.csv", "3", [(i, "A", 0, []) for i in items[:3]])
    with pytest.raises(ValueError, match="not rated by rater"):
        human_check.import_human_check(cfg, [sheets])
    _write_sheet(sheets / "rater_3.csv", "3", [(i, "A", 0, []) for i in [*items, items[0]]])
    with pytest.raises(ValueError, match="twice"):
        human_check.import_human_check(cfg, [sheets])
    _write_sheet(sheets / "rater_3.csv", "3", [(i, "A", 0, []) for i in [*items, "vist-val-99"]])
    with pytest.raises(ValueError, match="not in the key"):
        human_check.import_human_check(cfg, [sheets])
    _write_sheet(sheets / "rater_3.csv", "3", [(i, "C", 0, []) for i in items])
    with pytest.raises(ValueError, match="verdict 'C'"):
        human_check.import_human_check(cfg, [sheets])
    _write_sheet(sheets / "rater_3.csv", "3", [(i, "A", 0, ["boring"]) for i in items])
    with pytest.raises(ValueError, match="unknown tag"):
        human_check.import_human_check(cfg, [sheets])
    with pytest.raises(FileNotFoundError, match="not found"):
        human_check.import_human_check(cfg, [tmp_path / "missing"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no rater CSV"):
        human_check.import_human_check(cfg, [tmp_path / "empty"])


def test_fleiss_kappa_known_values():
    assert human_check.fleiss_kappa(np.array([[3, 0], [0, 3]])) == pytest.approx(1.0)
    assert human_check.fleiss_kappa(np.array([[2, 1], [1, 2]])) == pytest.approx(-1 / 3)
    assert np.isnan(human_check.fleiss_kappa(np.array([[3, 0], [3, 0]])))
    with pytest.raises(ValueError, match="same number of raters"):
        human_check.fleiss_kappa(np.array([[3, 0], [1, 0]]))


def test_majority_needs_more_than_half():
    assert human_check.majority(["A", "A", "B"]) == "A"
    assert human_check.majority(["A", "B", "tie"]) == human_check.NO_MAJORITY
    assert human_check.majority(["A", "B"]) == human_check.NO_MAJORITY


def test_cli_exports_and_imports(tmp_path):
    _write_data(tmp_path)
    ids = ["1", "2", "3", "4"]
    left = _write_stories(tmp_path / "zs.jsonl", ZS, ids)
    right = _write_stories(tmp_path / "ft.jsonl", FT, ids)
    args = [
        "--config",
        "configs/e0_zeroshot.yaml",
        "--set",
        f"data.jsonl_dir={tmp_path / 'processed'}",
        "--set",
        f"output.dir={tmp_path / 'outputs'}",
        "--set",
        "eval.human_check_n=4",
        "--set",
        "eval.human_check_raters=2",
    ]
    assert cli.eval_main([*args, "--human-check-export", str(left), str(right)]) == 0
    out = _cfg(tmp_path).run_dir / "human_check"
    assert sorted(p.name for p in (out / "raters").glob("*.html")) == [
        "rater_1.html",
        "rater_2.html",
    ]
    items = sorted(read_key(out / "private" / "key.jsonl"))
    for rater in ("1", "2"):
        _write_sheet(tmp_path / f"rater_{rater}.csv", rater, [(i, "tie", 0, []) for i in items])
    sheets = [str(tmp_path / "rater_1.csv"), str(tmp_path / "rater_2.csv")]
    assert cli.eval_main([*args, "--human-check-import", *sheets]) == 0
    (summary,) = list(csv.DictReader((out / human_check.SUMMARY_FILE).open(encoding="utf-8")))
    assert (summary["ties"], summary["n_raters"]) == ("4", "2")
