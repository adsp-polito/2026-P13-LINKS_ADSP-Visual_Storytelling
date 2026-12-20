"""error_analysis.py: worst stories per category, evidence from the per-item files."""

from __future__ import annotations

import csv
import json

import pytest

from p13 import cli
from p13.common.config import load_config
from p13.common.jsonl import write_jsonl
from p13.common.schema import GeneratedStory
from p13.eval import error_analysis
from p13.eval.metrics import ID_COLUMNS

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
METRICS = ["halluc_ner", "halluc_obj_share", "groovist_raw", "rovist_c", "rovist_nr"]


def _cfg(tmp_path):
    return load_config(
        "configs/e0_zeroshot.yaml",
        [f"data.jsonl_dir={tmp_path / 'processed'}", f"output.dir={tmp_path / 'outputs'}"],
    )


def _row(story_id, model=MODEL, prompt_id="P2", **scores):
    return {
        "dataset": "vist",
        "split": "val",
        "id": story_id,
        "model": model,
        "adapter": "",
        "prompt_id": prompt_id,
        **scores,
    }


def _run(tmp_path):
    run = _cfg(tmp_path).run_dir
    run.mkdir(parents=True)
    rows = [
        _row(
            "1", halluc_ner=2, halluc_obj_share=0.5, groovist_raw=0.2, rovist_c=0.9, rovist_nr=0.9
        ),
        _row(
            "2", halluc_ner=0, halluc_obj_share=0.0, groovist_raw=1.5, rovist_c=0.1, rovist_nr=0.95
        ),
        _row(
            "3", halluc_ner=1, halluc_obj_share=0.25, groovist_raw=0.2, rovist_c="", rovist_nr=0.5
        ),
        _row("1", model="human", prompt_id="reference", halluc_ner=5, groovist_raw=0.0),
    ]
    with (run / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*ID_COLUMNS, *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    base = {"dataset": "vist", "split": "val", "model": MODEL, "adapter": None, "prompt_id": "P2"}
    spans = [
        {**base, "id": "1", "text": "john", "source": "first_names"},
        {**base, "id": "1", "text": "paris", "source": "spacy"},
    ]
    objects = [
        {**base, "id": "1", "noun": "cake", "concreteness": 5.0, "score": 0.01, "found": False},
        {**base, "id": "1", "noun": "dog", "concreteness": 5.0, "score": 0.6, "found": True},
    ]
    phrases = [
        {**base, "id": "3", "phrase": "a red car", "rated": True, "grounded": False},
        {**base, "id": "3", "phrase": "john", "rated": False, "grounded": False},
        {**base, "id": "3", "phrase": "a tree", "rated": True, "grounded": True},
    ]
    for name, items in (
        ("halluc_ner_spans.jsonl", spans),
        ("halluc_objects.jsonl", objects),
        ("groovist_phrases.jsonl", phrases),
    ):
        (run / name).write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    stories = [
        GeneratedStory(
            id=i, dataset="vist", split="val", model=MODEL, prompt_id="P2", story=f"story {i}."
        )
        for i in ("1", "2", "3")
    ]
    write_jsonl(tmp_path / "stories.jsonl", stories)
    return run, tmp_path / "stories.jsonl"


def _read(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def test_worst_stories_per_category_with_evidence(tmp_path):
    run, stories = _run(tmp_path)
    path = error_analysis.build_error_sheet(_cfg(tmp_path), [stories], per_category=2)
    assert path == run / error_analysis.ERRORS_FILE
    rows = _read(path)
    assert list(rows[0]) == list(error_analysis.COLUMNS)
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    assert [r["id"] for r in by["invented_specific"]] == ["1", "3"]
    assert by["invented_specific"][0]["evidence"] == "john (first_names); paris (spacy)"
    assert [r["id"] for r in by["object_not_found"]] == ["1", "3"]
    assert by["object_not_found"][0]["evidence"] == "cake (0.01)"
    assert [r["id"] for r in by["ungrounded"]] == ["1", "3"]
    assert by["ungrounded"][1]["evidence"] == "a red car"
    assert [r["id"] for r in by["low_coherence"]] == ["2", "1"]
    assert [r["id"] for r in by["repetition"]] == ["3", "1"]
    assert by["repetition"][0]["story"] == "story 3."
    assert {r["system"] for r in rows} == {f"{MODEL} + no adapter + P2"}
    assert {r["tag"] for r in rows} == {""}


def test_works_without_story_files_or_item_files(tmp_path):
    run, _ = _run(tmp_path)
    for name in ("halluc_ner_spans.jsonl", "halluc_objects.jsonl", "groovist_phrases.jsonl"):
        (run / name).unlink()
    rows = _read(error_analysis.build_error_sheet(_cfg(tmp_path)))
    assert {r["evidence"] for r in rows} == {""}
    assert {r["story"] for r in rows} == {""}
    assert len([r for r in rows if r["category"] == "invented_specific"]) == 2
    with pytest.raises(ValueError, match="at least 1"):
        error_analysis.build_error_sheet(_cfg(tmp_path), per_category=0)


def test_cli_writes_the_sheet(tmp_path):
    run, stories = _run(tmp_path)
    args = [
        "--config",
        "configs/e0_zeroshot.yaml",
        "--set",
        f"data.jsonl_dir={tmp_path / 'processed'}",
        "--set",
        f"output.dir={tmp_path / 'outputs'}",
        "--error-analysis",
        str(stories),
    ]
    assert cli.eval_main(args) == 0
    assert (run / error_analysis.ERRORS_FILE).is_file()
