"""Offline tests for the AESOP dataset loader (src/p13/data/aesop.py)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from p13.common.config import parse_config_dict
from p13.common.jsonl import read_jsonl
from p13.common.schema import StoryRecord
from p13.common.subset import read_groups, read_ids
from p13.data.aesop import (
    DROP_REASONS,
    RawStory,
    build_records,
    prepare,
    read_json,
)

_NO_DROPS = dict.fromkeys(DROP_REASONS, 0)


def _cfg(root: Path):
    return parse_config_dict(
        {
            "data": {
                "datasets": ["aesop"],
                "raw_dir": str(root / "raw"),
                "image_dir": str(root / "images"),
                "jsonl_dir": str(root / "processed"),
                "splits_dir": str(root / "splits"),
                "max_image_side": 448,
                "subset": "dev2",
                "dev_subset_size": 2,
            }
        }
    )


def _make_panel(directory: Path, name: str = "panel_0.jpg", size=(700, 400)) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "blue").save(directory / name)


def _write_aesop(root: Path, split: str, stories: list[dict], *, with_images: bool = True) -> None:
    aesop_dir = root / "raw" / "aesop"
    aesop_dir.mkdir(parents=True, exist_ok=True)
    (aesop_dir / f"{split}.json").write_text(json.dumps(stories), encoding="utf-8")
    if with_images:
        img_root = aesop_dir / "image_renderings"
        img_root.mkdir(parents=True, exist_ok=True)
        for item in stories:
            sid = str(item["storyid"])
            for idx in range(3):
                _make_panel(img_root / sid, f"panel_{idx}.jpg")


def _sample_stories() -> list[dict]:
    return [
        {
            "storyid": "0946",
            "split": "test",
            "text": [
                "Colin watched soccer on TV.",
                "One day Jared brought a ball.",
                "Colin played with Bobby and Lizzy.",
            ],
            "image_path": [
                "./data/image_renderings/0946/panel_0.png",
                "./data/image_renderings/0946/panel_1.png",
                "./data/image_renderings/0946/panel_2.png",
            ],
        },
        {
            "storyid": "0725",
            "text": [
                "Jenny walked to the park.\n",
                "  She met Mike near the pond. ",
                "They played ball until sunset.",
            ],
            "image_path": [
                "./data/image_renderings/0725/panel_0.png",
                "./data/image_renderings/0725/panel_1.png",
                "./data/image_renderings/0725/panel_2.png",
            ],
        },
        {
            "storyid": "1002",
            "text": ["Panel one.", "Panel two.", "Panel three."],
            "image_path": [
                "./data/image_renderings/1002/panel_0.png",
                "./data/image_renderings/1002/panel_1.png",
                "./data/image_renderings/1002/panel_2.png",
            ],
        },
    ]


def test_prepare_train_resolves_jpg_resizes_and_writes_dev_list(tmp_path):
    _write_aesop(tmp_path, "train", _sample_stories())
    cfg = _cfg(tmp_path)

    out = prepare(cfg, "train")

    assert out == tmp_path / "processed" / "aesop_train.jsonl"
    records = read_jsonl(out, StoryRecord)
    assert [r.id for r in records] == ["0946", "0725", "1002"]
    assert records[0].dataset == "aesop"
    assert records[0].split == "train"
    assert records[0].story == (
        "Colin watched soccer on TV. One day Jared brought a ball. "
        "Colin played with Bobby and Lizzy."
    )
    assert records[0].dis == [
        "Colin watched soccer on TV.",
        "One day Jared brought a ball.",
        "Colin played with Bobby and Lizzy.",
    ]
    assert records[0].dii == []
    assert records[1].dis == [
        "Jenny walked to the park.",
        "She met Mike near the pond.",
        "They played ball until sunset.",
    ]

    for img_path in records[0].images:
        with Image.open(img_path) as im:
            assert max(im.size) == 448

    dev_path = tmp_path / "splits" / "aesop_train_dev2.txt"
    dev_ids = read_ids(dev_path)
    assert len(dev_ids) == 2
    assert set(dev_ids) <= {"0946", "0725", "1002"}
    assert read_groups(tmp_path / "processed" / "aesop_train_groups.tsv") == {
        "0946": "0946",
        "0725": "0725",
        "1002": "1002",
    }

    first = dev_path.read_text(encoding="utf-8")
    prepare(cfg, "train")
    assert dev_path.read_text(encoding="utf-8") == first


def test_prepare_test_writes_count_list_and_checks_committed_ids(tmp_path):
    _write_aesop(tmp_path, "test", _sample_stories())
    cfg = _cfg(tmp_path)

    prepare(cfg, "test")

    test_list = tmp_path / "splits" / "aesop_test_3.txt"
    assert read_ids(test_list) == ["0725", "0946", "1002"]
    assert read_groups(tmp_path / "processed" / "aesop_test_groups.tsv") == {
        "0946": "0946",
        "0725": "0725",
        "1002": "1002",
    }

    first = test_list.read_text(encoding="utf-8")
    prepare(cfg, "test")
    assert test_list.read_text(encoding="utf-8") == first

    # Break one panel of a listed story -> fails loudly instead of writing a smaller list.
    (tmp_path / "raw" / "aesop" / "image_renderings" / "0946" / "panel_1.jpg").write_bytes(
        b"corrupt"
    )
    with pytest.raises(RuntimeError, match="not built here"):
        prepare(cfg, "test")
    assert [p.name for p in (tmp_path / "splits").iterdir()] == ["aesop_test_3.txt"]


def test_build_records_counts_every_drop_reason(tmp_path):
    raw_imgs = tmp_path / "raw_imgs"
    out_imgs = tmp_path / "out_imgs"

    for i in range(3):
        _make_panel(raw_imgs / "good", f"panel_{i}.jpg")
        _make_panel(raw_imgs / "broken", f"panel_{i}.jpg")
        _make_panel(raw_imgs / "both", f"panel_{i}.jpg")
    (raw_imgs / "broken" / "panel_2.jpg").write_bytes(b"not-an-image")
    (raw_imgs / "both" / "panel_0.jpg").unlink()
    (raw_imgs / "both" / "panel_1.jpg").write_bytes(b"not-an-image")

    stems = ["panel_0", "panel_1", "panel_2"]
    stories = [
        RawStory("good", stems, ["One.", "Two.", "Three."]),
        RawStory("bad_len", ["panel_0", "panel_1"], ["One.", "Two."]),
        RawStory("empty_story", stems, ["", "  ", ""]),
        RawStory("empty_panel", stems, ["One.", "", "Three."]),
        RawStory("missing", stems, ["One.", "Two.", "Three."]),
        RawStory("broken", stems, ["One.", "Two.", "Three."]),
        RawStory("both", stems, ["One.", "Two.", "Three."]),
    ]

    records, drops = build_records(
        stories,
        split="test",
        raw_image_dir=raw_imgs,
        out_image_dir=out_imgs,
        max_image_side=448,
    )

    assert [r.id for r in records] == ["good"]
    assert drops == {
        **_NO_DROPS,
        "bad_length": 1,
        "empty_story": 1,
        "empty_panel": 1,
        "missing_image": 2,  # missing + both (missing_image wins over broken_image)
        "broken_image": 1,
    }


def test_read_json_rejects_non_list_and_duplicate_ids(tmp_path):
    bad_type = tmp_path / "dict.json"
    bad_type.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON list"):
        read_json(bad_type)

    dup = tmp_path / "dup.json"
    imgs = ["0.png", "1.png", "2.png"]
    dup.write_text(
        json.dumps(
            [
                {"storyid": "1", "text": ["a", "b", "c"], "image_path": imgs},
                {"storyid": "1", "text": ["d", "e", "f"], "image_path": imgs},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate storyid"):
        read_json(dup)


def test_prepare_rejects_val_split(tmp_path):
    with pytest.raises(ValueError, match="no val"):
        prepare(_cfg(tmp_path), "val")


def test_prepare_fails_when_raw_files_or_images_are_missing(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"download_aesop\.py"):
        prepare(cfg, "test")

    _write_aesop(tmp_path, "test", _sample_stories(), with_images=False)
    with pytest.raises(FileNotFoundError, match="image_renderings"):
        prepare(cfg, "test")


def test_prepare_keeps_old_jsonl_when_nothing_is_built(tmp_path):
    _write_aesop(tmp_path, "test", _sample_stories())
    cfg = _cfg(tmp_path)
    out = prepare(cfg, "test")
    before = out.read_text(encoding="utf-8")

    shutil.rmtree(tmp_path / "raw" / "aesop" / "image_renderings")
    (tmp_path / "raw" / "aesop" / "image_renderings").mkdir()

    with pytest.raises(RuntimeError, match="no stories were built"):
        prepare(cfg, "test")
    assert out.read_text(encoding="utf-8") == before
