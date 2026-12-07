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
    join_panels,
    normalize_panel,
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


def _make_panel(
    directory: Path, name: str = "panel_0.jpg", size=(700, 400), color: str = "blue"
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(directory / name)


def _write_aesop(
    root: Path,
    split: str,
    stories: list[dict],
    *,
    with_images: bool = True,
    colors: dict[str, str] | None = None,
) -> None:
    aesop_dir = root / "raw" / "aesop"
    aesop_dir.mkdir(parents=True, exist_ok=True)
    (aesop_dir / f"{split}.json").write_text(json.dumps(stories), encoding="utf-8")
    if with_images:
        img_root = aesop_dir / "image_renderings"
        img_root.mkdir(parents=True, exist_ok=True)
        palette = colors or {}
        for item in stories:
            sid = str(item["storyid"])
            color = palette.get(sid, "blue")
            for idx in range(3):
                _make_panel(img_root / sid, f"panel_{idx}.jpg", color=color)


def _sample_stories(split: str | None = None) -> list[dict]:
    def _tag(item: dict) -> dict:
        return {**item, "split": split} if split is not None else item

    return [
        _tag(
            {
                "storyid": "0946",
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
            }
        ),
        _tag(
            {
                "storyid": "0725",
                "text": [
                    "Jenny walked to the park.\n",
                    "  She met Mike near the pond ",
                    "They played ball until sunset.",
                ],
                "image_path": [
                    "./data/image_renderings/0725/panel_0.png",
                    "./data/image_renderings/0725/panel_1.png",
                    "./data/image_renderings/0725/panel_2.png",
                ],
            }
        ),
        _tag(
            {
                "storyid": "1002",
                "text": ["Panel one.", "Panel two.", "Panel three."],
                "image_path": [
                    "./data/image_renderings/1002/panel_0.png",
                    "./data/image_renderings/1002/panel_1.png",
                    "./data/image_renderings/1002/panel_2.png",
                ],
            }
        ),
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Let´s go, I´m ready\u200b…", "Let's go, I'm ready..."),
        ("Let`s go, Don`t worry", "Let's go, Don't worry"),
        ("“Hello,” said ‘Mike’ .", "\"Hello,\" said 'Mike'."),
        ("inside his house.He met Mr.Jeff", "inside his house. He met Mr. Jeff"),
        ("grocery's.He saw Earth,but oh!you?How", "grocery's. He saw Earth, but oh! you? How"),
        ("dinner together . Mike , wait !", "dinner together. Mike, wait!"),
        ('9 a.m.!", Ph.D. and T.V. or t.v. o.k', '9 a.m.!", Ph.D. and T.V. or t.v. o.k'),
        (
            "COVID-19 cost 3.5 million, 1,000 becuase cour",
            "COVID-19 cost 3.5 million, 1,000 becuase cour",
        ),
    ],
)
def test_normalize_panel_fixes_typography_and_spacing_while_keeping_abbreviations_and_typos(
    raw, expected
):
    assert normalize_panel(raw) == expected


@pytest.mark.parametrize(
    ("panels", "expected"),
    [
        (
            ["This worried Jane a lot", "Jane worried much", "she tried again."],
            "This worried Jane a lot. Jane worried much she tried again.",
        ),
        (
            ["He paused and said,", "The boys laughed", '"Stop"'],
            'He paused and said, The boys laughed. "Stop"',
        ),
        (
            ['She shouted "Run!"', "Everyone ran", "- They hid."],
            'She shouted "Run!" Everyone ran. - They hid.',
        ),
        (
            ["He got out of bed", "- i need to think", "and left."],
            "He got out of bed. - i need to think and left.",
        ),
    ],
)
def test_join_panels_inserts_period_before_capital_or_dash_dialogue(panels, expected):
    assert join_panels(panels) == expected


def test_prepare_train_resolves_jpg_resizes_sets_empty_dis_and_groups_identical_panels(tmp_path):
    # 0946 and 0725 get identical blue panels; 1002 gets red panels -> 2 distinct group hashes.
    _write_aesop(
        tmp_path,
        "train",
        _sample_stories(),
        colors={"0946": "blue", "0725": "blue", "1002": "red"},
    )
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
    assert records[0].dis == []
    assert records[0].dii == []
    # Panel 2 of 0725 lacked a final period before uppercase "They".
    assert records[1].story == (
        "Jenny walked to the park. She met Mike near the pond. They played ball until sunset."
    )

    for img_path in records[0].images:
        with Image.open(img_path) as im:
            assert max(im.size) == 448

    groups = read_groups(tmp_path / "processed" / "aesop_train_groups.tsv")
    assert set(groups) == {"0946", "0725", "1002"}
    assert groups["0946"] == groups["0725"]
    assert groups["0946"] != groups["1002"]

    dev_path = tmp_path / "splits" / "aesop_train_dev2.txt"
    dev_ids = read_ids(dev_path)
    assert len(dev_ids) == 2
    assert set(dev_ids) <= {"0946", "0725", "1002"}

    first = dev_path.read_text(encoding="utf-8")
    prepare(cfg, "train")
    assert dev_path.read_text(encoding="utf-8") == first


def test_prepare_test_writes_count_list_and_checks_committed_ids(tmp_path):
    _write_aesop(tmp_path, "test", _sample_stories(split="test"))
    cfg = _cfg(tmp_path)

    prepare(cfg, "test")

    test_list = tmp_path / "splits" / "aesop_test_3.txt"
    assert read_ids(test_list) == ["0725", "0946", "1002"]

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


def test_prepare_rejects_train_test_storyid_overlap_and_wrong_split_field(tmp_path):
    _write_aesop(tmp_path, "train", _sample_stories())
    _write_aesop(tmp_path, "test", [_sample_stories(split="test")[0]])  # shares storyid 0946
    cfg = _cfg(tmp_path)

    with pytest.raises(ValueError, match=r"share 1 storyid"):
        prepare(cfg, "test")

    bad_split = tmp_path / "bad_split.json"
    bad_split.write_text(
        json.dumps(
            [
                {
                    "storyid": "9999",
                    "split": "train",
                    "text": ["a.", "b.", "c."],
                    "image_path": ["0.png", "1.png", "2.png"],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected 'test'"):
        read_json(bad_split, expected_split="test")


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

    _write_aesop(tmp_path, "test", _sample_stories(split="test"), with_images=False)
    with pytest.raises(FileNotFoundError, match="image_renderings"):
        prepare(cfg, "test")


def test_prepare_keeps_old_jsonl_when_nothing_is_built(tmp_path):
    _write_aesop(tmp_path, "test", _sample_stories(split="test"))
    cfg = _cfg(tmp_path)
    out = prepare(cfg, "test")
    before = out.read_text(encoding="utf-8")

    shutil.rmtree(tmp_path / "raw" / "aesop" / "image_renderings")
    (tmp_path / "raw" / "aesop" / "image_renderings").mkdir()

    with pytest.raises(RuntimeError, match="no stories were built"):
        prepare(cfg, "test")
    assert out.read_text(encoding="utf-8") == before
