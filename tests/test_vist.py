"""VIST tests: placeholder helper (Nioosha) and loader functions (Parsa)."""

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from p13.common.config import parse_config_dict
from p13.common.jsonl import read_jsonl
from p13.common.schema import StoryRecord
from p13.common.subset import read_groups, read_ids
from p13.data import vist
from p13.data.vist import (
    DROP_REASONS,
    RawStory,
    build_records,
    group_sis,
    mark_bare_placeholders,
    per_photo_text,
    prepare,
    repair_mojibake,
    rewrite_placeholders,
    rewrite_story_placeholders,
)


def test_placeholders_rewritten():
    out = rewrite_placeholders("[male] and [female] went to [location] .")
    assert out == "a man and a woman went to a place ."
    assert "[" not in out


def test_repeated_placeholder_uses_definite_article():
    out = rewrite_placeholders("[male] arrived . [male] smiled at [organization] .")
    assert out == "a man arrived . the man smiled at an organization ."


def test_case_insensitive():
    assert rewrite_placeholders("[MALE] ran") == "a man ran"


# ------------------------------------------- bare placeholders and story rewrite (real-like)


def test_mark_bare_placeholders_without_the_word_in_original():
    # test story 45534: each word of a name became one bare placeholder word
    out, ok = mark_bare_placeholders(
        "hosted at the parish church of location location and organization organization .",
        "Hosted at The Parish Church of St. Andrew and St George.",
    )
    assert ok
    assert out == (
        "hosted at the parish church of [location] [location] and [organization] [organization] ."
    )


def test_mark_bare_placeholders_keeps_real_word():
    # val 43701: "China is a unique location" -> only the first word hides a name
    out, ok = mark_bare_placeholders(
        "location is a unique location to visit .", "China is a unique location to visit."
    )
    assert (out, ok) == ("[location] is a unique location to visit .", True)
    # test 47121: the second one hides "Salem"
    out, ok = mark_bare_placeholders(
        "this famous location in location .", "This famous location in Salem."
    )
    assert (out, ok) == ("this famous location in [location] .", True)


def test_mark_bare_placeholders_leaves_text_alone_when_nothing_hidden():
    text = "what a nice location ."
    assert mark_bare_placeholders(text, "What a nice location.") == (text, True)
    assert mark_bare_placeholders("no names here .", "No names here.") == (
        "no names here .",
        True,
    )


def test_mark_bare_placeholders_reports_disagreeing_line_up():
    # more real words in original than in text: nothing is hidden
    text = "location ."
    assert mark_bare_placeholders(text, "Location, location!") == (text, True)
    # word order swapped: the line-up keeps "a", so the real "location" looks hidden while
    # the counts say 0 hidden words -> left unchanged and reported
    assert mark_bare_placeholders("a location", "Location a") == ("a location", False)


def _broken(text: str, times: int) -> str:
    for _ in range(times):
        text = text.encode("utf-8").decode("cp1252")
    return text


@pytest.mark.parametrize("times", [1, 2, 3])
@pytest.mark.parametrize(
    ("good", "expected"),
    [
        ("the deer head d\u00e9cor was fitting .", "the deer head d\u00e9cor was fitting ."),
        ("the bees don\u2019t pay us any mind .", "the bees don't pay us any mind ."),
        ("he thought\u2026 as they drove away .", "he thought... as they drove away ."),
    ],
)
def test_repair_mojibake(good, expected, times):
    broken = _broken(good, times)
    assert broken != good
    assert repair_mojibake(broken) == expected


def test_repair_mojibake_keeps_good_text():
    for text in ("plain text , does n't change .", "a caf\u00e9 in the ch\u00e2teau ."):
        assert repair_mojibake(text) == text


def test_group_sis_repairs_text_and_warns_about_lost_characters(caplog):
    good = _sis("1", "p1", 0, _broken("the caf\u00e9 .", 3))
    lost = _sis("2", "p2", 0, _broken("pie \u00e0 la mode .", 3).replace("\u00a0", ""))
    stories = group_sis({"annotations": [good, lost]})
    assert stories[0].sentences == ["the caf\u00e9 ."]
    assert "still broken in stories ['2']" in caplog.text


def test_group_sis_marks_bare_words_and_never_keeps_original_text():
    ann = _sis("1", "p1", 0, "we went to location location .")
    ann[0]["original_text"] = "We went to Washington DC."
    (story,) = group_sis({"annotations": [ann]})
    assert story.sentences == ["we went to [location] [location] ."]
    assert "Washington" not in repr(story)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        # runs are one name; mixed genders = one person with the first word's gender
        ("[male] [male] looks on .", "a man looks on ."),
        ("[female] [male] is a choice .", "a woman is a choice ."),
        ("from [male] [female] .", "from a man ."),
        # place / organization runs merge only with their own type
        (
            "of [location] [location] and [organization] [organization] again .",
            "of a place and an organization again .",
        ),
        ("for [organization] [location] [location] .", "for an organization a place ."),
        # article fix after a determiner
        ("a [organization] [organization] game .", "an organization game ."),
        ("visit the [location] [location] .", "visit the place ."),
        ("in the [male] potter section .", "in the man potter section ."),
        ("we visited this [organization] temple .", "we visited this organization temple ."),
        # "that" joins two clauses, so the noun keeps its article
        ("i heard that [male] was loved .", "i heard that a man was loved ."),
        ("[male] ran . after that [male] slept .", "a man ran . after that the man slept ."),
        # titles: the title's gender wins
        ("even mr [male] came .", "even the man came ."),
        ("teacher mrs. [male] .", "teacher the woman ."),
        ("mrs. [male] [female] arrived .", "the woman arrived ."),
        ("then dr. [male] spoke .", "then a doctor spoke ."),
        # "miss" is a title, or a verb
        ("sadly , miss [female] had trouble .", "sadly , the woman had trouble ."),
        ("going to miss [female] 's for preschool .", "going to the woman 's for preschool ."),
        ("i 'll miss [female] !", "i 'll miss a woman !"),
        ("you could n't miss [female] .", "you could n't miss a woman ."),
        # saints
        ("it is st. [male] 's day .", "it is a saint 's day ."),
        ("at the st. [male] 's day parade .", "at the saint 's day parade ."),
        ("his st. [female] attire .", "his saint attire ."),
        # relation and pet words keep the word, drop the placeholder
        ("my friend [female] and i went .", "my friend and i went ."),
        ("my friends [female] and [male] came .", "my friends a woman and a man came ."),
        ("uncle [male] and aunt [female] came .", "uncle and aunt came ."),
        ("our dog [male] was eager .", "our dog was eager ."),
        # "named"
        ("a dog named [male] ran .", "a dog ran ."),
        ("i have a sister named [female] .", "i have a sister ."),
        ("she was named [female] .", "she was named a woman ."),
        ("the baby got named [male] .", "the baby got named a man ."),
        # "little", also after a possessive or "the"
        ("and little [female] was excited .", "and a little girl was excited ."),
        ("my little [female] was excited .", "my little girl was excited ."),
        ("the little [male] 's bicycle .", "the little boy 's bicycle ."),
        # "baby" works like "little"
        ("even baby [female] was excited .", "even a baby was excited ."),
        ("my baby [male] slept .", "my baby slept ."),
    ],
)
def test_rewrite_story_placeholders_rules(tokens, expected):
    assert rewrite_story_placeholders(tokens) == expected


def test_dropped_placeholder_is_not_a_first_mention():
    out = rewrite_story_placeholders("my friend [male] came . later [male] left .")
    assert out == "my friend came . later a man left ."
    out = rewrite_story_placeholders("[male] came . later [male] left .")
    assert out == "a man came . later the man left ."


def _sis(story_id, photo_id, order, text, album_id="a1"):
    """One SIS annotation, wrapped in a one-element list like the real VIST files."""
    return [
        {
            "album_id": album_id,
            "story_id": story_id,
            "photo_flickr_id": photo_id,
            "worker_arranged_photo_order": order,
            "text": text,
        }
    ]


def _dii(photo_id, text):
    return [{"photo_flickr_id": photo_id, "photo_order_in_story": 0, "text": text}]


def test_group_sis_orders_photos_and_groups_stories():
    sis = {
        "annotations": [
            _sis("2", "b2", 1, "second .", "album2"),
            _sis("1", "a1", 0, "first .", "album1"),
            _sis("2", "b1", 0, "start .", "album2"),
            _sis("1", "a2", 1, "then .", "album1"),
        ]
    }
    assert group_sis(sis) == [
        RawStory("2", ["b1", "b2"], ["start .", "second ."], "album2"),
        RawStory("1", ["a1", "a2"], ["first .", "then ."], "album1"),
    ]


def test_group_sis_accepts_flat_annotations():
    flat = [_sis("1", "p2", 1, "bye .")[0], _sis("1", "p1", 0, "hi .")[0]]
    assert group_sis({"annotations": flat}) == [
        RawStory("1", ["p1", "p2"], ["hi .", "bye ."], "a1")
    ]


def test_group_sis_rejects_story_with_two_albums():
    sis = {"annotations": [_sis("1", "p1", 0, "hi .", "a1"), _sis("1", "p2", 1, "bye .", "a2")]}
    with pytest.raises(ValueError, match="spans 2 albums"):
        group_sis(sis)


def test_group_sis_rejects_annotation_without_album():
    sis = {"annotations": [_sis("1", "p1", 0, "hi .", None)]}
    with pytest.raises(ValueError, match="without album_id"):
        group_sis(sis)


def test_per_photo_text_missing_file_returns_empty(tmp_path):
    assert per_photo_text(tmp_path / "missing.json") == {}


def test_per_photo_text_keeps_first_description_per_photo(tmp_path):
    path = tmp_path / "val.description-in-isolation.json"
    anns = [_dii("p1", "a red car ."), _dii("p1", "another car ."), _dii("p2", "a dog .")]
    path.write_text(json.dumps({"annotations": anns}), encoding="utf-8")
    assert per_photo_text(path) == {"p1": "a red car .", "p2": "a dog ."}


# ---------------------------------------------------------------- build_records / prepare

_NO_DROPS = dict.fromkeys(DROP_REASONS, 0)
_STORIES = {
    "s1": ["s1_1", "s1_2", "s1_3"],
    "s2": ["s2_1", "s2_2", "s2_3"],
    "s3": ["s3_1", "s3_2", "s3_3"],
}
_ALBUMS = {"s1": "a1", "s2": "a1", "s3": "a2"}  # two albums: s1 + s2 share one


def _make_image(directory: Path, photo_id: str, size=(800, 400)) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "red").save(directory / f"{photo_id}.jpg")


def _story(story_id: str, photo_ids: list[str]) -> RawStory:
    return RawStory(story_id, photo_ids, ["[male] smiled ."] * len(photo_ids), "a1")


def test_build_records_resizes_and_rewrites(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    ids = ["p1", "p2", "p3"]
    for pid in ids:
        _make_image(raw, pid)
    dii = {pid: "[female] holds a cup ." for pid in ids}

    records, drops = build_records(
        [_story("s1", ids)],
        split="val",
        raw_image_dir=raw,
        out_image_dir=out,
        max_image_side=448,
        dii=dii,
    )

    assert drops == _NO_DROPS
    (rec,) = records
    assert (rec.id, rec.dataset, rec.split) == ("s1", "vist", "val")
    assert rec.story == "a man smiled. the man smiled. the man smiled."
    assert rec.dii == ["a woman holds a cup ."] * 3
    assert rec.dis == []
    assert [Path(p).name for p in rec.images] == ["p1.jpg", "p2.jpg", "p3.jpg"]
    with Image.open(rec.images[0]) as im:
        assert im.size == (448, 224)


def test_build_records_drops_whole_sequence(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    for pid in ["a1", "a2", "a3", "b1", "b3", "c1", "c2", "c3"]:
        _make_image(raw, pid)
    (raw / "c2.jpg").write_bytes(b"not an image")  # broken file
    stories = [
        _story("A", ["a1", "a2", "a3"]),
        _story("B", ["b1", "b2", "b3"]),  # b2 is missing
        _story("C", ["c1", "c2", "c3"]),  # c2 cannot be decoded
        _story("D", ["d1", "d2"]),  # too short
    ]

    records, drops = build_records(
        stories, split="val", raw_image_dir=raw, out_image_dir=out, max_image_side=448
    )

    assert [r.id for r in records] == ["A"]
    assert drops == {**_NO_DROPS, "bad_length": 1, "missing_image": 1, "broken_image": 1}
    assert (out / "a1.jpg").exists()
    assert not (out / "b1.jpg").exists()  # nothing is resized for dropped stories
    assert not (out / "c1.jpg").exists()


def test_build_records_descriptions_are_all_or_nothing(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    ids = ["p1", "p2", "p3"]
    for pid in ids:
        _make_image(raw, pid)

    records, _ = build_records(
        [_story("s1", ids)],
        split="val",
        raw_image_dir=raw,
        out_image_dir=out,
        max_image_side=448,
        dii={"p1": "a cup .", "p2": "a dog ."},  # p3 has no description
    )

    assert records[0].dii == []


def test_build_records_drops_stories_with_empty_sentences(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    for pid in ["e1", "e2", "e3", "f1", "f2", "f3"]:
        _make_image(raw, pid)
    stories = [
        RawStory("E", ["e1", "e2", "e3"], ["hi .", "", "bye ."], "a1"),  # one empty sentence
        RawStory("F", ["f1", "f2", "f3"], ["", "", ""], "a1"),  # no text at all
    ]

    records, drops = build_records(
        stories, split="val", raw_image_dir=raw, out_image_dir=out, max_image_side=448
    )

    assert records == []
    assert drops == {**_NO_DROPS, "empty_story": 1, "empty_sentence": 1}
    assert not out.exists()  # nothing is resized for dropped stories


def test_build_records_counts_missing_before_broken(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_image(raw, "m1")
    _make_image(raw, "m3")
    (raw / "m1.jpg").write_bytes(b"not an image")  # broken, and it comes first
    stories = [_story("M", ["m1", "m2", "m3"])]  # m2 is missing

    records, drops = build_records(
        stories, split="val", raw_image_dir=raw, out_image_dir=out, max_image_side=448
    )

    assert records == []
    assert drops == {**_NO_DROPS, "missing_image": 1}


def _write_split(root: Path, split: str) -> None:
    """Tiny SIS + DII files and one image per photo under ``root/raw/vist``."""
    vist = root / "raw" / "vist"
    (vist / "sis").mkdir(parents=True)
    (vist / "dii").mkdir(parents=True)
    sis, dii = [], []
    for story_id, photo_ids in _STORIES.items():
        for order, pid in enumerate(photo_ids):
            sis.append(_sis(story_id, pid, order, "[male] smiled .", _ALBUMS[story_id]))
            dii.append(_dii(pid, "a photo ."))
            _make_image(vist / "images" / split, pid)
    sis_file = vist / "sis" / f"{split}.story-in-sequence.json"
    dii_file = vist / "dii" / f"{split}.description-in-isolation.json"
    sis_file.write_text(json.dumps({"annotations": sis}), encoding="utf-8")
    dii_file.write_text(json.dumps({"annotations": dii}), encoding="utf-8")


def _cfg(root: Path):
    return parse_config_dict(
        {
            "data": {
                "datasets": ["vist"],
                "raw_dir": str(root / "raw"),
                "image_dir": str(root / "images"),
                "jsonl_dir": str(root / "processed"),
                "splits_dir": str(root / "splits"),
                "subset": "dev2",
                "dev_subset_size": 2,
            }
        }
    )


def test_prepare_writes_full_jsonl_and_dev_ids(tmp_path):
    _write_split(tmp_path, "val")
    cfg = _cfg(tmp_path)

    out = prepare(cfg, "val")

    assert out == tmp_path / "processed" / "vist_val.jsonl"
    records = read_jsonl(out, StoryRecord)
    assert [r.id for r in records] == ["s1", "s2", "s3"]  # the full split, not only dev ids
    assert records[0].story == "a man smiled. the man smiled. the man smiled."
    assert records[0].dii == ["a photo ."] * 3

    dev = tmp_path / "splits" / "vist_val_dev2.txt"
    assert len(read_ids(dev)) == 2
    assert set(read_ids(dev)) <= {"s1", "s2", "s3"}
    assert sorted(_ALBUMS[i] for i in read_ids(dev)) == ["a1", "a2"]  # 2 different albums
    assert read_groups(tmp_path / "processed" / "vist_val_groups.tsv") == _ALBUMS

    first = dev.read_text(encoding="utf-8")
    prepare(cfg, "val")  # a second run must not change the committed id list
    assert dev.read_text(encoding="utf-8") == first


def test_prepare_skips_dev_ids_when_images_are_missing(tmp_path):
    _write_split(tmp_path, "val")
    (tmp_path / "raw" / "vist" / "images" / "val" / "s3_2.jpg").unlink()

    out = prepare(_cfg(tmp_path), "val")

    assert [r.id for r in read_jsonl(out, StoryRecord)] == ["s1", "s2"]
    assert not (tmp_path / "splits").exists()


def test_prepare_test_writes_one_story_per_album(tmp_path):
    _write_split(tmp_path, "test")
    cfg = _cfg(tmp_path)

    prepare(cfg, "test")

    test_list = tmp_path / "splits" / "vist_test_2.txt"  # 2 albums -> 2 stories
    ids = read_ids(test_list)
    assert sorted(_ALBUMS[i] for i in ids) == ["a1", "a2"]
    assert ids == sorted(ids, key=lambda i: (len(i), i))
    assert not (tmp_path / "splits" / "vist_test_dev2.txt").exists()

    first = test_list.read_text(encoding="utf-8")
    prepare(cfg, "test")  # a second run must not change the committed id list
    assert test_list.read_text(encoding="utf-8") == first


def test_prepare_checks_the_committed_test_list_when_an_album_is_lost(tmp_path):
    # A broken image removes album a2's only story, so this run would name the list
    # vist_test_1. The committed vist_test_2 must still be checked, and no new list written.
    _write_split(tmp_path, "test")
    cfg = _cfg(tmp_path)
    prepare(cfg, "test")  # writes vist_test_2.txt
    raw_images = tmp_path / "raw" / "vist" / "images" / "test"
    (raw_images / f"{_STORIES['s3'][0]}.jpg").write_bytes(b"not an image")

    with pytest.raises(RuntimeError, match="not built here"):
        prepare(cfg, "test")
    assert [p.name for p in (tmp_path / "splits").iterdir()] == ["vist_test_2.txt"]


def test_prepare_train_writes_no_dev_ids(tmp_path):
    _write_split(tmp_path, "train")

    prepare(_cfg(tmp_path), "train")

    assert not (tmp_path / "splits").exists()
    assert read_groups(tmp_path / "processed" / "vist_train_groups.tsv") == _ALBUMS


def test_prepare_fails_if_committed_dev_ids_are_not_built(tmp_path):
    _write_split(tmp_path, "val")
    cfg = _cfg(tmp_path)
    prepare(cfg, "val")  # writes the dev-2 id list
    dev_id = sorted(read_ids(tmp_path / "splits" / "vist_val_dev2.txt"))[0]
    raw_images = tmp_path / "raw" / "vist" / "images" / "val"
    (raw_images / f"{_STORIES[dev_id][0]}.jpg").write_bytes(b"not an image")

    with pytest.raises(RuntimeError, match="not built here"):
        prepare(cfg, "val")


def test_prepare_keeps_old_jsonl_when_nothing_is_built(tmp_path):
    _write_split(tmp_path, "val")
    cfg = _cfg(tmp_path)
    out = prepare(cfg, "val")
    before = out.read_text(encoding="utf-8")
    for img in (tmp_path / "raw" / "vist" / "images" / "val").glob("*.jpg"):
        img.unlink()

    with pytest.raises(RuntimeError, match="no stories were built"):
        prepare(cfg, "val")
    assert out.read_text(encoding="utf-8") == before


def test_prepare_fails_without_image_folder(tmp_path):
    _write_split(tmp_path, "train")
    shutil.rmtree(tmp_path / "raw" / "vist" / "images" / "train")

    with pytest.raises(FileNotFoundError, match="images first"):
        prepare(_cfg(tmp_path), "train")
    assert not (tmp_path / "processed").exists()


def test_build_records_keeps_photos_with_a_known_wrong_tag(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for pid in ("p1", "p2", "p3"):
        exif = Image.Exif()
        exif[0x0112] = 6  # quarter turn, on a landscape photo: normally turned upright
        Image.new("RGB", (800, 400), "red").save(raw / f"{pid}.jpg", exif=exif)
    monkeypatch.setattr(vist, "KEEP_ORIENTATION", frozenset({"p2"}))

    (rec,), _ = build_records(
        [_story("s1", ["p1", "p2", "p3"])],
        split="val",
        raw_image_dir=raw,
        out_image_dir=out,
        max_image_side=448,
    )

    sizes = []
    for path in rec.images:
        with Image.open(path) as im:
            sizes.append(im.size)
    assert sizes == [(224, 448), (448, 224), (224, 448)]


def test_known_wrong_tag_list_has_the_cake_photo():
    assert "433031095" in vist.KEEP_ORIENTATION
