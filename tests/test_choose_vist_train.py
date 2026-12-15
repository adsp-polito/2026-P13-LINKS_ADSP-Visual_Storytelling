"""data/choose_vist_train.py: quotas, filters and the fixed choice, on a small made-up VIST."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from collections import Counter

import pytest


def _module():
    spec = importlib.util.spec_from_file_location("choose_vist", "data/choose_vist_train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["choose_vist"] = mod  # dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


cv = _module()


def _album(sis, album_id, event, owner, *, stories=2, media="photo", licence="4", photos=None):
    """Add one album with five photos and ``stories`` stories (ids ``<album>0``, ``<album>1``)."""
    photos = photos or [f"{album_id}p{k}" for k in range(5)]
    sis["albums"].append({"id": album_id, "vist_label": event, "owner": owner})
    for p in dict.fromkeys(photos):
        sis["images"].append({"id": p, "media": media, "license": licence})
    for n in range(stories):
        for k, p in enumerate(photos):
            ann = {
                "album_id": album_id,
                "story_id": f"{album_id}{n}",
                "photo_flickr_id": p,
                "worker_arranged_photo_order": k,
                "text": "we had fun .",
            }
            sis["annotations"].append([ann])


def _empty():
    return {"albums": [], "images": [], "annotations": []}


def _train(sizes):
    sis = _empty()
    n = 100
    for event, size in sizes.items():
        for _ in range(size):
            _album(sis, str(n), event, f"owner{n}")
            n += 1
    return sis


def test_quotas_are_proportional_and_never_zero():
    q = cv.quotas({"beach": 700, "party": 296, "rare": 4}, 100)
    assert q == {"beach": 70, "party": 29, "rare": 1}
    assert sum(cv.quotas({"a": 1, "b": 1, "c": 1}, 10).values()) == 10


def test_quotas_keep_the_total_with_many_tiny_types():
    sizes = {"big": 1000, **{f"tiny{k}": 1 for k in range(20)}}
    q = cv.quotas(sizes, 30)
    assert sum(q.values()) == 30
    assert min(q.values()) == 1


def test_quotas_give_a_raised_tiny_type_no_second_story():
    # Exact shares 24.4, 24.4, 24.4, 26.0, 0.8. "tiny" is raised to 1, so the one story left
    # goes to "a" (largest rest, first name), not to "tiny" as before (Behrad's repro).
    q = cv.quotas({"a": 244, "b": 244, "c": 244, "d": 260, "tiny": 8}, 100)
    assert q == {"a": 25, "b": 24, "c": 24, "d": 26, "tiny": 1}


def test_quotas_need_one_story_per_type():
    with pytest.raises(ValueError, match="not enough"):
        cv.quotas({"a": 1, "b": 1}, 1)


def test_choice_has_one_story_per_album_and_a_reserve_per_type():
    out, skipped = cv.choose(_train({"beach": 60, "party": 30}), [], total=30)
    roles = Counter((c.event_type, c.role) for c in out)
    assert roles == {
        ("beach", "main"): 20,
        ("party", "main"): 10,
        ("beach", "reserve"): 6,  # 30 %
        ("party", "reserve"): 3,
    }
    assert len({c.story_id[:-1] for c in out}) == len(out)  # story id = album id + one digit
    assert [c.order for c in out if c.role == "main" and c.event_type == "party"] == [*range(1, 11)]
    assert not skipped


def test_choice_does_not_depend_on_the_input_order():
    sis = _train({"beach": 40, "party": 20})
    shuffled = {k: random.Random(1).sample(v, len(v)) for k, v in sis.items()}
    assert cv.choose(sis, [], total=20) == cv.choose(shuffled, [], total=20)
    assert cv.choose(sis, [], total=20) != cv.choose(sis, [], total=20, seed=7)


def test_unusable_stories_are_skipped():
    sis = _train({"beach": 12})
    _album(sis, "900", "beach", "o1", media="video")
    _album(sis, "901", "beach", "o2", licence="0")
    _album(sis, "902", "beach", "o3", photos=["a", "b", "c", "d", "d"])
    _album(sis, "903", "beach", "eval_owner")
    _album(sis, "904", "beach", "o4", photos=["e0", "x1", "x2", "x3", "x4"])
    _album(sis, "905", "beach", "o6", photos=["f0", "f1", "f2", "f3", "f4", "f4"])
    _album(sis, "689", "beach", "o5", stories=1)  # story 6890
    evals = _empty()
    _album(evals, "1", "beach", "eval_owner", photos=["e0", "e1", "e2", "e3", "e4"])
    out, skipped = cv.choose(sis, [evals], total=12)
    assert skipped == {
        "video frame": 2,
        "all rights reserved": 2,
        "not five different photos": 4,
        "photographer in val/test": 2,
        "album or photo in val/test": 2,
        "broken or empty text": 1,
    }
    assert {c.story_id[:-1] for c in out} == {str(n) for n in range(100, 112)}


def test_photographer_limit():
    sis = _train({"beach": 5})
    for n in range(900, 910):
        _album(sis, str(n), "beach", "busy")
    out, _ = cv.choose(sis, [], total=5)
    assert sum(c.story_id.startswith("90") for c in out) <= cv.MAX_PER_OWNER


def test_error_if_a_type_cannot_fill_its_quota():
    sis = _train({"beach": 5})
    for n in range(900, 905):
        _album(sis, str(n), "party", "o", media="video")
    with pytest.raises(ValueError, match="event type party: only 0 of 2"):
        cv.choose(sis, [], total=4)


def test_main_writes_the_list_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cv, "TARGET", 10)
    for split, sis in (("train", _train({"beach": 30})), ("val", _empty()), ("test", _empty())):
        path = tmp_path / f"{split}.story-in-sequence.json"
        path.write_text(json.dumps(sis), encoding="utf-8")
    out = tmp_path / "splits" / "list.tsv"
    args = ["--sis-dir", str(tmp_path), "--out", str(out)]
    assert cv.main(args) == 0
    assert "10 main, 3 reserve, 1 event types" in capsys.readouterr().out
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "story_id\tevent_type\trole\torder"
    assert len(lines) == 14
    assert cv.main(args) == 0  # same choice: the file is kept
    out.write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="never changes"):
        cv.main(args)
    assert out.read_text(encoding="utf-8") == "changed\n"


def test_committed_list_is_complete():
    """The committed file itself: 1,000 main stories, no story twice, 69 event types."""
    with open("data/splits/vist_train_candidates.tsv", encoding="utf-8") as f:
        header, *rows = [line.rstrip("\n").split("\t") for line in f]
    assert tuple(header) == cv.COLUMNS
    main = [r for r in rows if r[2] == "main"]
    assert len(main) == cv.TARGET
    assert len({r[1] for r in main}) == 69
    assert len({r[0] for r in rows}) == len(rows)
    assert {r[2] for r in rows} == {"main", "reserve"}
    ids = {r[0] for r in rows}
    for name in ("vist_val_dev200.txt", "vist_test_1010.txt"):
        with open(f"data/splits/{name}", encoding="utf-8") as f:
            assert not ids & {line.strip() for line in f}, name
