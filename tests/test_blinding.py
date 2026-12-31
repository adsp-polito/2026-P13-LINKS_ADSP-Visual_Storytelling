"""blinding.py: pairing, A/B coin, items and key files, unblinding."""

from __future__ import annotations

import json

import pytest

from p13.common.schema import GeneratedStory
from p13.eval import blinding

ZS = ("Qwen/Qwen3-VL-4B-Instruct", None, "P2")
FT = ("Qwen/Qwen3-VL-4B-Instruct", "adapters/e1", "P2")


def _story(system, story_id, text="a story.", dataset="vist", split="val"):
    model, adapter, prompt_id = system
    return GeneratedStory(
        id=story_id,
        dataset=dataset,
        split=split,
        model=model,
        adapter=adapter,
        prompt_id=prompt_id,
        story=text,
    )


def _sides(n=20):
    left = [_story(ZS, str(i), f"zero-shot {i}.") for i in range(n)]
    right = [_story(FT, str(i), f"fine-tuned {i}.") for i in range(n)]
    return left, right


def test_pairs_share_keys_and_both_sides_land_on_a():
    left, right = _sides()
    pairs = blinding.make_pairs(left, right, seed=42)
    assert [p.key for p in pairs] == sorted(s.key for s in left)
    on_a = {blinding.system_label(p.story_a) for p in pairs}
    assert on_a == {blinding.system_label(left[0]), blinding.system_label(right[0])}
    for p in pairs:
        assert p.story_a.key == p.story_b.key
        assert {p.story_a.adapter, p.story_b.adapter} == {None, "adapters/e1"}


def test_coin_is_seeded():
    left, right = _sides()
    first = [p.story_a.adapter for p in blinding.make_pairs(left, right, seed=42)]
    assert first == [p.story_a.adapter for p in blinding.make_pairs(left, right, seed=42)]
    assert first != [p.story_a.adapter for p in blinding.make_pairs(left, right, seed=7)]


def test_keys_on_one_side_only_are_dropped(caplog):
    left, right = _sides(3)
    pairs = blinding.make_pairs(left, right[:2])
    assert [p.key[2] for p in pairs] == ["0", "1"]
    assert "1 stories are on one side only" in caplog.text


def test_sides_are_checked():
    left, right = _sides(2)
    with pytest.raises(ValueError, match="same system"):
        blinding.make_pairs(left, left)
    with pytest.raises(ValueError, match="mixes 2 systems"):
        blinding.make_pairs([*left, right[0]], right)
    with pytest.raises(ValueError, match="twice"):
        blinding.make_pairs([left[0], left[0]], right)
    with pytest.raises(ValueError, match="no stories"):
        blinding.make_pairs([], right)
    with pytest.raises(ValueError, match="share no"):
        blinding.make_pairs(left, [_story(FT, "x")])


def test_items_hide_the_systems_and_the_key_unblinds(tmp_path):
    left, right = _sides(4)
    pairs = blinding.make_pairs(left, right)
    items, key_path = tmp_path / "raters" / "items.jsonl", tmp_path / "private" / "key.jsonl"
    blinding.write_blind(pairs, items, key_path)

    text = items.read_text(encoding="utf-8")
    assert "Qwen" not in text and "adapters" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert set(rows[0]) == {"item_id", "dataset", "split", "id", "story_a", "story_b"}
    assert rows[0]["item_id"] == "vist-val-0"

    key = blinding.read_key(key_path)
    first = pairs[0]
    assert key[first.item_id]["A"] == blinding.system_label(first.story_a)
    out = blinding.unblind({first.item_id: "A", pairs[1].item_id: "both_bad"}, key)
    assert out == {
        first.item_id: blinding.system_label(first.story_a),
        pairs[1].item_id: "both_bad",
    }


def test_unblind_and_files_are_checked(tmp_path):
    left, right = _sides(1)
    pairs = blinding.make_pairs(left, right)
    path = tmp_path / "same.jsonl"
    with pytest.raises(ValueError, match="different files"):
        blinding.write_blind(pairs, path, path)
    blinding.write_blind(pairs, tmp_path / "items.jsonl", tmp_path / "key.jsonl")
    key = blinding.read_key(tmp_path / "key.jsonl")
    with pytest.raises(ValueError, match="unknown verdict"):
        blinding.unblind({"vist-val-0": "C"}, key)
    with pytest.raises(ValueError, match="not in the key"):
        blinding.unblind({"vist-val-9": "A"}, key)
    with pytest.raises(FileNotFoundError, match="export step"):
        blinding.read_key(tmp_path / "missing.jsonl")
