"""Hide which system wrote a story (the "model label hidden" step).  **Owner: Nioosha.**

Used by the pairwise LLM judge and the human check. Two story files of two different systems
are paired on ``(dataset, split, id)``; for every pair a seeded coin decides which story is
shown as "A" and which as "B". Raters and the judge only see the items file; the key file maps
A / B back to the systems and is written to a separate path that raters never get.

* Items file (JSONL): ``item_id, dataset, split, id, story_a, story_b``.
* Key file (JSONL): ``item_id, dataset, split, id, A, B`` with the system labels of
  :func:`system_label`.
* Verdicts are one of :data:`VERDICTS`; :func:`unblind` turns ``A`` / ``B`` into the system
  label and keeps ``tie`` / ``both_bad``.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from p13.common.jsonl import read_jsonl
from p13.common.schema import GeneratedStory

log = logging.getLogger(__name__)

VERDICTS: tuple[str, ...] = ("A", "B", "tie", "both_bad")
Key = tuple[str, str, str]


@dataclass(frozen=True)
class Pair:
    """One blinded item: the same image sequence told by two systems."""

    item_id: str
    story_a: GeneratedStory
    story_b: GeneratedStory

    @property
    def key(self) -> Key:
        return self.story_a.key


def system_label(story: GeneratedStory) -> str:
    """``model + adapter + prompt_id``, as in the report (``no adapter`` for zero-shot)."""
    return f"{story.model} + {story.adapter or 'no adapter'} + {story.prompt_id}"


def item_id(key: Key) -> str:
    dataset, split, story_id = key
    return f"{dataset}-{split}-{story_id}"


def read_stories(path: str | Path) -> list[GeneratedStory]:
    """Every story of a GeneratedStory JSONL file (ids unique per dataset split)."""
    return read_jsonl(path, GeneratedStory)


def _by_key(stories: Sequence[GeneratedStory], side: str) -> tuple[str, dict[Key, GeneratedStory]]:
    if not stories:
        raise ValueError(f"no stories on the {side} side")
    labels = sorted({system_label(s) for s in stories})
    if len(labels) != 1:
        raise ValueError(f"the {side} side mixes {len(labels)} systems: {labels}")
    out: dict[Key, GeneratedStory] = {}
    for story in stories:
        if story.key in out:
            raise ValueError(f"the {side} side has story {story.key} twice")
        out[story.key] = story
    return labels[0], out


def make_pairs(
    left: Sequence[GeneratedStory], right: Sequence[GeneratedStory], seed: int = 42
) -> list[Pair]:
    """Pair stories with the same ``(dataset, split, id)`` and randomise A/B per item.

    Each side must hold exactly one system, the two systems must differ, and at least one key
    must be shared. Keys on only one side are left out with a warning. Pairs come sorted by key,
    and the A/B coin is drawn in that order from ``random.Random(seed)``.
    """
    left_label, left_by = _by_key(left, "left")
    right_label, right_by = _by_key(right, "right")
    if left_label == right_label:
        raise ValueError(f"both sides are the same system: {left_label}")
    shared = sorted(left_by.keys() & right_by.keys())
    if not shared:
        raise ValueError(f"{left_label} and {right_label} share no (dataset, split, id)")
    dropped = len(left_by) + len(right_by) - 2 * len(shared)
    if dropped:
        log.warning("%d stories are on one side only and are not paired", dropped)
    rng = random.Random(seed)
    pairs: list[Pair] = []
    for key in shared:
        first, second = left_by[key], right_by[key]
        if rng.random() < 0.5:
            first, second = second, first
        pairs.append(Pair(item_id(key), first, second))
    return pairs


def item_row(pair: Pair) -> dict[str, str]:
    dataset, split, story_id = pair.key
    return {
        "item_id": pair.item_id,
        "dataset": dataset,
        "split": split,
        "id": story_id,
        "story_a": pair.story_a.story,
        "story_b": pair.story_b.story,
    }


def key_row(pair: Pair) -> dict[str, str]:
    dataset, split, story_id = pair.key
    return {
        "item_id": pair.item_id,
        "dataset": dataset,
        "split": split,
        "id": story_id,
        "A": system_label(pair.story_a),
        "B": system_label(pair.story_b),
    }


def write_lines(path: Path, rows: Sequence[dict[str, object]]) -> None:
    """Write JSON lines to a temp file, then rename, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_blind(pairs: Sequence[Pair], items_path: Path, key_path: Path) -> None:
    """Write rater-facing items (no system names) and the private unblinding key."""
    items_path, key_path = Path(items_path), Path(key_path)
    if items_path.resolve() == key_path.resolve():
        raise ValueError("the items file and the key file must be different files")
    write_lines(items_path, [item_row(p) for p in pairs])
    write_lines(key_path, [key_row(p) for p in pairs])


def read_key(path: str | Path) -> dict[str, dict[str, str]]:
    """The key file as ``{item_id: {"item_id", "dataset", "split", "id", "A", "B"}}``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: the key is written by the export step")
    out: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in ("item_id", "A", "B") if k not in row]
            if missing:
                raise ValueError(f"{path}:{n}: missing {missing}")
            if row["item_id"] in out:
                raise ValueError(f"{path}:{n}: item {row['item_id']} twice")
            out[row["item_id"]] = row
    return out


def unblind_one(verdict: str, entry: dict[str, str]) -> str:
    """``A`` / ``B`` -> the system label of that side; ``tie`` / ``both_bad`` unchanged."""
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}; expected one of {list(VERDICTS)}")
    return entry[verdict] if verdict in ("A", "B") else verdict


def unblind(verdicts: dict[str, str], key: dict[str, dict[str, str]]) -> dict[str, str]:
    """Map per-item verdicts ``A|B|tie|both_bad`` back to system names."""
    absent = sorted(set(verdicts) - set(key))
    if absent:
        raise ValueError(f"{len(absent)} item(s) not in the key, e.g. {absent[0]}")
    return {item: unblind_one(v, key[item]) for item, v in verdicts.items()}
