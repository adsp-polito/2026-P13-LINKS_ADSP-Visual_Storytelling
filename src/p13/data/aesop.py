"""AESOP to unified JSONL.

Expected raw layout (see ``data/README.md`` and ``data/download_aesop.py``)::

    data/raw/aesop/train.json
    data/raw/aesop/test.json
    data/raw/aesop/image_renderings/<storyid>/panel_{0,1,2}.jpg

Pipeline for :func:`prepare`:

1. Read ``<split>.json`` (``train`` or ``test``; AESOP has no ``val`` split), enforce unique IDs,
   verify any per-item ``split`` field matches ``<split>``, and fail if ``train.json`` and
   ``test.json`` share any ``storyid``.
2. Resolve the 3 panel images by filename stem (JSON lists ``.png`` while disk holds ``.jpg``)
   and drop a whole story if any panel image is missing or broken.
3. Resize kept images to long side <= ``cfg.data.max_image_side`` into
   ``data/images/aesop/<split>/``.
4. Apply light typography and sentence-boundary fixes to the raw human text (quotes, zero-width
   spaces, punctuation spacing, and missing full stops between panels when the next panel starts
   with a capital letter) while keeping human spelling, grammar, and doll names untouched.
   ``dis`` and ``dii`` are both ``[]`` (AESOP has no separate image captions).
5. Write ``data/processed/aesop_<split>.jsonl``, ``aesop_<split>_groups.tsv`` (grouped by the
   SHA-256 of the 3 raw panel images so identical-panel stories share a bootstrap cluster), and
   the committed ID lists (``aesop_train_dev<N>`` and ``aesop_test_<n>``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from p13.common.config import ExperimentConfig
from p13.common.jsonl import write_jsonl
from p13.common.schema import MAX_IMAGES, MIN_IMAGES, StoryRecord
from p13.common.subset import groups_path, sample_ids, subset_path, write_groups
from p13.data.id_lists import check_committed_lists, ensure_count_list, ensure_id_list
from p13.data.images import find_image, is_valid_image, resize_long_side

log = logging.getLogger(__name__)

PANELS_PER_STORY = 3
IMAGE_DIR_NAME = "image_renderings"
DROP_REASONS = ("bad_length", "empty_story", "empty_panel", "missing_image", "broken_image")

_QUOTE_TRANSLATION = str.maketrans(
    {
        "`": "'",
        "´": "'",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
    }
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"(?<=\S) +([.,!?;:])")
# Add missing space after a sentence period ("house.He", "Mr.Jeff", "grocery's.He", "dad.he")
# without splitting initials/abbreviations ("a.m.", "Ph.D.", "t.v.", "o.k", "T.V.") or decimals.
_SPACE_AFTER_DOT_RE = re.compile(r"(?<=[A-Za-z'][a-z])\.(?=[A-Za-z](?!\.))")
_SPACE_AFTER_PUNCT_RE = re.compile(r"(?<=[A-Za-z])([,!?])(?=[A-Za-z])")
_PANEL_END_PUNCT_RE = re.compile(r"""[.!?,;:"')\]-]$""")
_NEXT_SENTENCE_RE = re.compile(r"""^(?:["'(\[]*[A-Z]|-\s)""")


@dataclass(frozen=True)
class RawStory:
    story_id: str
    panel_stems: list[str]
    panels: list[str]


def normalize_panel(text: object) -> str:
    """Normalise raw panel typography and punctuation spacing without changing words or spelling."""
    if text is None:
        return ""
    cleaned = str(text).replace("\u200b", "").replace("…", "...").translate(_QUOTE_TRANSLATION)
    cleaned = " ".join(cleaned.split())
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _SPACE_AFTER_DOT_RE.sub(". ", cleaned)
    cleaned = _SPACE_AFTER_PUNCT_RE.sub(r"\1 ", cleaned)
    return cleaned


def join_panels(panels: list[str]) -> str:
    """Join panel texts; add `.` if end punctuation is missing before a capital or `- `."""
    if not panels:
        return ""
    parts = [panels[0]]
    for prev, curr in itertools.pairwise(panels):
        needs_dot = (
            bool(prev)
            and bool(curr)
            and not _PANEL_END_PUNCT_RE.search(prev)
            and bool(_NEXT_SENTENCE_RE.match(curr))
        )
        parts.append((". " if needs_dot else " ") + curr)
    return "".join(parts)


def panel_group_id(panel_paths: list[Path]) -> str:
    """Deterministic 16-hex-char cluster ID from the raw bytes of a story's 3 panel images."""
    digest = hashlib.sha256()
    for path in panel_paths:
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def read_json(path: Path, *, expected_split: str | None = None) -> list[RawStory]:
    """Parse ``train.json`` or ``test.json`` into ordered ``RawStory`` records."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of story dicts, got {type(data).__name__}")

    stories: list[RawStory] = []
    seen: set[str] = set()
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{path}[{idx}]: expected a story dict, got {type(item).__name__}")
        raw_id = item.get("storyid")
        story_id = str(raw_id).strip() if raw_id is not None else ""
        if not story_id:
            raise ValueError(f"{path}[{idx}]: missing or empty storyid")
        if story_id in seen:
            raise ValueError(f"{path}: duplicate storyid {story_id!r}")
        seen.add(story_id)

        item_split = item.get("split")
        if (
            expected_split is not None
            and item_split is not None
            and str(item_split).strip() != expected_split
        ):
            raise ValueError(
                f"{path}: story {story_id!r} has split={item_split!r}, expected {expected_split!r}"
            )

        raw_paths = item.get("image_path") or []
        raw_texts = item.get("text") or []
        stories.append(
            RawStory(
                story_id=story_id,
                panel_stems=[Path(str(p)).stem for p in raw_paths],
                panels=[normalize_panel(t) for t in raw_texts],
            )
        )
    return stories


def check_no_split_overlap(raw_dir: Path, split: str, stories: list[RawStory]) -> None:
    """Fail if ``train.json`` and ``test.json`` share any ``storyid``."""
    other_split = "test" if split == "train" else "train"
    other_path = raw_dir / f"{other_split}.json"
    if not other_path.is_file():
        return
    other_ids = {s.story_id for s in read_json(other_path, expected_split=other_split)}
    overlap = sorted({s.story_id for s in stories} & other_ids)
    if overlap:
        raise ValueError(
            f"AESOP train.json and test.json share {len(overlap)} storyid(s), e.g. {overlap[:5]}"
        )


def build_records(
    stories: list[RawStory],
    *,
    split: str,
    raw_image_dir: Path,
    out_image_dir: Path,
    max_image_side: int,
) -> tuple[list[StoryRecord], dict[str, int]]:
    """Validate stories and images, resize kept panels, and return ``(records, drop_counts)``."""
    drops = dict.fromkeys(DROP_REASONS, 0)
    records: list[StoryRecord] = []

    for story in stories:
        panels = [normalize_panel(p) for p in story.panels]
        if (
            len(story.panel_stems) != PANELS_PER_STORY
            or len(panels) != PANELS_PER_STORY
            or not (MIN_IMAGES <= len(story.panel_stems) <= MAX_IMAGES)
        ):
            drops["bad_length"] += 1
            continue
        if not any(panels):
            drops["empty_story"] += 1
            continue
        if not all(panels):
            drops["empty_panel"] += 1
            continue

        story_dir = raw_image_dir / story.story_id
        resolved: list[Path | str] = []
        for stem in story.panel_stems:
            raw = find_image(story_dir, stem)
            if raw is None:
                resolved.append("missing_image")
            elif not is_valid_image(raw):
                resolved.append("broken_image")
            else:
                resolved.append(raw)

        failed = {c for c in resolved if isinstance(c, str)}
        if failed:
            drops["missing_image" if "missing_image" in failed else "broken_image"] += 1
            continue

        images: list[str] = []
        for stem, raw in zip(story.panel_stems, resolved, strict=True):
            assert isinstance(raw, Path)
            dst = out_image_dir / f"{story.story_id}_{stem}.jpg"
            resize_long_side(raw, dst, max_side=max_image_side)
            images.append(dst.as_posix())

        records.append(
            StoryRecord(
                id=story.story_id,
                dataset="aesop",
                split=split,
                images=images,
                story=join_panels(panels),
                dis=[],
                dii=[],
            )
        )

    log.info(
        "AESOP %s: kept %d of %d stories, dropped %s",
        split,
        len(records),
        len(stories),
        drops,
    )
    return records, drops


def story_groups(
    stories: list[RawStory], raw_image_dir: Path, kept_ids: set[str]
) -> dict[str, str]:
    """Map each kept story ID to its 3-panel image-sequence hash for cluster bootstrap."""
    by_id = {s.story_id: s for s in stories if s.story_id in kept_ids}
    out: dict[str, str] = {}
    for story in stories:
        if story.story_id not in by_id:
            continue
        story_dir = raw_image_dir / story.story_id
        paths = [find_image(story_dir, stem) for stem in story.panel_stems]
        assert all(p is not None for p in paths)
        out[story.story_id] = panel_group_id([p for p in paths if p is not None])
    return out


def _write_id_lists(
    cfg: ExperimentConfig,
    split: str,
    records: list[StoryRecord],
    drops: dict[str, int],
) -> None:
    """Write committed ID lists once (seed ``cfg.experiment.seed``), never overwriting them."""
    built = {r.id for r in records}
    check_committed_lists(cfg.data.splits_dir, "aesop", split, built, drops)
    if split == "train":
        size = cfg.data.dev_subset_size
        if len(built) < size:
            log.warning("AESOP train: only %d stories, so the dev list is smaller", len(built))
        path = subset_path(cfg.data.splits_dir, "aesop", "train", size)
        ensure_id_list(path, sample_ids(built, size, cfg.experiment.seed), built, drops)
    elif split == "test":
        ids = sorted(built, key=lambda i: (len(i), i))
        ensure_count_list(cfg.data.splits_dir, "aesop", "test", ids, built, drops)


def prepare(cfg: ExperimentConfig, split: str) -> Path:
    """Prepare one AESOP split (``train`` or ``test``) and return the written JSONL path."""
    if split == "val":
        raise ValueError("AESOP has only train and test splits (no val); use --split train or test")
    if split not in ("train", "test"):
        raise ValueError(f"unknown AESOP split {split!r}; expected 'train' or 'test'")

    raw_dir = Path(cfg.data.raw_dir) / "aesop"
    json_path = raw_dir / f"{split}.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"{json_path} not found; run: python data/download_aesop.py")
    raw_image_dir = raw_dir / IMAGE_DIR_NAME
    if not raw_image_dir.is_dir():
        raise FileNotFoundError(f"{raw_image_dir} not found; run: python data/download_aesop.py")

    stories = read_json(json_path, expected_split=split)
    check_no_split_overlap(raw_dir, split, stories)
    records, drops = build_records(
        stories,
        split=split,
        raw_image_dir=raw_image_dir,
        out_image_dir=Path(cfg.data.image_dir) / "aesop" / split,
        max_image_side=cfg.data.max_image_side,
    )
    out_path = Path(cfg.data.jsonl_dir) / f"aesop_{split}.jsonl"
    if not records:
        raise RuntimeError(
            f"AESOP {split}: no stories were built (dropped {drops}); "
            f"is {raw_image_dir} complete? {out_path} was not changed."
        )

    n = write_jsonl(out_path, records)
    log.info("AESOP %s: wrote %d records to %s", split, n, out_path)
    groups = story_groups(stories, raw_image_dir, {r.id for r in records})
    write_groups(groups_path(cfg.data.jsonl_dir, "aesop", split), groups)
    _write_id_lists(cfg, split, records, drops)
    return out_path
