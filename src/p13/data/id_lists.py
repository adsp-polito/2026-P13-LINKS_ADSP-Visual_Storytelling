"""Shared helpers for the committed id lists in ``data/splits/``.  **Owner: Parsa.**

Used by the dataset loaders (VWP, VIST) to pick one story per group (scene, album,
image sequence) and to write each committed list once, never overwriting it.

Safety rule: before any list is written, every committed list of the split is checked
(:func:`check_committed_lists`), and a final list named by its size (``vist_test_1010``)
is never replaced by one with another size (:func:`ensure_count_list`). So a missing or
broken image can never hide behind a list with a new name.
"""

from __future__ import annotations

import logging
import random
import re
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path

from p13.common.subset import read_ids, subset_file, write_ids

log = logging.getLogger(__name__)

# Tag of a final list named by its size: "1010" in vist_test_1010.txt (not "dev200").
_SIZE_TAG_RE = re.compile(r"[1-9][0-9]*")


def one_per_group(ids: set[str], group_of: dict[str, str], seed: int) -> list[str]:
    """One random kept story per group (groups and ids sorted first, so it is deterministic)."""
    by_group: dict[str, list[str]] = defaultdict(list)
    for i in sorted(ids):
        by_group[group_of[i]].append(i)
    rng = random.Random(seed)
    return [rng.choice(by_group[g]) for g in sorted(by_group)]


def ensure_id_list(path: Path, ids: list[str], built: set[str], drops: dict[str, int]) -> None:
    """Write the committed id list ``path`` once; never overwrite an existing one.

    Raises if an existing list names stories that were not built here, because eval would
    then silently run on fewer stories than the committed list. Writes nothing if no story
    was built or if images are missing (the download is incomplete).
    """
    if path.exists():
        _check_built(path, built, drops)
        return
    if not built:
        log.warning("not writing %s: no stories were built", path)
        return
    if drops["missing_image"]:
        log.warning(
            "not writing %s: %d stories lack images. Download all images first.",
            path,
            drops["missing_image"],
        )
        return
    write_ids(path, ids)
    log.info("wrote %s (%d ids)", path, len(ids))


def _check_built(path: Path, built: set[str], drops: dict[str, int]) -> None:
    """Raise if the committed list ``path`` names a story that was not built here."""
    absent = [i for i in read_ids(path) if i not in built]
    if absent:
        raise RuntimeError(
            f"{path} lists {len(absent)} ids that were not built here (e.g. {absent[0]}); "
            f"check the images (drop counts: {drops})"
        )


def committed_lists(splits_dir: str | Path, dataset: str, split: str) -> list[Path]:
    """All committed lists of ``dataset`` / ``split`` (``<dataset>_<split>_<tag>.txt``), sorted."""
    return sorted(Path(splits_dir).glob(f"{dataset}_{split}_*.txt"))


def check_committed_lists(
    splits_dir: str | Path, dataset: str, split: str, built: set[str], drops: dict[str, int]
) -> None:
    """Raise if any committed list of ``dataset`` / ``split`` names a story not built here.

    Call it before writing lists. It also covers lists that a new run would look for under
    another name (a broken image can change the size in ``vwp_val_791``).
    """
    for path in committed_lists(splits_dir, dataset, split):
        _check_built(path, built, drops)


def count_lists(splits_dir: str | Path, dataset: str, split: str) -> list[Path]:
    """The committed lists of ``dataset`` / ``split`` named by their size (``vwp_val_791``)."""
    prefix = f"{dataset}_{split}_"
    return [
        p
        for p in committed_lists(splits_dir, dataset, split)
        if _SIZE_TAG_RE.fullmatch(p.stem.removeprefix(prefix))
    ]


def ensure_count_list(
    splits_dir: str | Path,
    dataset: str,
    split: str,
    ids: list[str],
    built: set[str],
    drops: dict[str, int],
    samples: Collection[str] = (),
) -> None:
    """The final list named by its size (``vist_test_1010``, ``vwp_val_791``).

    An existing size-named list is kept and checked, never replaced by one with another
    size; ``<dataset>_<split>_<len(ids)>.txt`` is written only if none exists yet. Raises if
    there are several size-named lists, because then it is unclear which one is the test set.
    ``samples`` names lists to leave out here (a smaller sample of the train list).
    """
    sized = [p for p in count_lists(splits_dir, dataset, split) if p.name not in samples]
    if len(sized) > 1:
        raise RuntimeError(
            f"several size-named lists for {dataset} {split}: {[p.name for p in sized]}; "
            "keep only the committed one"
        )
    if sized:
        _check_built(sized[0], built, drops)
        n = len(read_ids(sized[0]))
        if n != len(ids):
            log.warning("keeping %s (%d ids); this run has %d groups", sized[0], n, len(ids))
        return
    ensure_id_list(subset_file(splits_dir, dataset, split, str(len(ids))), ids, built, drops)
