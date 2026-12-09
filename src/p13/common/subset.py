"""Fixed story subsets: committed id lists in ``data/splits/``.

A list is named ``<dataset>_<split>_<tag>.txt``. The dev lists (tag ``dev<N>``, default
200 stories, seed 42) are written once by ``p13-prepare``; other tags (``1010``, ``791``)
name fixed evaluation lists. Lists are committed, so every teammate uses exactly the same
stories. :func:`load_subset_records` is the one place that turns ``data.subset`` into
records, for generation and evaluation alike.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from pathlib import Path

from p13.common.config import DEFAULT_SEED, SUBSET_TAG_RE, ExperimentConfig
from p13.common.jsonl import read_jsonl
from p13.common.schema import StoryRecord


def sample_ids(ids: Iterable[str], n: int = 200, seed: int = DEFAULT_SEED) -> list[str]:
    """Deterministic sample of ``n`` ids (sorted first, so input order does not matter)."""
    pool = sorted(set(ids))
    if n >= len(pool):
        return pool
    return sorted(random.Random(seed).sample(pool, n))


def subset_path(splits_dir: str | Path, dataset: str, split: str, n: int = 200) -> Path:
    return Path(splits_dir) / f"{dataset}_{split}_dev{n}.txt"


def subset_file(splits_dir: str | Path, dataset: str, split: str, tag: str) -> Path:
    """``<splits_dir>/<dataset>_<split>_<tag>.txt``; ``tag`` is e.g. ``dev200`` or ``1010``."""
    if not SUBSET_TAG_RE.fullmatch(tag):
        raise ValueError(f"bad subset tag {tag!r}: use a-z and 0-9, not starting with 0")
    return Path(splits_dir) / f"{dataset}_{split}_{tag}.txt"


SET_STORIES_FILE = "stories.jsonl"


def data_dir(cfg: ExperimentConfig, dataset: str) -> Path:
    """Folder of the side files of ``dataset`` (``<dataset>_<split>_groups.tsv``, VWP characters
    and movies): ``data.jsonl_dir``, or ``<data.sets_dir>/<dataset>`` when ``data.sets_dir`` is set.
    """
    if cfg.data.sets_dir is None:
        return Path(cfg.data.jsonl_dir)
    return Path(cfg.data.sets_dir) / dataset


def read_split_records(cfg: ExperimentConfig, dataset: str, split: str) -> list[StoryRecord]:
    """Every story of ``dataset`` / ``split``.

    Without ``data.sets_dir``: ``<data.jsonl_dir>/<dataset>_<split>.jsonl``. With it: the stories
    of every ``<data.sets_dir>/<dataset>/<set>/stories.jsonl`` whose ``split`` field (the source
    split) is ``split``, with relative image paths resolved against their set folder. Raises if
    nothing is found or an id appears in two sets.
    """
    if cfg.data.sets_dir is None:
        path = Path(cfg.data.jsonl_dir) / f"{dataset}_{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found; run p13-prepare, unpack the processed JSONL, "
                "or set data.sets_dir"
            )
        return read_jsonl(path, StoryRecord)
    root = Path(cfg.data.sets_dir) / dataset
    files = sorted(root.glob(f"*/{SET_STORIES_FILE}"))
    if not files:
        raise FileNotFoundError(f"no {root}/<set>/{SET_STORIES_FILE} found (data.sets_dir)")
    records: list[StoryRecord] = []
    seen: dict[str, Path] = {}
    for file in files:
        for r in read_jsonl(file, StoryRecord):
            if r.dataset != dataset:
                raise ValueError(f"{file} holds a {r.dataset} story ({r.id}), not {dataset}")
            if r.split != split:
                continue
            if r.id in seen:
                raise ValueError(
                    f"{dataset} {split} story {r.id} is in both {seen[r.id]} and {file}"
                )
            seen[r.id] = file
            images = [p if Path(p).is_absolute() else str(file.parent / p) for p in r.images]
            records.append(r.model_copy(update={"images": images}))
    if not records:
        raise FileNotFoundError(f"no {dataset} {split} stories in {root}/<set>/{SET_STORIES_FILE}")
    return records


def load_subset_records(cfg: ExperimentConfig, dataset: str) -> list[StoryRecord]:
    """Stories of ``dataset`` / ``cfg.data.split`` selected by ``cfg.data.subset``.

    The stories come from :func:`read_split_records`. ``"full"`` returns all of them. Any other
    tag returns the records listed in :func:`subset_file`, in list order. Raises if the stories
    or the list file are missing, or if the list names an id that is not among the stories.
    """
    split = cfg.data.split
    records = read_split_records(cfg, dataset, split)
    if cfg.data.subset == "full":
        return records
    ids_path = subset_file(cfg.data.splits_dir, dataset, split, cfg.data.subset)
    if not ids_path.is_file():
        raise FileNotFoundError(
            f"{ids_path} not found; run p13-prepare first or use --set data.subset=full"
        )
    by_id = {r.id: r for r in records}
    want = read_ids(ids_path)
    missing = [i for i in want if i not in by_id]
    if missing:
        raise RuntimeError(
            f"{ids_path} lists {len(missing)} id(s) missing from the {dataset} {split} stories "
            f"(e.g. {missing[0]})"
        )
    return [by_id[i] for i in want]


def groups_path(jsonl_dir: str | Path, dataset: str, split: str) -> Path:
    """``<jsonl_dir>/<dataset>_<split>_groups.tsv``: story id -> group (VWP scene, VIST album)."""
    return Path(jsonl_dir) / f"{dataset}_{split}_groups.tsv"


def write_groups(path: str | Path, groups: dict[str, str]) -> None:
    """Write ``id<TAB>group`` lines (after an ``id<TAB>group`` header), in the given order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["id\tgroup\n", *(f"{i}\t{g}\n" for i, g in groups.items())]
    path.write_text("".join(lines), encoding="utf-8")


def read_groups(path: str | Path) -> dict[str, str]:
    """Inverse of :func:`write_groups`."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "id\tgroup":
        raise ValueError(f"{path}: expected an 'id<TAB>group' header")
    return dict(line.split("\t", 1) for line in lines[1:] if line)


def write_ids(path: str | Path, ids: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")


def read_ids(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
