"""Error analysis: the worst stories per failure type, ready to tag by hand.  **Owner: Nioosha.**

Reads a run folder written by ``p13-eval --stories`` (``scores.csv`` and, when present, the
per-item files ``halluc_ner_spans.jsonl``, ``halluc_objects.jsonl`` and
``groovist_phrases.jsonl``) plus the generated story files for the text. Human reference rows
are left out.

For every system and dataset split it picks up to ``per_category`` stories per category,
worst first (ties by story id), from the stories that have the metric:

* ``invented_specific``: ``halluc_ner`` > 0, most invented names / dates / places first;
  evidence = the flagged spans and their source.
* ``object_not_found``: ``halluc_obj_share`` > 0, highest share first; evidence = the nouns
  the detector did not find.
* ``ungrounded``: lowest ``groovist_raw``; evidence = the rated noun phrases under the
  threshold.
* ``low_coherence``: lowest ``rovist_c``.
* ``repetition``: lowest ``rovist_nr``.

Writes ``<run_dir>/error_analysis.csv``: ``category, dataset, split, id, system, metric,
value, evidence, story`` and two empty columns, ``tag`` (one of
:data:`p13.eval.human_check.TAGS` or a new one) and ``notes``, for the person reading them.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

from p13.common.config import ExperimentConfig
from p13.eval.blinding import read_stories
from p13.eval.metrics import HUMAN_MODEL, _write_csv
from p13.eval.report import read_scores, system_label

log = logging.getLogger(__name__)

ERRORS_FILE = "error_analysis.csv"
PER_CATEGORY = 5
CATEGORIES: tuple[tuple[str, str, bool], ...] = (
    ("invented_specific", "halluc_ner", True),
    ("object_not_found", "halluc_obj_share", True),
    ("ungrounded", "groovist_raw", False),
    ("low_coherence", "rovist_c", False),
    ("repetition", "rovist_nr", False),
)
ONLY_ABOVE_ZERO = ("halluc_ner", "halluc_obj_share")
COLUMNS: tuple[str, ...] = (
    "category",
    "dataset",
    "split",
    "id",
    "system",
    "metric",
    "value",
    "evidence",
    "story",
    "tag",
    "notes",
)

Row = tuple[str, str, str, str, str, str]


def _row_key(row: dict) -> Row:
    return (
        row["dataset"],
        row["split"],
        row["id"],
        row["model"],
        row.get("adapter") or "",
        row["prompt_id"],
    )


def read_evidence(run_dir: Path) -> dict[str, dict[Row, list[str]]]:
    """Evidence per metric and story from the per-item files that exist in ``run_dir``."""
    files = {
        "halluc_ner": ("halluc_ner_spans.jsonl", lambda r: f"{r['text']} ({r['source']})"),
        "halluc_obj_share": (
            "halluc_objects.jsonl",
            lambda r: None if r["found"] else f"{r['noun']} ({r['score']:.2f})",
        ),
        "groovist_raw": (
            "groovist_phrases.jsonl",
            lambda r: None if r["grounded"] or not r["rated"] else r["phrase"],
        ),
    }
    out: dict[str, dict[Row, list[str]]] = {metric: {} for metric in files}
    for metric, (name, describe) in files.items():
        path = run_dir / name
        if not path.is_file():
            log.info("%s not found: no evidence column for %s", path, metric)
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = describe(row)
                if text is not None:
                    out[metric].setdefault(_row_key(row), []).append(text)
    return out


def read_texts(story_files: Sequence[Path]) -> dict[Row, str]:
    texts: dict[Row, str] = {}
    for path in story_files:
        for s in read_stories(path):
            texts[(s.dataset, s.split, s.id, s.model, s.adapter or "", s.prompt_id)] = s.story
    return texts


def build_error_sheet(
    cfg: ExperimentConfig,
    story_files: Sequence[Path] = (),
    run_dir: Path | None = None,
    per_category: int = PER_CATEGORY,
) -> Path:
    """Write ``error_analysis.csv`` to the run folder and return its path."""
    if per_category < 1:
        raise ValueError(f"per_category must be at least 1, got {per_category}")
    run = Path(run_dir) if run_dir is not None else cfg.run_dir
    table, metrics = read_scores([run / "scores.csv"])
    evidence = read_evidence(run)
    texts = read_texts(story_files)
    rows: list[dict[str, object]] = []
    missing_text = 0
    for (dataset, split), systems in sorted(table.items()):
        for system in sorted(systems):
            if system[0] == HUMAN_MODEL:
                continue
            stories = systems[system]
            for category, metric, worst_high in CATEGORIES:
                if metric not in metrics:
                    continue
                scored = [(i, s[metric]) for i, s in stories.items() if metric in s]
                if metric in ONLY_ABOVE_ZERO:
                    scored = [(i, v) for i, v in scored if v > 0]
                scored.sort(key=lambda x: (-x[1] if worst_high else x[1], x[0]))
                for story_id, value in scored[:per_category]:
                    key = (dataset, split, story_id, *system)
                    text = texts.get(key, "")
                    missing_text += not text
                    rows.append(
                        {
                            "category": category,
                            "dataset": dataset,
                            "split": split,
                            "id": story_id,
                            "system": system_label(system),
                            "metric": metric,
                            "value": value,
                            "evidence": "; ".join(evidence.get(metric, {}).get(key, [])),
                            "story": text,
                            "tag": "",
                            "notes": "",
                        }
                    )
    if missing_text and story_files:
        log.warning("%d picked stories are in none of the story files given", missing_text)
    path = run / ERRORS_FILE
    _write_csv(path, list(COLUMNS), rows)
    log.info("error analysis: %d example rows written to %s", len(rows), path)
    return path
