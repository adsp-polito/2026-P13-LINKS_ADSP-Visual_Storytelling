"""Group values, paired differences and the decision rule, with bootstrap CIs.  **Owner: Nioosha.**

Input: one or more ``scores.csv`` files written by ``p13-eval --stories`` (one row per system
and story), plus ``system_scores.csv`` next to each one if it exists. Nothing else is read
except the group files (story id -> cluster), so no images or models are needed.

A **system** is ``model + adapter + prompt_id``; a **group** is one system on one dataset
split. Datasets are pooled only in ``scores_combined.csv``, which is for choosing the prompt;
every other file, and the decision rule, stays per dataset split.

Up to four files go to ``cfg.run_dir``, plus the PNGs of :mod:`p13.eval.figures` in
``cfg.run_dir / "figures"`` when matplotlib is installed:

* ``scores_summary.csv``: one row per group and metric with ``n`` (stories that have a score),
  ``n_missing`` (stories of the group without one), ``value`` and its CI. ``value`` is the mean
  over stories, except ``halluc_obj_share``: there it is the pooled share, all missed objects /
  all mentioned objects, over the stories that have a share. Group-level metrics from
  ``system_scores.csv`` (``distinct_2``) are copied without a CI.
* ``scores_paired.csv``: for every pair of systems on the same dataset split (never the human
  stories), per metric the difference ``b - a`` on the story ids that have a score in **both**
  systems, with its CI, and how many scored ids of each system were dropped. System ``a`` is
  the zero-shot one when exactly one of the two has an adapter.
* ``scores_decision.csv``: one row per fine-tuned system that has a zero-shot system with the
  same model and prompt on the same dataset split. The decision is dHM-based: the adapter wins
  when its paired ``dhm_norm`` (``ft_dhm_norm``, on the ids scored in both systems) is lower
  than the zero-shot one (``zs_dhm_norm``), on the point estimate, with no CI test; a tie does
  not win. ``adapter_wins`` is empty (with a warning) when ``dhm_norm`` has no paired score.
  The ``diff``, ``ci_low`` and ``ci_high`` of :data:`DECISION_REPORTED` (``dhm*``, grounding,
  coherence, hallucination and length) are copied for reporting only and do not decide. Not
  written (and an old one removed) when there is no such pair.
* ``scores_combined.csv``: one row per system scored on more than one dataset and metric, with
  ``datasets`` (the dataset splits pooled, e.g. ``vist/val+vwp/train``), ``n``, ``n_missing``
  and ``value`` over all their stories together: the mean over every scored story (so each
  dataset weighs by its number of scored stories), and for ``halluc_obj_share`` the pooled share.
  No CI. A system with two splits of one dataset gets no row (a warning says so). Not written
  (and an old one removed) when no system has more than one dataset.

``dhm_norm`` is added to the per-story scores whenever ``scores.csv`` has ``dhm_g``, ``dhm_c`` and
``dhm_nr``: the mean of the three absolute gaps, each divided by the largest gap its metric allows
(2 for GROOViST, which lies in (-1, 1); 1 for RoViST-C and RoViST-NR, in [0, 1]), so every part is
in [0, 1] and weighs the same. ``dhm`` stays the paper's unnormalised number. A story without all
three gaps gets no ``dhm_norm``.

CIs are percentile intervals (``eval.ci_level``) of a cluster bootstrap with
``eval.bootstrap_samples`` resamples and ``experiment.seed``: whole clusters are resampled, the
same ones for both systems of a pair. Clusters come from ``<dataset>_<split>_groups.tsv``
(VIST album, VWP scene, AESOP panel set) in ``data.jsonl_dir``, or in
``<data.sets_dir>/<dataset>`` when ``data.sets_dir`` is set. The file is required for VWP and
AESOP. Without it, VIST stories are resampled one by one, which is the same thing on the
committed VIST lists (one story per album).
"""

from __future__ import annotations

import csv
import itertools
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np

from p13.common.config import ExperimentConfig
from p13.common.subset import data_dir, groups_path, read_groups
from p13.eval import figures
from p13.eval.metrics import GROUP_COLUMNS, HUMAN_MODEL, ID_COLUMNS, _write_csv

log = logging.getLogger(__name__)

System: TypeAlias = tuple[str, str, str]
Split: TypeAlias = tuple[str, str]
StoryScores: TypeAlias = dict[str, dict[str, float]]
Table: TypeAlias = dict[Split, dict[System, StoryScores]]
Estimate: TypeAlias = tuple[float, float, float]

SUMMARY_FILE = "scores_summary.csv"
PAIRED_FILE = "scores_paired.csv"
DECISION_FILE = "scores_decision.csv"
COMBINED_FILE = "scores_combined.csv"
SYSTEM_SCORES_FILE = "system_scores.csv"

POOLED_METRIC = "halluc_obj_share"
POOL_WEIGHT = "n_objects"
SINGLETON_DATASETS = ("vist",)
DHM_NORM = "dhm_norm"
DHM_GAP_RANGES = {"dhm_g": 2.0, "dhm_c": 1.0, "dhm_nr": 1.0}
DECISION_METRIC = DHM_NORM
DECISION_REPORTED = (
    DHM_NORM,
    "dhm",
    "dhm_g",
    "dhm_c",
    "dhm_nr",
    "groovist_raw",
    "rovist_c",
    "halluc_ner_any",
    POOLED_METRIC,
    "length",
)

SYSTEM_COLUMNS = ("model", "adapter", "prompt_id")
SUMMARY_COLUMNS = (
    "dataset",
    "split",
    *SYSTEM_COLUMNS,
    "metric",
    "n",
    "n_missing",
    "value",
    "ci_low",
    "ci_high",
)
COMBINED_COLUMNS = (
    *SYSTEM_COLUMNS,
    "datasets",
    "metric",
    "n",
    "n_missing",
    "value",
)
PAIRED_COLUMNS = (
    "dataset",
    "split",
    *(f"a_{c}" for c in SYSTEM_COLUMNS),
    *(f"b_{c}" for c in SYSTEM_COLUMNS),
    "metric",
    "n_paired",
    "a_dropped",
    "b_dropped",
    "a_value",
    "b_value",
    "diff",
    "ci_low",
    "ci_high",
)


def resample_clusters(n_clusters: int, n: int, seed: int) -> np.ndarray:
    """``n`` bootstrap resamples of ``n_clusters`` clusters: an ``(n, n_clusters)`` index array."""
    return np.random.default_rng(seed).integers(0, n_clusters, size=(n, n_clusters))


def cluster_totals(columns: np.ndarray, clusters: Sequence[str]) -> np.ndarray:
    """Sum the story rows of ``columns`` per cluster: ``(stories, k)`` -> ``(clusters, k)``."""
    index = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    totals = np.zeros((len(index), columns.shape[1]))
    np.add.at(totals, [index[c] for c in clusters], columns)
    return totals


def _interval(stats: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(stats, [tail, 1.0 - tail])
    return float(low), float(high)


def ratio_ci(
    num: np.ndarray,
    den: np.ndarray,
    clusters: Sequence[str],
    n: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> Estimate:
    """``sum(num) / sum(den)`` with its cluster-bootstrap CI: ``(value, low, high)``.

    With ``den`` all ones this is the mean of ``num``. Whole clusters are resampled.
    """
    totals = cluster_totals(np.column_stack([num, den]), clusters)
    drawn = totals[resample_clusters(len(totals), n, seed)].sum(axis=1)
    value = totals[:, 0].sum() / totals[:, 1].sum()
    return (float(value), *_interval(drawn[:, 0] / drawn[:, 1], level))


def ratio_diff_ci(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    clusters: Sequence[str],
    n: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> Estimate:
    """``sum(num_b) / sum(den_b) - sum(num_a) / sum(den_a)`` on the same stories, with its CI.

    The four arrays are aligned story by story, and each resample draws the same clusters for
    both systems.
    """
    totals = cluster_totals(np.column_stack([num_a, den_a, num_b, den_b]), clusters)
    drawn = totals[resample_clusters(len(totals), n, seed)].sum(axis=1)
    whole = totals.sum(axis=0)
    value = whole[2] / whole[3] - whole[0] / whole[1]
    stats = drawn[:, 2] / drawn[:, 3] - drawn[:, 0] / drawn[:, 1]
    return (float(value), *_interval(stats, level))


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n: int = 1000,
    level: float = 0.95,
    seed: int = 42,
    clusters: Sequence[str] | None = None,
) -> Estimate:
    """Return ``(mean_diff, low, high)`` for ``mean(b - a)`` by resampling items.

    ``a`` and ``b`` hold the scores of two systems on the same stories, in the same order.
    ``clusters`` names the cluster of each story; without it every story is its own cluster.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(
            f"paired scores must be two 1-D arrays of one length: {a.shape}, {b.shape}"
        )
    if a.size == 0:
        raise ValueError("no paired scores to resample")
    ones = np.ones_like(a)
    names = [str(i) for i in range(a.size)] if clusters is None else clusters
    if len(names) != a.size:
        raise ValueError(f"{len(names)} cluster names for {a.size} stories")
    return ratio_diff_ci(a, ones, b, ones, names, n, level, seed)


def read_scores(score_files: Sequence[Path]) -> tuple[Table, list[str]]:
    """Per-story scores of every file, as ``table[(dataset, split)][system][id][metric]``.

    Also returns the metric columns in file order. An empty cell is a missing score and is left
    out. Raises on a missing file, missing id columns, a cell that is not a number and a story
    that appears twice in one group (also across files).
    """
    table: Table = {}
    metrics: dict[str, None] = {}
    for path in score_files:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found: score the stories first (p13-eval --stories)"
            )
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            absent = [c for c in ID_COLUMNS if c not in columns]
            if absent:
                raise ValueError(f"{path}: not a scores.csv, missing column(s) {absent}")
            names = [c for c in columns if c not in ID_COLUMNS]
            metrics.update(dict.fromkeys(names))
            for row in reader:
                system = (row["model"], row["adapter"], row["prompt_id"])
                stories = table.setdefault((row["dataset"], row["split"]), {}).setdefault(
                    system, {}
                )
                if row["id"] in stories:
                    raise ValueError(
                        f"{path}: story {row['id']} of {row['dataset']} {row['split']} is scored "
                        f"twice for {system_label(system)}"
                    )
                stories[row["id"]] = {
                    name: _number(row[name], path, name) for name in names if row[name] != ""
                }
    return table, list(metrics)


def add_dhm_norm(table: Table, metrics: list[str]) -> list[str]:
    """Add ``dhm_norm`` to every story that has all three ``dhm`` gaps; return the metric list.

    Nothing changes when a gap column is missing or ``dhm_norm`` is already in the files. The
    new metric goes right after ``dhm`` (or after the last gap when ``dhm`` is not there).
    """
    if DHM_NORM in metrics or any(gap not in metrics for gap in DHM_GAP_RANGES):
        return metrics
    for systems in table.values():
        for stories in systems.values():
            for scores in stories.values():
                if all(gap in scores for gap in DHM_GAP_RANGES):
                    parts = [abs(scores[gap]) / top for gap, top in DHM_GAP_RANGES.items()]
                    scores[DHM_NORM] = sum(parts) / len(parts)
    anchors = ["dhm"] if "dhm" in metrics else list(DHM_GAP_RANGES)
    at = max(metrics.index(name) for name in anchors) + 1
    return [*metrics[:at], DHM_NORM, *metrics[at:]]


def _number(cell: str, path: Path, column: str) -> float:
    try:
        return float(cell)
    except ValueError:
        raise ValueError(f"{path}: column {column} has {cell!r}, not a number") from None


def read_system_scores(score_files: Sequence[Path]) -> dict[tuple[Split, System], dict[str, str]]:
    """Rows of the ``system_scores.csv`` next to each scores file, by dataset split and system."""
    out: dict[tuple[Split, System], dict[str, str]] = {}
    for path in score_files:
        file = Path(path).parent / SYSTEM_SCORES_FILE
        if not file.is_file():
            continue
        with file.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (
                    (row["dataset"], row["split"]),
                    (row["model"], row["adapter"], row["prompt_id"]),
                )
                out[key] = row
    return out


def system_label(system: System) -> str:
    model, adapter, prompt_id = system
    return f"{model} + {adapter or 'no adapter'} + {prompt_id}"


def load_clusters(cfg: ExperimentConfig, dataset: str, split: str, ids: set[str]) -> dict[str, str]:
    """Cluster of every story id in ``ids``, from the dataset split's group file.

    Raises if the file is missing (except for VIST, where every story then is its own cluster,
    with a warning) or does not list one of the ids.
    """
    path = groups_path(data_dir(cfg, dataset), dataset, split)
    if not path.is_file():
        if dataset not in SINGLETON_DATASETS:
            raise FileNotFoundError(
                f"{path} not found: the bootstrap resamples whole {dataset} clusters and needs "
                "this file (written by p13-prepare)"
            )
        log.warning(
            "%s not found: resampling %s %s stories one by one (right only for a list with one "
            "story per album)",
            path,
            dataset,
            split,
        )
        return {i: i for i in ids}
    groups = read_groups(path)
    absent = sorted(ids - set(groups))
    if absent:
        raise ValueError(
            f"{path} has no group for {len(absent)} scored story id(s), e.g. {absent[0]}"
        )
    return {i: groups[i] for i in ids}


def _columns(
    stories: StoryScores, metric: str, ids: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Numerator and denominator of ``metric`` for ``ids``: (score, 1), or for the pooled object
    share (missed objects, mentioned objects)."""
    values = np.array([stories[i][metric] for i in ids], dtype=float)
    if metric != POOLED_METRIC:
        return values, np.ones_like(values)
    weights = np.array([stories[i][POOL_WEIGHT] for i in ids], dtype=float)
    return values * weights, weights


def scored_ids(stories: StoryScores, metric: str) -> list[str]:
    """Sorted ids of the stories that have a score for ``metric``.

    Raises if a story has a ``halluc_obj_share`` but no positive ``n_objects``, because the
    share can't be pooled then.
    """
    ids = sorted(i for i, scores in stories.items() if metric in scores)
    if metric == POOLED_METRIC:
        bad = [i for i in ids if stories[i].get(POOL_WEIGHT, 0.0) <= 0.0]
        if bad:
            raise ValueError(
                f"story {bad[0]} has a {POOLED_METRIC} but no positive {POOL_WEIGHT}: score "
                "both metrics in the same p13-eval run"
            )
    return ids


def _order(system: System) -> tuple[bool, str, str, str]:
    model, adapter, prompt_id = system
    return (adapter != "", model, prompt_id, adapter)


def summary_rows(
    cfg: ExperimentConfig,
    table: Table,
    metrics: Sequence[str],
    system_scores: dict[tuple[Split, System], dict[str, str]],
    clusters: dict[Split, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split_key in sorted(table):
        for system in sorted(table[split_key], key=_order):
            stories = table[split_key][system]
            head = dict(
                zip(("dataset", "split", *SYSTEM_COLUMNS), (*split_key, *system), strict=True)
            )
            for metric in metrics:
                ids = scored_ids(stories, metric)
                row = {
                    **head,
                    "metric": metric,
                    "n": len(ids),
                    "n_missing": len(stories) - len(ids),
                }
                if ids:
                    num, den = _columns(stories, metric, ids)
                    names = [clusters[split_key][i] for i in ids]
                    row["value"], row["ci_low"], row["ci_high"] = ratio_ci(
                        num,
                        den,
                        names,
                        cfg.eval.bootstrap_samples,
                        cfg.eval.ci_level,
                        cfg.experiment.seed,
                    )
                rows.append(row)
            group_row = system_scores.get((split_key, system), {})
            for metric, cell in group_row.items():
                if metric not in GROUP_COLUMNS and cell != "":
                    rows.append(
                        {
                            **head,
                            "metric": metric,
                            "n": group_row["n_stories"],
                            "value": float(cell),
                        }
                    )
    return rows


def paired_rows(
    cfg: ExperimentConfig,
    table: Table,
    metrics: Sequence[str],
    clusters: dict[Split, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split_key in sorted(table):
        systems = sorted((s for s in table[split_key] if s[0] != HUMAN_MODEL), key=_order)
        for a, b in itertools.combinations(systems, 2):
            head: dict[str, object] = {"dataset": split_key[0], "split": split_key[1]}
            head.update({f"a_{c}": v for c, v in zip(SYSTEM_COLUMNS, a, strict=True)})
            head.update({f"b_{c}": v for c, v in zip(SYSTEM_COLUMNS, b, strict=True)})
            stories_a, stories_b = table[split_key][a], table[split_key][b]
            for metric in metrics:
                ids_a, ids_b = scored_ids(stories_a, metric), scored_ids(stories_b, metric)
                both = sorted(set(ids_a) & set(ids_b))
                row = {
                    **head,
                    "metric": metric,
                    "n_paired": len(both),
                    "a_dropped": len(ids_a) - len(both),
                    "b_dropped": len(ids_b) - len(both),
                }
                if both:
                    num_a, den_a = _columns(stories_a, metric, both)
                    num_b, den_b = _columns(stories_b, metric, both)
                    row["a_value"] = float(num_a.sum() / den_a.sum())
                    row["b_value"] = float(num_b.sum() / den_b.sum())
                    row["diff"], row["ci_low"], row["ci_high"] = ratio_diff_ci(
                        num_a,
                        den_a,
                        num_b,
                        den_b,
                        [clusters[split_key][i] for i in both],
                        cfg.eval.bootstrap_samples,
                        cfg.eval.ci_level,
                        cfg.experiment.seed,
                    )
                rows.append(row)
    return rows


def combined_rows(table: Table, metrics: Sequence[str]) -> list[dict[str, object]]:
    """Every metric of every system scored on more than one dataset, over all its stories.

    The value pools the stories of all the system's dataset splits as in :func:`summary_rows`
    (mean over scored stories, pooled share for ``halluc_obj_share``), with no CI. A system with
    two splits of one dataset is skipped with a warning, and a warning is logged when the model
    systems were not all scored on the same datasets.
    """
    splits_of: dict[System, list[Split]] = {}
    for split_key in sorted(table):
        for system in table[split_key]:
            splits_of.setdefault(system, []).append(split_key)
    rows: list[dict[str, object]] = []
    covered: set[str] = set()
    for system in sorted(splits_of, key=_order):
        splits = splits_of[system]
        if len(splits) < 2:
            continue
        names = [dataset for dataset, _ in splits]
        label = "+".join(f"{dataset}/{split}" for dataset, split in splits)
        if len(set(names)) < len(names):
            log.warning(
                "no combined row for %s: it is scored on two splits of one dataset (%s)",
                system_label(system),
                label,
            )
            continue
        if system[0] != HUMAN_MODEL:
            covered.add(label)
        head = dict(zip(SYSTEM_COLUMNS, system, strict=True))
        for metric in metrics:
            num = den = 0.0
            n = missing = 0
            for split_key in splits:
                stories = table[split_key][system]
                ids = scored_ids(stories, metric)
                n += len(ids)
                missing += len(stories) - len(ids)
                if ids:
                    part_num, part_den = _columns(stories, metric, ids)
                    num += float(part_num.sum())
                    den += float(part_den.sum())
            row: dict[str, object] = {
                **head,
                "datasets": label,
                "metric": metric,
                "n": n,
                "n_missing": missing,
            }
            if n:
                row["value"] = num / den
            rows.append(row)
    if len(covered) > 1:
        log.warning(
            "combined values come from different datasets (%s): compare only systems with the "
            "same datasets",
            ", ".join(sorted(covered)),
        )
    return rows


def decision_columns() -> list[str]:
    return [
        "dataset",
        "split",
        *SYSTEM_COLUMNS,
        f"zs_{DECISION_METRIC}",
        f"ft_{DECISION_METRIC}",
        "adapter_wins",
        *(f"{m}_{part}" for m in DECISION_REPORTED for part in ("diff", "ci_low", "ci_high")),
    ]


def decision_rows(paired: list[dict[str, object]]) -> list[dict[str, object]]:
    """The decision for every fine-tuned system against its zero-shot twin (same model and
    prompt, no adapter), from the rows of :func:`paired_rows`.

    The adapter wins when its paired :data:`DECISION_METRIC` value is lower than the zero-shot
    one. Without a paired score for that metric, ``adapter_wins`` is left empty.
    """
    by_pair: dict[tuple[object, ...], dict[str, dict[str, object]]] = {}
    for row in paired:
        twin = (
            row["a_adapter"] == ""
            and row["b_adapter"] != ""
            and row["a_model"] == row["b_model"]
            and row["a_prompt_id"] == row["b_prompt_id"]
        )
        if twin:
            key = (row["dataset"], row["split"], *(row[f"b_{c}"] for c in SYSTEM_COLUMNS))
            by_pair.setdefault(key, {})[str(row["metric"])] = row
    rows: list[dict[str, object]] = []
    for key, by_metric in by_pair.items():
        out = dict(zip(("dataset", "split", *SYSTEM_COLUMNS), key, strict=True))
        for metric in DECISION_REPORTED:
            row = by_metric.get(metric, {})
            for part in ("diff", "ci_low", "ci_high"):
                out[f"{metric}_{part}"] = row.get(part, "")
        decider = by_metric.get(DECISION_METRIC, {})
        zs_value, ft_value = decider.get("a_value"), decider.get("b_value")
        out[f"zs_{DECISION_METRIC}"] = "" if zs_value is None else zs_value
        out[f"ft_{DECISION_METRIC}"] = "" if ft_value is None else ft_value
        if zs_value is None or ft_value is None:
            out["adapter_wins"] = ""
            log.warning(
                "no decision for %s on %s %s: %s has no paired score",
                system_label(key[2:]),
                key[0],
                key[1],
                DECISION_METRIC,
            )
        else:
            out["adapter_wins"] = float(ft_value) < float(zs_value)
        rows.append(out)
    return rows


def build_report(cfg: ExperimentConfig, score_files: list[Path]) -> Path:
    """Write the summary, paired, decision and combined files to ``cfg.run_dir``; return the
    summary path."""
    if not 0.0 < cfg.eval.ci_level < 1.0:
        raise ValueError(f"eval.ci_level must be between 0 and 1, got {cfg.eval.ci_level}")
    if cfg.eval.bootstrap_samples < 1:
        raise ValueError(f"eval.bootstrap_samples must be >= 1, got {cfg.eval.bootstrap_samples}")
    table, metrics = read_scores(score_files)
    if not table:
        raise ValueError(f"no scored stories in {[str(p) for p in score_files]}")
    metrics = add_dhm_norm(table, metrics)
    clusters = {
        (dataset, split): load_clusters(
            cfg, dataset, split, {i for stories in systems.values() for i in stories}
        )
        for (dataset, split), systems in table.items()
    }
    summary = summary_rows(cfg, table, metrics, read_system_scores(score_files), clusters)
    paired = paired_rows(cfg, table, metrics, clusters)
    decisions = decision_rows(paired)
    combined = combined_rows(table, metrics)

    out = cfg.run_dir / SUMMARY_FILE
    _write_csv(out, list(SUMMARY_COLUMNS), summary)
    _write_csv(cfg.run_dir / PAIRED_FILE, list(PAIRED_COLUMNS), paired)
    decision_out = cfg.run_dir / DECISION_FILE
    if decisions:
        _write_csv(decision_out, decision_columns(), decisions)
    else:
        decision_out.unlink(missing_ok=True)
    combined_out = cfg.run_dir / COMBINED_FILE
    if combined:
        _write_csv(combined_out, list(COMBINED_COLUMNS), combined)
    else:
        combined_out.unlink(missing_ok=True)
    if figures.matplotlib_available():
        drawn = figures.write_figures(cfg.run_dir / figures.FIGURES_DIR, summary, paired, combined)
        log.info("wrote %d figures to %s", len(drawn), cfg.run_dir / figures.FIGURES_DIR)
    else:
        log.info("matplotlib is not installed: no figures (install the notebooks extra)")
    log.info(
        "wrote %d summary rows, %d paired rows, %d decision rows and %d combined rows to %s "
        "(%d resamples, %.0f%% CI, seed %d)",
        len(summary),
        len(paired),
        len(decisions),
        len(combined),
        cfg.run_dir,
        cfg.eval.bootstrap_samples,
        100 * cfg.eval.ci_level,
        cfg.experiment.seed,
    )
    return out
