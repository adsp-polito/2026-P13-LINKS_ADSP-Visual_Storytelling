"""Static report figures (PNG) from the rows :mod:`p13.eval.report` writes.  **Owner: Nioosha.**

:func:`write_figures` is called by ``report.build_report`` and writes to ``<run_dir>/figures``:

* ``summary_<dataset>_<split>.png``: one panel per headline metric (:data:`HEADLINE`), one row
  per system (the human stories included), the group value with its CI.
* ``pairs_dhm_norm_<dataset>_<split>.png``: every paired difference ``b - a`` on ``dhm_norm``
  with its CI, one row per pair of systems.
* ``adapter_<dataset>_<split>.png``: for the zero-shot vs fine-tuned pairs only, the paired
  difference with its CI on every metric the decision file reports.
* ``combined_dhm_norm.png``: ``dhm_norm`` over all datasets per system, from
  ``scores_combined.csv``.

A figure is skipped when it has nothing to show. Old PNGs in the folder are removed first, so
every figure comes from the same run. matplotlib is optional (``notebooks`` extra): without it
nothing is drawn and the report still runs. Colours follow the system, never its rank: the
model systems take the categorical slots in a fixed order across all figures, the human stories
a neutral grey, and every row is named on its axis so colour is never the only label.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

FIGURES_DIR = "figures"
HEADLINE = (
    "dhm_norm",
    "groovist_raw",
    "rovist_c",
    "rovist_nr",
    "halluc_ner_any",
    "halluc_obj_share",
)
ADAPTER_METRICS = (
    "dhm_norm",
    "dhm",
    "groovist_raw",
    "rovist_c",
    "halluc_ner_any",
    "halluc_obj_share",
    "length",
)
METRIC_TITLES = {
    "dhm_norm": "dHM, normalised (lower = closer to human)",
    "dhm": "dHM (lower = closer to human)",
    "groovist_raw": "GROOViST raw (grounding)",
    "rovist_c": "RoViST-C (coherence)",
    "rovist_nr": "RoViST-NR (higher = less repetition)",
    "halluc_ner_any": "Stories with an invented name, place or date",
    "halluc_obj_share": "Mentioned objects not found in the images",
    "length": "Length (words)",
}
SERIES = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
HUMAN_COLOUR = "#8c8c8c"
OVERFLOW_COLOUR = "#b3b3b3"
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
BASELINE = "#999999"
HUMAN_MODEL = "human"

System = tuple[str, str, str]


def matplotlib_available() -> bool:
    return importlib.util.find_spec("matplotlib") is not None


def system_name(system: System) -> str:
    model, adapter, prompt_id = system
    if model == HUMAN_MODEL:
        return "human reference"
    name = f"{model.rsplit('/', 1)[-1]} {prompt_id}"
    if adapter:
        name += f" + {Path(adapter).name or adapter}"
    return name


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _system(row: dict[str, Any], prefix: str = "") -> System:
    return (
        str(row[f"{prefix}model"]),
        str(row[f"{prefix}adapter"] or ""),
        str(row[f"{prefix}prompt_id"]),
    )


def system_colours(summary: Sequence[dict[str, Any]]) -> dict[System, str]:
    """A colour per system: model systems take :data:`SERIES` in first-seen order (grey past
    the last slot), the human stories :data:`HUMAN_COLOUR`."""
    colours: dict[System, str] = {}
    slot = 0
    for row in summary:
        system = _system(row)
        if system in colours:
            continue
        if system[0] == HUMAN_MODEL:
            colours[system] = HUMAN_COLOUR
            continue
        colours[system] = SERIES[slot] if slot < len(SERIES) else OVERFLOW_COLOUR
        slot += 1
    return colours


def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="both", colors=TEXT_SECONDARY, labelsize=8, length=0)
    ax.tick_params(axis="y", labelcolor=TEXT_PRIMARY)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))


def _interval(ax: Any, y: float, value: float, low: float | None, high: float | None, colour: str):
    if low is not None and high is not None:
        ax.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round", zorder=2)
    ax.scatter([value], [y], s=64, color=colour, edgecolors=SURFACE, linewidths=1.5, zorder=3)


def _rows_by_split(rows: Sequence[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault((str(row["dataset"]), str(row["split"])), []).append(row)
    return out


def _save(fig: Any, path: Path) -> Path:
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _summary_figure(
    split: tuple[str, str], rows: list[dict[str, Any]], colours: dict[System, str], out: Path
) -> Path | None:
    import matplotlib.pyplot as plt

    systems = list(dict.fromkeys(_system(r) for r in rows))
    values = {(_system(r), r["metric"]): r for r in rows}
    metrics = [
        m
        for m in HEADLINE
        if any(_number(values.get((s, m), {}).get("value")) is not None for s in systems)
    ]
    if not metrics:
        return None
    ncols = min(3, len(metrics))
    nrows = -(-len(metrics) // ncols)
    height = 0.45 * len(systems) + 1.1
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(max(4.2 * ncols, 6.4), height * nrows), squeeze=False, sharey=True
    )
    fig.patch.set_facecolor(SURFACE)
    ys = list(range(len(systems)))[::-1]
    for k, ax in enumerate(axes.flat):
        if k >= len(metrics):
            ax.set_visible(False)
            continue
        metric = metrics[k]
        _style(ax)
        for system, y in zip(systems, ys, strict=True):
            row = values.get((system, metric), {})
            value = _number(row.get("value"))
            if value is None:
                continue
            _interval(
                ax,
                y,
                value,
                _number(row.get("ci_low")),
                _number(row.get("ci_high")),
                colours.get(system, OVERFLOW_COLOUR),
            )
        ax.set_title(METRIC_TITLES.get(metric, metric), fontsize=9, color=TEXT_PRIMARY, loc="left")
        ax.set_yticks(ys, [system_name(s) for s in systems])
        ax.set_ylim(-0.6, len(systems) - 0.4)
        ax.margins(x=0.15)
    fig.suptitle(
        f"{split[0]} {split[1]}: value per system with 95% CI",
        fontsize=10,
        color=TEXT_PRIMARY,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return _save(fig, out)


def _diff_figure(
    title: str,
    panels: list[tuple[str, list[tuple[str, float, float | None, float | None]]]],
    colour: str,
    out: Path,
) -> Path | None:
    import matplotlib.pyplot as plt

    panels = [(name, items) for name, items in panels if items]
    if not panels:
        return None
    labels = list(dict.fromkeys(label for _, items in panels for label, *_ in items))
    ncols = min(3, len(panels))
    nrows = -(-len(panels) // ncols)
    height = 0.45 * len(labels) + 1.1
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(max(4.2 * ncols, 6.4), height * nrows), squeeze=False, sharey=True
    )
    fig.patch.set_facecolor(SURFACE)
    ys = {label: y for label, y in zip(labels, list(range(len(labels)))[::-1], strict=True)}
    for k, ax in enumerate(axes.flat):
        if k >= len(panels):
            ax.set_visible(False)
            continue
        name, items = panels[k]
        _style(ax)
        ax.axvline(0.0, color=BASELINE, linewidth=1, zorder=1)
        for label, diff, low, high in items:
            _interval(ax, ys[label], diff, low, high, colour)
        ax.set_title(METRIC_TITLES.get(name, name), fontsize=9, color=TEXT_PRIMARY, loc="left")
        ax.set_yticks(list(ys.values()), list(ys))
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.margins(x=0.15)
    fig.suptitle(title, fontsize=10, color=TEXT_PRIMARY, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, out)


def _pair_items(
    rows: list[dict[str, Any]], metric: str
) -> list[tuple[str, float, float | None, float | None]]:
    items = []
    for row in rows:
        diff = _number(row.get("diff"))
        if row["metric"] != metric or diff is None:
            continue
        label = f"{system_name(_system(row, 'b_'))} − {system_name(_system(row, 'a_'))}"
        items.append((label, diff, _number(row.get("ci_low")), _number(row.get("ci_high"))))
    return items


def _is_adapter_pair(row: dict[str, Any]) -> bool:
    return (
        not row["a_adapter"]
        and bool(row["b_adapter"])
        and row["a_model"] == row["b_model"]
        and row["a_prompt_id"] == row["b_prompt_id"]
    )


def _combined_figure(
    rows: Sequence[dict[str, Any]], colours: dict[System, str], out: Path
) -> Path | None:
    import matplotlib.pyplot as plt

    bars = [
        (_system(r), _number(r.get("value")), str(r["datasets"]))
        for r in rows
        if r["metric"] == "dhm_norm" and _number(r.get("value")) is not None
    ]
    if not bars:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(bars) + 1.2))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ys = list(range(len(bars)))[::-1]
    top = max(value for _, value, _ in bars)
    for (system, value, _), y in zip(bars, ys, strict=True):
        ax.barh(y, value, height=0.55, color=colours.get(system, OVERFLOW_COLOUR), zorder=2)
        ax.text(
            value + top * 0.01,
            y,
            f"{value:.4f}",
            va="center",
            ha="left",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    ax.set_yticks(ys, [system_name(s) for s, _, _ in bars])
    ax.set_xlim(0, top * 1.18)
    datasets = ", ".join(sorted({d for _, _, d in bars}))
    ax.set_title(
        f"dHM, normalised, all datasets together ({datasets})\nlower = closer to human",
        fontsize=9,
        color=TEXT_PRIMARY,
        loc="left",
    )
    fig.tight_layout()
    return _save(fig, out)


def _slug(*parts: str) -> str:
    return "_".join("".join(c if c.isalnum() else "-" for c in p) for p in parts)


def write_figures(
    out_dir: Path,
    summary: Sequence[dict[str, Any]],
    paired: Sequence[dict[str, Any]],
    combined: Sequence[dict[str, Any]],
) -> list[Path]:
    """Draw every figure of the module docstring into ``out_dir``; return the files written."""
    import matplotlib

    matplotlib.use("Agg")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    colours = system_colours(summary)
    written: list[Path | None] = []
    for split, rows in sorted(_rows_by_split(summary).items()):
        written.append(
            _summary_figure(split, rows, colours, out_dir / f"summary_{_slug(*split)}.png")
        )
    for split, rows in sorted(_rows_by_split(paired).items()):
        written.append(
            _diff_figure(
                f"{split[0]} {split[1]}: paired difference b − a with 95% CI",
                [("dhm_norm", _pair_items(rows, "dhm_norm"))],
                SERIES[0],
                out_dir / f"pairs_dhm_norm_{_slug(*split)}.png",
            )
        )
        twins = [r for r in rows if _is_adapter_pair(r)]
        written.append(
            _diff_figure(
                f"{split[0]} {split[1]}: fine-tuned − zero-shot with 95% CI",
                [(m, _pair_items(twins, m)) for m in ADAPTER_METRICS],
                SERIES[0],
                out_dir / f"adapter_{_slug(*split)}.png",
            )
        )
    written.append(_combined_figure(combined, colours, out_dir / "combined_dhm_norm.png"))
    return [path for path in written if path is not None]
