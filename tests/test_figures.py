"""figures.py: report PNGs from made-up summary, paired and combined rows."""

from __future__ import annotations

import csv
import logging

import pytest

from p13.common.config import load_config
from p13.eval import figures, report
from p13.eval.metrics import ID_COLUMNS

pytest.importorskip("matplotlib")

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ZS = {"model": MODEL, "adapter": "", "prompt_id": "P1"}
FT = {"model": MODEL, "adapter": "adapters/e1", "prompt_id": "P1"}
P2 = {"model": MODEL, "adapter": "", "prompt_id": "P2"}
HUMAN = {"model": "human", "adapter": "", "prompt_id": "reference"}


def _summary(dataset="vist", split="val"):
    rows = []
    for k, system in enumerate((ZS, P2, FT, HUMAN)):
        for metric in figures.HEADLINE:
            value = "" if system is HUMAN and metric == "dhm_norm" else 0.1 * (k + 1)
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    **system,
                    "metric": metric,
                    "value": value,
                    "ci_low": "" if value == "" else value - 0.05,
                    "ci_high": "" if value == "" else value + 0.05,
                }
            )
    return rows


def _paired(a, b, metric, diff, dataset="vist", split="val"):
    return {
        "dataset": dataset,
        "split": split,
        **{f"a_{k}": v for k, v in a.items()},
        **{f"b_{k}": v for k, v in b.items()},
        "metric": metric,
        "diff": diff,
        "ci_low": diff - 0.01,
        "ci_high": diff + 0.01,
    }


def _report_inputs(tmp_path, n=5):
    cfg = load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={tmp_path / 'processed'}",
            f"output.dir={tmp_path / 'outputs'}",
            "eval.bootstrap_samples=50",
        ],
    )
    path = cfg.run_dir / "scores.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*ID_COLUMNS, "rovist_c", "length"])
        writer.writeheader()
        for k in range(n):
            writer.writerow(
                {
                    "dataset": "vist",
                    "split": "val",
                    "id": f"s{k}",
                    **ZS,
                    "rovist_c": 0.5,
                    "length": 50,
                }
            )
    return cfg, path


def _is_png(path):
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_every_figure_is_written_with_a_fixed_name(tmp_path):
    paired = [
        _paired(ZS, P2, "dhm_norm", -0.02),
        _paired(ZS, FT, "dhm_norm", -0.03),
        _paired(ZS, FT, "rovist_c", 0.1),
        _paired(ZS, FT, "length", -12.0),
    ]
    combined = [
        {**ZS, "datasets": "vist/val+vwp/train", "metric": "dhm_norm", "value": 0.12},
        {**P2, "datasets": "vist/val+vwp/train", "metric": "dhm_norm", "value": 0.11},
        {**HUMAN, "datasets": "vist/val+vwp/train", "metric": "dhm_norm", "value": ""},
    ]
    written = figures.write_figures(tmp_path / "figures", _summary(), paired, combined)
    assert [p.name for p in written] == [
        "summary_vist_val.png",
        "pairs_dhm_norm_vist_val.png",
        "adapter_vist_val.png",
        "combined_dhm_norm.png",
    ]
    assert all(_is_png(p) for p in written)


def test_figures_without_content_are_skipped_and_old_ones_removed(tmp_path):
    out = tmp_path / "figures"
    out.mkdir()
    (out / "stale.png").write_bytes(b"old")
    paired = [_paired(ZS, P2, "dhm_norm", -0.02, dataset="vwp", split="train")]
    written = figures.write_figures(out, _summary(dataset="vwp", split="train"), paired, [])
    assert [p.name for p in written] == ["summary_vwp_train.png", "pairs_dhm_norm_vwp_train.png"]
    assert sorted(p.name for p in out.iterdir()) == [p.name for p in sorted(written)]


def test_colours_follow_the_system_and_humans_are_grey():
    rows = _summary() + _summary(dataset="vwp", split="train")
    colours = figures.system_colours(rows)
    systems = [tuple(s.values()) for s in (ZS, P2, FT)]
    assert [colours[s] for s in systems] == list(figures.SERIES[:3])
    assert colours[tuple(HUMAN.values())] == figures.HUMAN_COLOUR


def test_system_names():
    assert figures.system_name(tuple(ZS.values())) == "Qwen3-VL-4B-Instruct P1"
    assert figures.system_name(tuple(FT.values())) == "Qwen3-VL-4B-Instruct P1 + e1"
    assert figures.system_name(tuple(HUMAN.values())) == "human reference"


def test_report_draws_figures_into_the_run_folder(tmp_path, caplog):
    cfg, scores = _report_inputs(tmp_path)
    with caplog.at_level(logging.INFO):
        report.build_report(cfg, [scores])
    assert (cfg.run_dir / figures.FIGURES_DIR / "summary_vist_val.png").is_file()
    assert "wrote 1 figures" in caplog.text


def test_report_runs_without_matplotlib(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(figures, "matplotlib_available", lambda: False)
    cfg, scores = _report_inputs(tmp_path, n=1)
    with caplog.at_level(logging.INFO):
        report.build_report(cfg, [scores])
    assert not (cfg.run_dir / figures.FIGURES_DIR).exists()
    assert "matplotlib is not installed" in caplog.text
