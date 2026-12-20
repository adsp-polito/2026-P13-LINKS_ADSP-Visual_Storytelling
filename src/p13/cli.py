"""Command-line entry points (installed by ``pyproject.toml``).

    p13-prepare  --config CFG [--split val|train|test|all]   raw datasets → unified JSONL
    p13-generate --config CFG                                stories (adapter OFF or ON)
    p13-train    --config CFG                                LoRA / QLoRA adapter
    p13-eval     --config CFG --stories FILE [FILE ...] [--with-human]   metrics → scores CSV
    p13-eval     --config CFG --calibrate-groovist        GROOViST threshold per dataset
    p13-eval     --config CFG --calibrate-objects         object-check threshold per dataset
    p13-eval     --config CFG --report [SCORES ...]       group values, differences and CIs
    p13-eval     --config CFG --human-check-export LEFT RIGHT   blinded rater pages
    p13-eval     --config CFG --human-check-import SHEET [SHEET ...]   rater CSVs -> kappa, wins
    p13-eval     --config CFG --judge LEFT RIGHT          pairwise multimodal LLM judge
    p13-eval     --config CFG --judge-validate HUMAN_ITEMS   judge vs human check agreement
    p13-eval     --config CFG --error-analysis [STORIES ...]   worst stories per failure type

Common flags: ``--set key.sub=value`` (repeatable) to override the config,
``--dry-run`` to print the resolved config and exit.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from p13.common.config import ExperimentConfig, load_config
from p13.common.logging import setup_logging
from p13.common.seed import set_seed

log = logging.getLogger("p13")


def _parser(prog: str, description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=description)
    p.add_argument("--config", required=True, type=Path, help="experiment YAML in configs/")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set model.load_in_4bit=true (repeatable)",
    )
    p.add_argument("--dry-run", action="store_true", help="print resolved config and exit")
    return p


def _run(
    args: argparse.Namespace, job: str, fn: Callable[[ExperimentConfig, argparse.Namespace], object]
) -> int:
    cfg = load_config(args.config, args.overrides)
    setup_logging(cfg.logging.level)
    if args.dry_run:
        print(json.dumps(cfg.to_dict(), indent=2))
        return 0
    set_seed(cfg.experiment.seed)
    log.info(
        "%s: %s_%s (seed %d)", job, cfg.experiment.id, cfg.experiment.name, cfg.experiment.seed
    )
    try:
        fn(cfg, args)
    except NotImplementedError as e:
        log.error("not implemented yet: %s", e)
        return 2
    return 0


# ---------------------------------------------------------------- p13-prepare

DATASET_SPLITS: dict[str, tuple[str, ...]] = {
    "vist": ("train", "val", "test"),
    "vwp": ("train", "val"),
    "aesop": ("train", "test"),
}


def _prepare(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from p13.data import aesop, vist, vwp

    loaders = {"vist": vist.prepare, "vwp": vwp.prepare, "aesop": aesop.prepare}
    splits = ["train", "val", "test"] if args.split == "all" else [args.split or cfg.data.split]
    for ds in cfg.data.datasets:
        valid = DATASET_SPLITS[ds]
        for split in splits:
            if split not in valid:
                log.info("%s has no %s split, skipping (valid: %s)", ds, split, ", ".join(valid))
                continue
            out = loaders[ds](cfg, split)
            log.info("wrote %s", out)


def prepare_main(argv: list[str] | None = None) -> int:
    p = _parser("p13-prepare", "Preprocess raw datasets into the unified JSONL format.")
    p.add_argument("--split", choices=["train", "val", "test", "all"], default=None)
    return _run(p.parse_args(argv), "prepare", _prepare)


# ---------------------------------------------------------------- p13-generate


def _generate(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from p13.infer.generate import generate

    generate(cfg)


def generate_main(argv: list[str] | None = None) -> int:
    p = _parser("p13-generate", "Generate stories (zero-shot or with a LoRA adapter).")
    return _run(p.parse_args(argv), "generate", _generate)


# ---------------------------------------------------------------- p13-train


def _train(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from p13.train.sft import train

    train(cfg)


def train_main(argv: list[str] | None = None) -> int:
    p = _parser("p13-train", "Train a LoRA / QLoRA adapter on SIS stories.")
    return _run(p.parse_args(argv), "train", _train)


# ---------------------------------------------------------------- p13-eval


def _eval(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    if args.calibrate_groovist:
        from p13.eval.groovist import calibrate

        calibrate(cfg)
        return
    if args.calibrate_objects:
        from p13.eval.objects import calibrate as calibrate_objects

        calibrate_objects(cfg)
        return
    if args.report is not None:
        from p13.eval.report import build_report

        build_report(cfg, args.report or [cfg.run_dir / "scores.csv"])
        return
    if args.human_check_export is not None:
        from p13.eval.human_check import export_human_check

        export_human_check(cfg, *args.human_check_export)
        return
    if args.human_check_import is not None:
        from p13.eval.human_check import import_human_check

        import_human_check(cfg, args.human_check_import)
        return
    if args.judge is not None:
        from p13.eval.judge import judge_pairs

        judge_pairs(cfg, *args.judge)
        return
    if args.judge_validate is not None:
        from p13.eval.judge import judge_agreement

        judge_agreement(cfg, args.judge_validate)
        return
    if args.error_analysis is not None:
        from p13.eval.error_analysis import build_error_sheet

        build_error_sheet(cfg, args.error_analysis)
        return
    from p13.eval.metrics import evaluate

    if args.ignore_threshold_mismatch:
        cfg.eval.ignore_threshold_mismatch = True
    evaluate(cfg, args.stories, with_human=args.with_human)


def eval_main(argv: list[str] | None = None) -> int:
    p = _parser("p13-eval", "Score generated stories (GeneratedStory JSONL).")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument(
        "--stories",
        nargs="+",
        type=Path,
        help="every story file of the experiment in one call: each run replaces scores.csv",
    )
    what.add_argument(
        "--calibrate-groovist",
        action="store_true",
        help="fix eval.groovist_threshold per dataset on eval.calibration_subset and exit",
    )
    what.add_argument(
        "--calibrate-objects",
        action="store_true",
        help="fix eval.obj_threshold per dataset on eval.calibration_subset and exit",
    )
    what.add_argument(
        "--report",
        nargs="*",
        type=Path,
        metavar="SCORES",
        help="summarise scores.csv files (default: the one in the run folder): group values, "
        "paired differences and the decision rule, with bootstrap CIs",
    )
    what.add_argument(
        "--human-check-export",
        nargs=2,
        type=Path,
        metavar=("LEFT", "RIGHT"),
        help="pair two systems' story files and write one blinded HTML page per rater to "
        "<run_dir>/human_check/raters (the key goes to <run_dir>/human_check/private)",
    )
    what.add_argument(
        "--human-check-import",
        nargs="+",
        type=Path,
        metavar="SHEET",
        help="rater CSV files or folders: unblind, Fleiss' kappa, majority verdicts and wins",
    )
    what.add_argument(
        "--judge",
        nargs=2,
        type=Path,
        metavar=("LEFT", "RIGHT"),
        help="judge two systems' story files pairwise with the multimodal LLM judge "
        "(eval.judge_*), written to <run_dir>/judge",
    )
    what.add_argument(
        "--judge-validate",
        type=Path,
        metavar="HUMAN_ITEMS",
        help="compare <run_dir>/judge verdicts with human_check_items.csv: agreement, kappa",
    )
    what.add_argument(
        "--error-analysis",
        nargs="*",
        type=Path,
        metavar="STORIES",
        help="pick the worst stories per failure type from the run folder's scores.csv and "
        "per-item files into error_analysis.csv (story files add the text)",
    )
    p.add_argument(
        "--with-human",
        action="store_true",
        help='also score the reference stories as the human baseline (model="human")',
    )
    p.add_argument(
        "--ignore-threshold-mismatch",
        action="store_true",
        help="quick local tests only: score GROOViST and the object check even if their "
        "settings differ from the calibration (loud warning)",
    )
    args = p.parse_args(argv)
    if args.stories is None and (args.with_human or args.ignore_threshold_mismatch):
        p.error("--with-human and --ignore-threshold-mismatch go with --stories")
    return _run(args, "eval", _eval)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(prepare_main())
