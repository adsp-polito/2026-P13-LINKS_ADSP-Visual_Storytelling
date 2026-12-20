"""report.py: group values, paired differences and the decision rule, on made-up scores."""

from __future__ import annotations

import csv
import logging

import numpy as np
import pytest

from p13 import cli
from p13.common.config import load_config
from p13.common.subset import groups_path, write_groups
from p13.eval import report
from p13.eval.metrics import GROUP_COLUMNS, ID_COLUMNS

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ZS = (MODEL, "", "P1")
FT = (MODEL, "adapters/e1", "P1")
HUMAN = ("human", "", "reference")


def _cfg(tmp_path, *overrides):
    return load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={tmp_path / 'processed'}",
            f"output.dir={tmp_path / 'outputs'}",
            "eval.bootstrap_samples=200",
            *overrides,
        ],
    )


def _write_scores(path, rows, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*ID_COLUMNS, *metrics])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(system, story_id, dataset="vist", split="val", **scores):
    model, adapter, prompt_id = system
    return {
        "dataset": dataset,
        "split": split,
        "id": story_id,
        "model": model,
        "adapter": adapter,
        "prompt_id": prompt_id,
        **scores,
    }


def _read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pick(rows, **where):
    found = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(found) == 1, (where, len(found))
    return found[0]


def test_constant_difference_has_a_zero_width_interval():
    a = np.array([0.1, 0.5, 0.9, 0.3])
    diff, low, high = report.paired_bootstrap_ci(a, a + 0.1, n=200)
    assert (diff, low, high) == pytest.approx((0.1, 0.1, 0.1))


def test_bootstrap_is_seeded_and_covers_the_mean_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, 300)
    b = a + rng.normal(0.5, 1.0, 300)
    first = report.paired_bootstrap_ci(a, b, n=500, seed=42)
    assert first == report.paired_bootstrap_ci(a, b, n=500, seed=42)
    assert first != report.paired_bootstrap_ci(a, b, n=500, seed=7)
    diff, low, high = first
    assert diff == pytest.approx(float(np.mean(b - a)))
    assert low < diff < high
    assert low > 0.2 and high < 0.8
    wide = report.paired_bootstrap_ci(a, b, n=500, level=0.99)
    assert wide[1] < low and wide[2] > high


def test_paired_scores_must_match():
    with pytest.raises(ValueError, match="one length"):
        report.paired_bootstrap_ci(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="no paired scores"):
        report.paired_bootstrap_ci(np.zeros(0), np.zeros(0))
    with pytest.raises(ValueError, match="cluster names"):
        report.paired_bootstrap_ci(np.zeros(3), np.ones(3), clusters=["a", "b"])


def test_whole_clusters_are_resampled():
    values = np.repeat(np.arange(10.0), 10)
    zeros = np.zeros_like(values)
    clusters = [f"scene{int(v)}" for v in values]
    _, low, high = report.paired_bootstrap_ci(zeros, values, n=500)
    _, c_low, c_high = report.paired_bootstrap_ci(zeros, values, n=500, clusters=clusters)
    assert c_high - c_low > 2 * (high - low)
    one = report.paired_bootstrap_ci(zeros, values, n=50, clusters=["all"] * len(values))
    assert one == pytest.approx((4.5, 4.5, 4.5))


def test_cluster_totals_keep_first_seen_order():
    totals = report.cluster_totals(np.array([[1.0, 1.0], [2.0, 1.0], [4.0, 1.0]]), ["b", "a", "b"])
    assert totals.tolist() == [[5.0, 2.0], [2.0, 1.0]]


def test_ratio_ci_pools_instead_of_averaging_shares():
    missed = np.array([1.0, 0.0])
    mentioned = np.array([1.0, 9.0])
    value, low, high = report.ratio_ci(missed, mentioned, ["s1", "s2"], n=200)
    assert value == pytest.approx(0.1)
    assert 0.0 <= low <= value <= high <= 1.0


ZS_GAPS = {"dhm_g": 0.3, "dhm_c": -0.2, "dhm_nr": 0.05}
FT_GAPS = {"dhm_g": 0.1, "dhm_c": -0.1, "dhm_nr": 0.02}


def _norm(gaps):
    return (abs(gaps["dhm_g"]) / 2 + abs(gaps["dhm_c"]) + abs(gaps["dhm_nr"])) / 3


def _two_system_scores(tmp_path, ft_gain=0.2, ft_gaps=FT_GAPS):
    rows = []
    for k in range(20):
        story = f"s{k:02d}"
        base = 0.5 + 0.01 * k
        rows.append(
            _row(
                ZS,
                story,
                groovist_raw=base,
                rovist_c=base,
                halluc_ner_any=1,
                halluc_obj_share=0.5,
                n_objects=4,
                length=80 + k,
                **ZS_GAPS,
            )
        )
        rows.append(
            _row(
                FT,
                story,
                groovist_raw=base + ft_gain,
                rovist_c=base + 0.1,
                halluc_ner_any=0,
                halluc_obj_share=0.25,
                n_objects=4,
                length=60 + k,
                **ft_gaps,
            )
        )
        rows.append(_row(HUMAN, story, groovist_raw=base, rovist_c=0.8, length=50))
    metrics = [
        "groovist_raw",
        "rovist_c",
        "halluc_ner_any",
        "halluc_obj_share",
        "n_objects",
        "length",
        "dhm_g",
        "dhm_c",
        "dhm_nr",
    ]
    return _write_scores(_cfg(tmp_path).run_dir / "scores.csv", rows, metrics)


def test_report_writes_summary_pairs_and_decision(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    scores = _two_system_scores(tmp_path)
    with caplog.at_level(logging.WARNING):
        out = report.build_report(cfg, [scores])
    assert out == cfg.run_dir / report.SUMMARY_FILE
    assert "resampling vist val stories one by one" in caplog.text

    summary = _read(out)
    assert set(summary[0]) == set(report.SUMMARY_COLUMNS)
    row = _pick(summary, model=MODEL, adapter="", metric="groovist_raw")
    assert (row["n"], row["n_missing"]) == ("20", "0")
    assert float(row["value"]) == pytest.approx(0.595)
    assert float(row["ci_low"]) < 0.595 < float(row["ci_high"])
    human = _pick(summary, model="human", metric="halluc_ner_any")
    assert (human["n"], human["n_missing"], human["value"], human["ci_low"]) == ("0", "20", "", "")

    paired = _read(cfg.run_dir / report.PAIRED_FILE)
    assert set(paired[0]) == set(report.PAIRED_COLUMNS)
    assert {(r["a_model"], r["b_model"]) for r in paired} == {(MODEL, MODEL)}
    assert {(r["a_adapter"], r["b_adapter"]) for r in paired} == {("", "adapters/e1")}
    gain = _pick(paired, metric="groovist_raw")
    assert (gain["n_paired"], gain["a_dropped"], gain["b_dropped"]) == ("20", "0", "0")
    assert [float(gain[k]) for k in ("diff", "ci_low", "ci_high")] == pytest.approx([0.2] * 3)
    assert float(_pick(paired, metric="length")["diff"]) == pytest.approx(-20.0)

    (decision,) = _read(cfg.run_dir / report.DECISION_FILE)
    assert list(decision) == report.decision_columns()
    assert (decision["model"], decision["adapter"], decision["prompt_id"]) == FT
    assert float(decision["zs_dhm_norm"]) == pytest.approx(_norm(ZS_GAPS))
    assert float(decision["ft_dhm_norm"]) == pytest.approx(_norm(FT_GAPS))
    assert float(decision["dhm_norm_diff"]) == pytest.approx(_norm(FT_GAPS) - _norm(ZS_GAPS))
    assert float(decision["rovist_c_ci_low"]) == pytest.approx(0.1)
    assert float(decision["halluc_obj_share_diff"]) == pytest.approx(-0.25)
    assert float(decision["length_diff"]) == pytest.approx(-20.0)
    assert decision["dhm_diff"] == ""
    assert not any(column.endswith("_ok") for column in decision)
    assert decision["adapter_wins"] == "True"


@pytest.mark.parametrize(
    ("ft_gaps", "wins"),
    [
        ({"dhm_g": 0.6, "dhm_c": -0.2, "dhm_nr": 0.05}, "False"),
        (ZS_GAPS, "False"),
        ({"dhm_g": -0.29, "dhm_c": 0.2, "dhm_nr": -0.05}, "True"),
    ],
)
def test_adapter_wins_only_with_a_lower_dhm_norm(tmp_path, ft_gaps, wins):
    cfg = _cfg(tmp_path)
    report.build_report(cfg, [_two_system_scores(tmp_path, ft_gaps=ft_gaps)])
    (decision,) = _read(cfg.run_dir / report.DECISION_FILE)
    assert decision["adapter_wins"] == wins


def test_hallucination_is_reported_but_does_not_decide(tmp_path):
    cfg = _cfg(tmp_path)
    rows = []
    for k in range(20):
        story = f"s{k:02d}"
        rows.append(_row(ZS, story, halluc_ner_any=0, **ZS_GAPS))
        rows.append(_row(FT, story, halluc_ner_any=1, **FT_GAPS))
    scores = _write_scores(
        cfg.run_dir / "scores.csv", rows, ["halluc_ner_any", "dhm_g", "dhm_c", "dhm_nr"]
    )
    report.build_report(cfg, [scores])
    (decision,) = _read(cfg.run_dir / report.DECISION_FILE)
    assert float(decision["halluc_ner_any_diff"]) == pytest.approx(1.0)
    assert decision["adapter_wins"] == "True"


def test_adapter_without_a_paired_dhm_norm_gets_no_decision(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    rows = []
    for k in range(10):
        story = f"s{k:02d}"
        rows.append(_row(ZS, story, groovist_raw=1.0, rovist_c=0.5, halluc_ner_any=0))
        rows.append(_row(FT, story, groovist_raw=1.5, rovist_c=0.9, halluc_ner_any=0))
    scores = _write_scores(
        cfg.run_dir / "scores.csv", rows, ["groovist_raw", "rovist_c", "halluc_ner_any"]
    )
    with caplog.at_level(logging.WARNING):
        report.build_report(cfg, [scores])
    (decision,) = _read(cfg.run_dir / report.DECISION_FILE)
    assert float(decision["rovist_c_diff"]) == pytest.approx(0.4)
    assert (decision["zs_dhm_norm"], decision["ft_dhm_norm"]) == ("", "")
    assert decision["adapter_wins"] == ""
    assert "dhm_norm has no paired score" in caplog.text


def test_pairs_use_only_ids_scored_in_both_systems(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [
        _row(ZS, "s1", rovist_c=0.2),
        _row(ZS, "s2", rovist_c=0.4),
        _row(ZS, "s3", rovist_c=""),
        _row(ZS, "s4", rovist_c=0.9),
        _row(FT, "s1", rovist_c=0.5),
        _row(FT, "s2", rovist_c=""),
        _row(FT, "s3", rovist_c=0.7),
        _row(FT, "s4", rovist_c=1.0),
    ]
    report.build_report(cfg, [_write_scores(cfg.run_dir / "scores.csv", rows, ["rovist_c"])])
    row = _pick(_read(cfg.run_dir / report.PAIRED_FILE), metric="rovist_c")
    assert (row["n_paired"], row["a_dropped"], row["b_dropped"]) == ("2", "1", "1")
    assert float(row["a_value"]) == pytest.approx(0.55)
    assert float(row["b_value"]) == pytest.approx(0.75)
    assert float(row["diff"]) == pytest.approx(0.2)
    summary = _read(cfg.run_dir / report.SUMMARY_FILE)
    assert _pick(summary, adapter="", metric="rovist_c")["n_missing"] == "1"


def test_object_share_is_pooled_over_stories_that_have_one(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [
        _row(ZS, "s1", halluc_obj_share=1.0, n_objects=1),
        _row(ZS, "s2", halluc_obj_share=0.0, n_objects=9),
        _row(ZS, "s3", halluc_obj_share="", n_objects=30),
        _row(ZS, "s4", halluc_obj_share="", n_objects=0),
    ]
    scores = _write_scores(cfg.run_dir / "scores.csv", rows, ["halluc_obj_share", "n_objects"])
    summary = _read(report.build_report(cfg, [scores]))
    pooled = _pick(summary, metric="halluc_obj_share")
    assert (pooled["n"], pooled["n_missing"]) == ("2", "2")
    assert float(pooled["value"]) == pytest.approx(0.1)
    assert float(_pick(summary, metric="n_objects")["value"]) == pytest.approx(10.0)
    assert not (cfg.run_dir / report.DECISION_FILE).exists()


def test_object_share_needs_its_object_count(tmp_path):
    cfg = _cfg(tmp_path)
    scores = _write_scores(
        cfg.run_dir / "scores.csv", [_row(ZS, "s1", halluc_obj_share=0.5)], ["halluc_obj_share"]
    )
    with pytest.raises(ValueError, match="no positive n_objects"):
        report.build_report(cfg, [scores])


def test_prompts_are_compared_and_humans_are_not(tmp_path):
    cfg = _cfg(tmp_path)
    p2, p3 = (MODEL, "", "P2"), (MODEL, "", "P3")
    rows = [
        _row(system, story, length=length)
        for system, length in ((ZS, 80), (p2, 110), (p3, 100), (HUMAN, 50))
        for story in ("s1", "s2")
    ]
    report.build_report(cfg, [_write_scores(cfg.run_dir / "scores.csv", rows, ["length"])])
    paired = _read(cfg.run_dir / report.PAIRED_FILE)
    assert [(r["a_prompt_id"], r["b_prompt_id"], float(r["diff"])) for r in paired] == [
        ("P1", "P2", 30.0),
        ("P1", "P3", 20.0),
        ("P2", "P3", -10.0),
    ]
    assert not (cfg.run_dir / report.DECISION_FILE).exists()


def test_stale_decision_file_is_removed(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.run_dir.mkdir(parents=True)
    (cfg.run_dir / report.DECISION_FILE).write_text("old\n", encoding="utf-8")
    scores = _write_scores(cfg.run_dir / "scores.csv", [_row(ZS, "s1", length=10)], ["length"])
    report.build_report(cfg, [scores])
    assert not (cfg.run_dir / report.DECISION_FILE).exists()


def test_group_level_metrics_are_copied_without_a_ci(tmp_path):
    cfg = _cfg(tmp_path)
    scores = _write_scores(cfg.run_dir / "scores.csv", [_row(ZS, "s1", length=10)], ["length"])
    with (cfg.run_dir / "system_scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*GROUP_COLUMNS, "distinct_2"])
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "vist",
                "split": "val",
                "model": MODEL,
                "adapter": "",
                "prompt_id": "P1",
                "n_stories": 1,
                "distinct_2": 0.61,
            }
        )
    row = _pick(_read(report.build_report(cfg, [scores])), metric="distinct_2")
    assert (row["n"], float(row["value"]), row["ci_low"], row["ci_high"]) == ("1", 0.61, "", "")


def test_vwp_needs_its_group_file_and_uses_it(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [
        _row(system, story, dataset="vwp", split="train", length=length + shift)
        for system, shift in ((ZS, 0.0), (FT, 5.0))
        for story, length in (("1", 10.0), ("2", 10.0), ("3", 50.0), ("4", 50.0))
    ]
    scores = _write_scores(cfg.run_dir / "scores.csv", rows, ["length"])
    with pytest.raises(FileNotFoundError, match="vwp_train_groups"):
        report.build_report(cfg, [scores])

    path = groups_path(tmp_path / "processed", "vwp", "train")
    write_groups(path, {"1": "sceneA", "2": "sceneA", "3": "sceneB"})
    with pytest.raises(ValueError, match="no group for 1 scored story"):
        report.build_report(cfg, [scores])

    write_groups(path, {"1": "sceneA", "2": "sceneA", "3": "sceneB", "4": "sceneB"})
    summary = _read(report.build_report(cfg, [scores]))
    row = _pick(summary, adapter="", metric="length")
    assert {float(row["ci_low"]), float(row["ci_high"])} <= {10.0, 30.0, 50.0}
    assert float(row["value"]) == pytest.approx(30.0)


def test_group_file_is_read_from_the_bundle_folder(tmp_path):
    sets_dir = tmp_path / "bundle"
    cfg = _cfg(tmp_path, f"data.sets_dir={sets_dir}")
    write_groups(groups_path(sets_dir / "vwp", "vwp", "train"), {"1": "sceneA"})
    rows = [_row(ZS, "1", dataset="vwp", split="train", length=10.0)]
    summary = _read(
        report.build_report(cfg, [_write_scores(cfg.run_dir / "scores.csv", rows, ["length"])])
    )
    assert float(_pick(summary, metric="length")["value"]) == 10.0


def test_summary_keeps_datasets_apart(tmp_path):
    cfg = _cfg(tmp_path)
    write_groups(groups_path(tmp_path / "processed", "vwp", "train"), {"s1": "sceneA"})
    rows = [
        _row(ZS, "s1", length=10.0),
        _row(ZS, "s1", dataset="vwp", split="train", length=90.0),
    ]
    summary = _read(
        report.build_report(cfg, [_write_scores(cfg.run_dir / "scores.csv", rows, ["length"])])
    )
    assert float(_pick(summary, dataset="vist", metric="length")["value"]) == 10.0
    assert float(_pick(summary, dataset="vwp", metric="length")["value"]) == 90.0


def _two_dataset_scores(tmp_path, cfg):
    write_groups(groups_path(tmp_path / "processed", "vwp", "train"), {"v1": "sceneA"})
    p2 = (MODEL, "", "P2")
    rows = [
        _row(ZS, "s1", dhm=0.2, halluc_obj_share=0.5, n_objects=2),
        _row(ZS, "s2", dhm="", halluc_obj_share="", n_objects=0),
        _row(ZS, "v1", dataset="vwp", split="train", dhm=0.5, halluc_obj_share=0.25, n_objects=4),
        _row(p2, "s1", dhm=0.1, halluc_obj_share=0.0, n_objects=3),
        _row(p2, "s2", dhm=0.3, halluc_obj_share=0.0, n_objects=1),
        _row(p2, "v1", dataset="vwp", split="train", dhm=0.2, halluc_obj_share=0.5, n_objects=2),
        _row(HUMAN, "s1", dhm="", halluc_obj_share=0.0, n_objects=1),
        _row(HUMAN, "s2", dhm="", halluc_obj_share=0.0, n_objects=1),
        _row(HUMAN, "v1", dataset="vwp", split="train", dhm="", halluc_obj_share=1.0, n_objects=2),
    ]
    metrics = ["dhm", "halluc_obj_share", "n_objects"]
    return _write_scores(cfg.run_dir / "scores.csv", rows, metrics)


def test_combined_pools_the_stories_of_every_dataset(tmp_path):
    cfg = _cfg(tmp_path)
    report.build_report(cfg, [_two_dataset_scores(tmp_path, cfg)])
    combined = _read(cfg.run_dir / report.COMBINED_FILE)
    assert list(combined[0]) == list(report.COMBINED_COLUMNS)
    assert {r["datasets"] for r in combined} == {"vist/val+vwp/train"}

    zs = _pick(combined, prompt_id="P1", metric="dhm")
    assert (zs["n"], zs["n_missing"]) == ("2", "1")
    assert float(zs["value"]) == pytest.approx((0.2 + 0.5) / 2)
    p2 = _pick(combined, prompt_id="P2", metric="dhm")
    assert (p2["n"], p2["n_missing"]) == ("3", "0")
    assert float(p2["value"]) == pytest.approx((0.1 + 0.3 + 0.2) / 3)

    share = _pick(combined, prompt_id="P1", metric="halluc_obj_share")
    assert float(share["value"]) == pytest.approx((0.5 * 2 + 0.25 * 4) / (2 + 4))
    human = _pick(combined, model="human", metric="dhm")
    assert (human["n"], human["n_missing"], human["value"]) == ("0", "3", "")
    assert float(_pick(combined, model="human", metric="halluc_obj_share")["value"]) == (
        pytest.approx(2.0 / 4)
    )

    summary = _read(cfg.run_dir / report.SUMMARY_FILE)
    vist = _pick(summary, dataset="vist", prompt_id="P1", metric="dhm")
    assert float(vist["value"]) == pytest.approx(0.2)


def test_combined_is_not_written_for_one_dataset(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.run_dir.mkdir(parents=True)
    (cfg.run_dir / report.COMBINED_FILE).write_text("old\n", encoding="utf-8")
    scores = _write_scores(cfg.run_dir / "scores.csv", [_row(ZS, "s1", length=10)], ["length"])
    report.build_report(cfg, [scores])
    assert not (cfg.run_dir / report.COMBINED_FILE).exists()


def test_combined_skips_two_splits_of_one_dataset(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    rows = [_row(ZS, "s1", length=10.0), _row(ZS, "t1", split="test", length=30.0)]
    scores = _write_scores(cfg.run_dir / "scores.csv", rows, ["length"])
    with caplog.at_level(logging.WARNING):
        report.build_report(cfg, [scores])
    assert "two splits of one dataset (vist/test+vist/val)" in caplog.text
    assert not (cfg.run_dir / report.COMBINED_FILE).exists()


def test_combined_warns_when_systems_cover_different_datasets(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    write_groups(groups_path(tmp_path / "processed", "vwp", "train"), {"v1": "sceneA"})
    write_groups(groups_path(tmp_path / "processed", "aesop", "train"), {"a1": "panelsA"})
    p2 = (MODEL, "", "P2")
    rows = [
        _row(ZS, "s1", length=10.0),
        _row(ZS, "v1", dataset="vwp", split="train", length=20.0),
        _row(p2, "s1", length=10.0),
        _row(p2, "a1", dataset="aesop", split="train", length=20.0),
    ]
    scores = _write_scores(cfg.run_dir / "scores.csv", rows, ["length"])
    with caplog.at_level(logging.WARNING):
        report.build_report(cfg, [scores])
    assert "combined values come from different datasets" in caplog.text
    combined = _read(cfg.run_dir / report.COMBINED_FILE)
    assert {(r["prompt_id"], r["datasets"]) for r in combined} == {
        ("P1", "vist/val+vwp/train"),
        ("P2", "aesop/train+vist/val"),
    }


def test_dhm_norm_halves_the_grounding_gap_and_needs_all_three_gaps(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [
        _row(ZS, "s1", dhm_g=-0.4, dhm_c=0.3, dhm_nr=-0.06, dhm=0.2533),
        _row(ZS, "s2", dhm_g=2.0, dhm_c=-1.0, dhm_nr=1.0, dhm=4.0 / 3),
        _row(ZS, "s3", dhm_g=0.1, dhm_c="", dhm_nr=0.0, dhm=""),
    ]
    metrics = ["dhm_g", "dhm_c", "dhm_nr", "dhm", "length"]
    summary = _read(
        report.build_report(cfg, [_write_scores(cfg.run_dir / "scores.csv", rows, metrics)])
    )
    assert [r["metric"] for r in summary] == [*metrics[:4], "dhm_norm", "length"]
    row = _pick(summary, metric="dhm_norm")
    assert (row["n"], row["n_missing"]) == ("2", "1")
    s1 = (0.4 / 2 + 0.3 + 0.06) / 3
    assert float(row["value"]) == pytest.approx((s1 + 1.0) / 2)


def test_dhm_norm_follows_the_last_gap_without_dhm(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [_row(ZS, "s1", dhm_g=0.4, length=10, dhm_c=0.1, dhm_nr=0.0)]
    metrics = ["dhm_g", "length", "dhm_c", "dhm_nr"]
    summary = _read(
        report.build_report(cfg, [_write_scores(cfg.run_dir / "scores.csv", rows, metrics)])
    )
    assert [r["metric"] for r in summary] == [*metrics, "dhm_norm"]
    assert float(_pick(summary, metric="dhm_norm")["value"]) == pytest.approx(0.1)


def test_dhm_norm_needs_the_gap_columns(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [_row(ZS, "s1", dhm_g=0.4, dhm=0.4)]
    summary = _read(
        report.build_report(
            cfg, [_write_scores(cfg.run_dir / "scores.csv", rows, ["dhm_g", "dhm"])]
        )
    )
    assert [r["metric"] for r in summary] == ["dhm_g", "dhm"]


def test_score_files_are_joined_and_checked(tmp_path):
    cfg = _cfg(tmp_path)
    first = _write_scores(tmp_path / "a" / "scores.csv", [_row(ZS, "s1", length=10)], ["length"])
    second = _write_scores(tmp_path / "b" / "scores.csv", [_row(FT, "s1", length=30)], ["length"])
    report.build_report(cfg, [first, second])
    assert float(_read(cfg.run_dir / report.PAIRED_FILE)[0]["diff"]) == 20.0

    with pytest.raises(ValueError, match="scored twice"):
        report.build_report(cfg, [first, first])
    with pytest.raises(FileNotFoundError, match="score the stories first"):
        report.build_report(cfg, [tmp_path / "missing.csv"])
    bad = tmp_path / "bad.csv"
    bad.write_text("id,length\ns1,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        report.build_report(cfg, [bad])
    words = _write_scores(
        tmp_path / "c" / "scores.csv", [_row(ZS, "s1", length="long")], ["length"]
    )
    with pytest.raises(ValueError, match="not a number"):
        report.build_report(cfg, [words])
    empty = _write_scores(tmp_path / "d" / "scores.csv", [], ["length"])
    with pytest.raises(ValueError, match="no scored stories"):
        report.build_report(cfg, [empty])


def test_report_settings_are_checked(tmp_path):
    scores = _write_scores(tmp_path / "scores.csv", [_row(ZS, "s1", length=10)], ["length"])
    with pytest.raises(ValueError, match="ci_level"):
        report.build_report(_cfg(tmp_path, "eval.ci_level=95"), [scores])
    with pytest.raises(ValueError, match="bootstrap_samples"):
        report.build_report(_cfg(tmp_path, "eval.bootstrap_samples=0"), [scores])


def _cli_args(tmp_path):
    return [
        "--config",
        "configs/e0_zeroshot.yaml",
        "--set",
        f"data.jsonl_dir={tmp_path / 'processed'}",
        "--set",
        f"output.dir={tmp_path / 'outputs'}",
        "--set",
        "eval.bootstrap_samples=50",
    ]


def test_cli_report_reads_the_run_folder_by_default(tmp_path):
    scores = _two_system_scores(tmp_path)
    assert cli.eval_main([*_cli_args(tmp_path), "--report"]) == 0
    assert (scores.parent / report.SUMMARY_FILE).is_file()
    assert (scores.parent / report.DECISION_FILE).is_file()


def test_cli_report_takes_score_files(tmp_path):
    other = _write_scores(tmp_path / "x" / "scores.csv", [_row(ZS, "s1", length=10)], ["length"])
    assert cli.eval_main([*_cli_args(tmp_path), "--report", str(other)]) == 0
    summary = _read(_cfg(tmp_path).run_dir / report.SUMMARY_FILE)
    assert [r["metric"] for r in summary] == ["length"]


@pytest.mark.parametrize("flag", ["--with-human", "--ignore-threshold-mismatch"])
def test_cli_report_refuses_scoring_flags(tmp_path, flag, capsys):
    with pytest.raises(SystemExit) as e:
        cli.eval_main([*_cli_args(tmp_path), "--report", flag])
    assert e.value.code == 2
    assert "go with --stories" in capsys.readouterr().err
