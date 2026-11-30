"""RoViST-C pairing, batching and wiring with a fake model: no downloads."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from p13.common.config import ConfigError, load_config
from p13.common.jsonl import write_jsonl
from p13.common.schema import GeneratedStory, StoryRecord
from p13.eval import rovist_c as rc
from p13.eval.metrics import evaluate


class FakeBackend:
    device = "cpu"

    def __init__(self, probs=None):
        self.probs = probs or {}
        self.batches = []

    def coherent_probs(self, pairs):
        self.batches.append(list(pairs))
        return [self.probs.get(p, 0.5) for p in pairs]


def test_sentence_pairs_are_consecutive_sentences():
    assert rc.sentence_pairs('We left. "Stop!" She ran? Done.') == [
        ("We left.", '"Stop!"'),
        ('"Stop!"', "She ran?"),
        ("She ran?", "Done."),
    ]
    assert rc.sentence_pairs("Only one sentence.") == []


def test_story_score_is_mean_pair_probability_and_repeats_count_zero():
    backend = FakeBackend({("A b.", "C d."): 0.9})
    scores = rc.story_scores(["A b. C d. C d. E f.", "Only one."], backend, batch_size=8)
    assert scores[0] == pytest.approx((0.9 + 0.0 + 0.5) / 3)
    assert np.isnan(scores[1])
    assert backend.batches == [[("A b.", "C d."), ("C d.", "E f.")]]


def test_pairs_of_all_stories_are_batched_in_order():
    backend = FakeBackend({("S1.", "S2."): 0.1, ("T3.", "T4."): 0.7})
    scores = rc.story_scores(["S1. S2. S3.", "T1. T2. T3. T4."], backend, batch_size=2)
    assert [len(b) for b in backend.batches] == [2, 2, 1]
    assert scores == pytest.approx([(0.1 + 0.5) / 2, (0.5 + 0.5 + 0.7) / 3])


def _setup(tmp_path, story_dict, generated_dict, monkeypatch, stories):
    write_jsonl(
        tmp_path / "processed" / "vist_val.jsonl",
        [StoryRecord.model_validate({**story_dict, "id": i}) for i in stories],
    )
    write_jsonl(
        tmp_path / "gens.jsonl",
        [
            GeneratedStory.model_validate({**generated_dict, "id": i, "story": text})
            for i, text in stories.items()
        ],
    )
    backend = FakeBackend()
    monkeypatch.setattr(rc, "load_backend", lambda cfg: backend)
    cfg = load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={tmp_path / 'processed'}",
            f"output.dir={tmp_path / 'outputs'}",
            "eval.metrics=[rovist_c]",
        ],
    )
    return cfg, tmp_path / "gens.jsonl"


def test_evaluate_writes_rovist_c_and_leaves_one_sentence_stories_empty(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    cfg, gens = _setup(
        tmp_path, story_dict, generated_dict, monkeypatch, {"s1": "A b. C d.", "s2": "One."}
    )
    with evaluate(cfg, [gens]).open(encoding="utf-8", newline="") as f:
        rows = {r["id"]: r["rovist_c"] for r in csv.DictReader(f)}
    assert float(rows["s1"]) == pytest.approx(0.5)
    assert rows["s2"] == ""


def test_missing_weights_point_to_the_download_script(tmp_path):
    cfg = load_config(
        "configs/e0_zeroshot.yaml", [f"eval.rovist_c_weights={tmp_path / 'none.safetensors'}"]
    )
    with pytest.raises(FileNotFoundError, match="download_rovist_c"):
        rc.load_backend(cfg)


def test_batch_size_must_be_positive():
    with pytest.raises(ConfigError, match="rovist_c_batch_size"):
        load_config("configs/e0_zeroshot.yaml", ["eval.rovist_c_batch_size=0"])
