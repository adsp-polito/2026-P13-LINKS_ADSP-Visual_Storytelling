"""Object check and halluc_any with a fake spaCy backend and a fake detector: no models."""

from __future__ import annotations

import csv
import json
import logging

import pytest

from p13.common.config import ConfigError, ExperimentConfig, load_config
from p13.common.jsonl import write_jsonl
from p13.common.schema import GeneratedStory, StoryRecord
from p13.eval import groovist as gv
from p13.eval import hallucination as hl
from p13.eval import objects
from p13.eval.hallucination import Parsed
from p13.eval.metrics import RUN_SIDE_FILES, evaluate
from p13.eval.objects import Obj, best_scores, story_objects

DEFAULT_EVAL = ExperimentConfig().eval
LEXICON = {"dog": 4.9, "cake": 4.8, "ball": 4.9, "fun": 1.5, "beach": 4.7}
THRESHOLD = 0.3


class FakeNlp:
    def __init__(self, pos=None):
        self.pos = pos or {}

    def parse(self, text):
        words = text.replace(".", " .").split()
        return Parsed(
            tokens=[(w, self.pos.get(w, "NOUN"), w.removesuffix("s")) for w in words],
            ents=[],
        )


class FakeDetector:
    device = "cpu"

    def __init__(self, found=None):
        self.found = found or {}
        self.calls = []

    def scores(self, image_path, queries):
        self.calls.append((image_path, tuple(queries)))
        return [self.found.get((image_path, q), 0.0) for q in queries]


def _entry(threshold=THRESHOLD, **changes):
    fields = {
        "threshold": threshold,
        "region_model": DEFAULT_EVAL.region_model,
        "max_image_side": 448,
        "spacy_model": DEFAULT_EVAL.spacy_model,
        "dtype": DEFAULT_EVAL.dtype,
        "min_concreteness": DEFAULT_EVAL.obj_min_concreteness,
        "query_template": DEFAULT_EVAL.obj_query_template,
        "device": "cuda",
        **changes,
    }
    return json.dumps({"vist": fields})


def test_story_objects_are_distinct_concrete_noun_lemmas():
    nlp = FakeNlp(pos={"ran": "VERB", "the": "DET", "a": "DET", "maria": "PROPN"})
    story = "The Dogs ran. A dog had fun with maria and a cake and a Zebra."
    assert story_objects(story, nlp, LEXICON, 4.0) == [Obj("dog", 4.9), Obj("cake", 4.8)]


def test_story_objects_use_the_word_rating_else_the_lemma():
    assert story_objects("balls", FakeNlp(), {"balls": 4.2, "ball": 1.0}, 4.0) == [Obj("ball", 4.2)]
    assert story_objects("balls", FakeNlp(), {"ball": 4.9}, 4.0) == [Obj("ball", 4.9)]


def test_best_scores_take_the_max_over_all_images():
    detector = FakeDetector(
        {("a.jpg", "a photo of a dog"): 0.2, ("b.jpg", "a photo of a dog"): 0.7}
    )
    found = best_scores(
        [Obj("dog", 5.0), Obj("cake", 5.0)], ["a.jpg", "b.jpg"], detector, "a photo of a {}"
    )
    assert found == [0.7, 0.0]


def test_best_scores_skip_the_detector_without_objects():
    detector = FakeDetector()
    assert best_scores([], ["a.jpg"], detector, "{}") == []
    assert detector.calls == []


def _setup(tmp_path, story_dict, generated_dict, monkeypatch, stories, metric_names, found=None):
    write_jsonl(
        tmp_path / "processed" / "vist_val.jsonl",
        [
            StoryRecord.model_validate({**story_dict, "id": i})
            for i in dict.fromkeys([*stories, "c1"])
        ],
    )
    write_jsonl(
        tmp_path / "gens.jsonl",
        [
            GeneratedStory.model_validate({**generated_dict, "id": i, "story": text})
            for i, text in stories.items()
        ],
    )
    splits = tmp_path / "splits"
    splits.mkdir(exist_ok=True)
    (splits / "vist_val_cal.txt").write_text("c1\n", encoding="utf-8")
    detector = FakeDetector(found)
    nlp = FakeNlp(pos={"ran": "VERB", "a": "DET", "the": "DET", "maria": "PROPN"})
    monkeypatch.setattr(objects, "load_detector", lambda cfg: detector)
    monkeypatch.setattr(hl, "load_ner_backend", lambda name: nlp)
    monkeypatch.setattr(hl, "load_name_lists", lambda a, b: {"maria": "name_list"})
    monkeypatch.setattr(gv, "load_lexicon", lambda path: LEXICON)
    cfg = load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={tmp_path / 'processed'}",
            f"output.dir={tmp_path / 'outputs'}",
            f"data.splits_dir={splits}",
            "eval.calibration_subset={vist: vist_val_cal}",
            f"eval.metrics=[{metric_names}]",
            f"eval.obj_threshold={_entry()}",
        ],
    )
    return cfg, tmp_path / "gens.jsonl", detector


def _rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def _object_rows(cfg):
    path = cfg.run_dir / objects.OBJECTS_FILE
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_evaluate_scores_objects_and_halluc_any(tmp_path, story_dict, generated_dict, monkeypatch):
    image = story_dict["images"][1]
    stories = {
        "s1": "A dog ran with a cake.",
        "s2": "A dog ran.",
        "s3": "Maria ran.",
        "s4": "It was fun.",
    }
    cfg, gens, _ = _setup(
        tmp_path,
        story_dict,
        generated_dict,
        monkeypatch,
        stories,
        "halluc_ner,halluc_obj_share,n_objects,halluc_any",
        found={(image, "dog"): 0.9, (image, "cake"): 0.1},
    )
    rows = _rows(evaluate(cfg, [gens]))
    assert rows["s1"]["halluc_obj_share"] == "0.5"
    assert rows["s1"]["n_objects"] == "2.0"
    assert rows["s1"]["halluc_any"] == "1.0"
    assert rows["s2"]["halluc_obj_share"] == "0.0"
    assert rows["s2"]["halluc_any"] == "0.0"
    assert rows["s3"]["halluc_obj_share"] == ""
    assert rows["s3"]["halluc_any"] == "1.0"
    assert rows["s4"]["halluc_obj_share"] == ""
    assert rows["s4"]["n_objects"] == "0.0"
    assert rows["s4"]["halluc_any"] == "0.0"
    assert [(r["id"], r["noun"], r["found"]) for r in _object_rows(cfg)] == [
        ("s1", "dog", True),
        ("s1", "cake", False),
        ("s2", "dog", True),
    ]


def test_object_check_runs_once_for_share_and_halluc_any(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    stories = {"s1": "A dog ran.", "s2": "A cake."}
    cfg, gens, detector = _setup(
        tmp_path,
        story_dict,
        generated_dict,
        monkeypatch,
        stories,
        "halluc_obj_share,n_objects,halluc_any",
    )
    evaluate(cfg, [gens])
    assert len(detector.calls) == 2 * len(story_dict["images"])
    assert len(_object_rows(cfg)) == 2
    evaluate(cfg, [gens])
    assert len(_object_rows(cfg)) == 2


def test_n_objects_alone_needs_no_detector_or_threshold(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    cfg, gens, detector = _setup(
        tmp_path, story_dict, generated_dict, monkeypatch, {"s1": "A dog."}, "n_objects"
    )
    cfg.eval.obj_threshold = {}
    assert _rows(evaluate(cfg, [gens]))["s1"]["n_objects"] == "1.0"
    assert detector.calls == []


def test_object_check_needs_a_threshold(tmp_path, story_dict, generated_dict, monkeypatch):
    cfg, gens, _ = _setup(
        tmp_path,
        story_dict,
        generated_dict,
        monkeypatch,
        {"s1": "A dog."},
        "halluc_obj_share,n_objects",
    )
    cfg.eval.obj_threshold = {}
    with pytest.raises(ValueError, match="--calibrate-objects"):
        evaluate(cfg, [gens])


def test_object_check_stops_on_a_settings_mismatch_unless_ignored(
    tmp_path, story_dict, generated_dict, monkeypatch, caplog
):
    cfg, gens, _ = _setup(
        tmp_path, story_dict, generated_dict, monkeypatch, {"s1": "A dog."}, "halluc_any"
    )
    cfg.eval.obj_min_concreteness = 3.0
    with pytest.raises(ValueError, match="min_concreteness"):
        evaluate(cfg, [gens])
    cfg.eval.ignore_threshold_mismatch = True
    with caplog.at_level(logging.WARNING):
        evaluate(cfg, [gens])
    assert "IGNORING OBJECT THRESHOLD MISMATCH" in caplog.text


def test_object_check_refuses_stories_mixed_with_the_calibration_list(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    stories = {"s1": "A dog.", "c1": "A dog."}
    cfg, gens, _ = _setup(
        tmp_path, story_dict, generated_dict, monkeypatch, stories, "halluc_obj_share,n_objects"
    )
    with pytest.raises(ValueError, match="calibration"):
        evaluate(cfg, [gens])


def test_object_check_skips_stories_without_photos(
    tmp_path, story_dict, generated_dict, monkeypatch, caplog
):
    image = story_dict["images"][1]
    stories = {"s1": "A dog ran with a cake.", "s2": "Maria had a cake."}
    cfg, gens, detector = _setup(
        tmp_path,
        story_dict,
        generated_dict,
        monkeypatch,
        stories,
        "halluc_obj_share,n_objects,halluc_any",
        found={(image, "dog"): 0.9},
    )
    cfg.eval.obj_skip_ids = {"vist": ["s1", "s2"]}
    with caplog.at_level(logging.WARNING):
        rows = _rows(evaluate(cfg, [gens]))
    assert "skipped for 2 stories" in caplog.text
    assert detector.calls == []
    assert rows["s1"]["halluc_obj_share"] == ""
    assert rows["s1"]["n_objects"] == "2.0"
    assert rows["s1"]["halluc_any"] == "0.0"
    assert rows["s2"]["halluc_any"] == "1.0"
    assert _object_rows(cfg) == []


def test_calibration_leaves_out_skipped_stories(tmp_path, story_dict, monkeypatch):
    seen = []
    monkeypatch.setattr(
        gv,
        "calibration_references",
        lambda cfg, d: [StoryRecord.model_validate({**story_dict, "id": i}) for i in ("c1", "c2")],
    )
    monkeypatch.setattr(objects, "load_detector", lambda cfg: FakeDetector())
    monkeypatch.setattr(hl, "load_ner_backend", lambda name: FakeNlp())
    monkeypatch.setattr(gv, "load_lexicon", lambda path: LEXICON)

    def fake_calibrate_dataset(refs, *args):
        seen.extend(r.id for r in refs)
        return {
            "threshold": 0.3,
            "n_stories": 1,
            "n_objects": 1,
            "own_found_share": 1.0,
            "other_found_share": 0.0,
        }

    monkeypatch.setattr(objects, "calibrate_dataset", fake_calibrate_dataset)
    cfg = load_config(
        "configs/e0_zeroshot.yaml",
        [f"output.dir={tmp_path}", "data.datasets=[vist]", "eval.obj_skip_ids={vist: [c2]}"],
    )
    report = json.loads(objects.calibrate(cfg).read_text(encoding="utf-8"))
    assert seen == ["c1"]
    assert report["vist"]["skipped_ids"] == ["c2"]


def test_object_file_is_a_run_side_file():
    assert objects.OBJECTS_FILE in RUN_SIDE_FILES


def test_calibrate_dataset_threshold_reaches_the_recall_and_checks_other_images(story_dict):
    texts = ["a dog.", "a cake.", "a ball.", "a beach."]
    refs = [
        StoryRecord.model_validate(
            {**story_dict, "id": f"r{i}", "story": text, "images": [f"{i}{x}.jpg" for x in "abc"]}
        )
        for i, text in enumerate(texts)
    ]
    own = {"dog": 0.9, "cake": 0.8, "ball": 0.4, "beach": 0.2}
    found = {(f"{i}a.jpg", f"a photo of a {n}"): s for i, (n, s) in enumerate(own.items())}
    found[("1b.jpg", "a photo of a dog")] = 0.85
    nlp = FakeNlp(pos={"a": "DET"})
    report = objects.calibrate_dataset(
        refs, FakeDetector(found), nlp, LEXICON, 4.0, "a photo of a {}", 0.75
    )
    assert report["threshold"] == 0.4
    assert report["own_found_share"] == 0.75
    assert report["other_found_share"] == 0.25
    assert report["n_objects"] == 4


@pytest.mark.parametrize(
    ("recall", "expected"), [(1.0, 0.2), (0.75, 0.4), (0.7, 0.4), (0.5, 0.8), (0.1, 0.9)]
)
def test_recall_threshold_is_the_highest_that_enough_scores_reach(recall, expected):
    assert objects.recall_threshold([0.4, 0.9, 0.2, 0.8], recall) == expected


def test_threshold_line_loads_back_into_the_config():
    settings = {
        "region_model": DEFAULT_EVAL.region_model,
        "max_image_side": 448,
        "spacy_model": DEFAULT_EVAL.spacy_model,
        "dtype": "float32",
        "min_concreteness": 4.0,
        "query_template": "a photo of a {}",
        "device": "cuda",
    }
    line = objects.threshold_line({"vist": {"threshold": 0.25, "settings": settings}})
    cfg = load_config("configs/e0_zeroshot.yaml", [f"eval.obj_threshold={line}"])
    assert cfg.eval.obj_threshold["vist"].threshold == 0.25
    assert cfg.eval.obj_threshold["vist"].query_template == "a photo of a {}"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("eval.obj_query_template=a photo", "obj_query_template"),
        ("eval.obj_calibration_recall=0", "obj_calibration_recall"),
        ("eval.obj_skip_ids={nope: [x]}", "unknown dataset"),
        ('eval.obj_threshold={"vist": {"threshold": 0.3}}', "missing key"),
        ("eval.obj_threshold=" + _entry().replace('"vist"', '"nope"'), "unknown dataset"),
    ],
)
def test_config_rejects_bad_object_settings(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config("configs/e0_zeroshot.yaml", [override])


@pytest.fixture
def clean_model_caches():
    caches = (gv.load_owl, gv._load_backend, objects._load_detector)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


def test_groovist_and_the_object_check_share_one_owlv2(monkeypatch, clean_model_caches):
    import sys
    import types

    loads = []

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    class FakeOwl:
        @staticmethod
        def from_pretrained(name, dtype=None):
            loads.append((name, dtype))
            return FakeModel()

    class FakePretrained:
        @staticmethod
        def from_pretrained(name, dtype=None):
            return FakeModel()

    fake_transformers = types.SimpleNamespace(
        Owlv2ForObjectDetection=FakeOwl,
        Owlv2Processor=FakePretrained,
        CLIPModel=FakePretrained,
        CLIPProcessor=FakePretrained,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float32="f32"))
    monkeypatch.setitem(sys.modules, "spacy", types.SimpleNamespace(load=lambda name: None))
    cfg = load_config("configs/e0_zeroshot.yaml", ["eval.device=cpu", "eval.dtype=float32"])
    detector = objects.load_detector(cfg)
    backend = gv.load_backend(cfg)
    assert loads == [(cfg.eval.region_model, "f32")]
    assert detector._owl is backend._owl
    assert detector._proc is backend._owl_proc
