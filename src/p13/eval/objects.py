"""Object hallucination, CHAIR-style: concrete nouns of the story that OWLv2 doesn't find.

1. Objects: spaCy nouns (``NOUN``) of the lower-cased story, as lemmas, distinct per story,
   whose Brysbaert concreteness (the word, else its lemma) is at least
   ``eval.obj_min_concreteness``. Abstract or unrated nouns can't be detected and are left out.
2. Each object becomes an OWLv2 text query (``eval.obj_query_template``, by default the bare
   noun, which reads right for mass nouns and plurals too: "sand", "people") on every image of
   the sequence, shrunk to ``data.max_image_side``. Its score = the best box probability over
   all boxes of all images.
3. Found if the score reaches ``eval.obj_threshold[dataset].threshold``. The threshold is
   calibrated on the human stories of ``eval.calibration_subset``: the score that
   ``eval.obj_calibration_recall`` of their objects reach.

Stories in ``eval.obj_skip_ids`` (VIST stories whose photos are all Flickr's "This photo is
no longer available" page) are left out of calibration and get no object check: an empty
``halluc_obj_share``, and ``halluc_any`` from names, places and dates only.

Every object of every checked story is written to ``<run_dir>/halluc_objects.jsonl``.
"""

from __future__ import annotations

import functools
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from p13.common.config import ExperimentConfig
from p13.common.schema import GeneratedStory, StoryRecord
from p13.eval import groovist as gv
from p13.eval import hallucination as hl

log = logging.getLogger(__name__)

OBJECTS_FILE = "halluc_objects.jsonl"
CALIBRATION_FILE = "obj_threshold.json"
CHECKED_SETTINGS = {
    "region_model": "eval.region_model",
    "max_image_side": "data.max_image_side",
    "spacy_model": "eval.spacy_model",
    "dtype": "eval.dtype",
    "min_concreteness": "eval.obj_min_concreteness",
    "query_template": "eval.obj_query_template",
}

Scores = dict[Any, float]


@dataclass(frozen=True)
class Obj:
    noun: str
    concreteness: float


@dataclass(frozen=True)
class Detection:
    share: Scores
    count: Scores
    missing: Scores


class Detector(Protocol):
    device: str

    def scores(self, image_path: str, queries: list[str]) -> list[float]: ...


def story_objects(
    story: str, backend: hl.NerBackend, lexicon: dict[str, float], min_concreteness: float
) -> list[Obj]:
    """Distinct concrete nouns of the lower-cased story, as lemmas, in order of first use."""
    seen: set[str] = set()
    out = []
    for word, pos, lemma in backend.parse(story.lower()).tokens:
        if pos != "NOUN" or lemma in seen:
            continue
        rating = lexicon.get(word, lexicon.get(lemma))
        if rating is None or rating < min_concreteness:
            continue
        seen.add(lemma)
        out.append(Obj(lemma, rating))
    return out


def best_scores(
    objects: list[Obj], images: list[str], detector: Detector, template: str
) -> list[float]:
    """Each object's best detection score over every image of the sequence."""
    if not objects:
        return []
    queries = [template.format(o.noun) for o in objects]
    per_image = [detector.scores(path, queries) for path in images]
    return [max(column) for column in zip(*per_image, strict=True)]


def n_objects_scores(gens: list[GeneratedStory], cfg: ExperimentConfig) -> Scores:
    """``n_objects`` per story. Needs no images or threshold."""
    backend = hl.load_ner_backend(cfg.eval.spacy_model)
    lexicon = gv.load_lexicon(cfg.eval.concreteness_file)
    minimum = cfg.eval.obj_min_concreteness
    return {g.key: float(len(story_objects(g.story, backend, lexicon, minimum))) for g in gens}


_last: tuple[list[GeneratedStory], ExperimentConfig, Detection] | None = None


def detection(
    gens: list[GeneratedStory], refs: dict[Any, StoryRecord], cfg: ExperimentConfig
) -> Detection:
    """Object check of a group, run once per group within one ``evaluate`` run, so
    ``halluc_obj_share`` and ``halluc_any`` share it and the object file gets each row once."""
    global _last
    if _last is None or _last[0] is not gens or _last[1] is not cfg:
        _last = (gens, cfg, _detect_group(gens, refs, cfg))
    return _last[2]


def _detect_group(
    gens: list[GeneratedStory], refs: dict[Any, StoryRecord], cfg: ExperimentConfig
) -> Detection:
    datasets = sorted({g.dataset for g in gens})
    missing_thresholds = [d for d in datasets if d not in cfg.eval.obj_threshold]
    if missing_thresholds:
        raise ValueError(
            f"the object check needs eval.obj_threshold for {missing_thresholds}: run "
            "p13-eval --calibrate-objects and paste the line it prints into the config"
        )
    gv.check_calibration_overlap(gens, cfg)
    check_mismatches(
        {d: settings_mismatches(cfg, d) for d in datasets}, cfg.eval.ignore_threshold_mismatch
    )
    detector = load_detector(cfg)
    backend = hl.load_ner_backend(cfg.eval.spacy_model)
    lexicon = gv.load_lexicon(cfg.eval.concreteness_file)
    template = cfg.eval.obj_query_template
    result = Detection(share={}, count={}, missing={})
    rows: list[dict[str, Any]] = []
    skipped = []
    for g in gens:
        threshold = cfg.eval.obj_threshold[g.dataset].threshold
        objects = story_objects(g.story, backend, lexicon, cfg.eval.obj_min_concreteness)
        if g.id in cfg.eval.obj_skip_ids.get(g.dataset, []):
            skipped.append(f"{g.dataset} {g.id}")
            result.count[g.key] = float(len(objects))
            result.missing[g.key] = 0.0
            continue
        scores = best_scores(objects, refs[g.key].images, detector, template)
        found = [s >= threshold for s in scores]
        result.count[g.key] = float(len(objects))
        result.missing[g.key] = float(found.count(False))
        if objects:
            result.share[g.key] = found.count(False) / len(objects)
        rows.extend(
            {
                "dataset": g.dataset,
                "split": g.split,
                "id": g.id,
                "model": g.model,
                "adapter": g.adapter,
                "prompt_id": g.prompt_id,
                "noun": o.noun,
                "concreteness": o.concreteness,
                "score": s,
                "found": f,
            }
            for o, s, f in zip(objects, scores, found, strict=True)
        )
    if skipped:
        log.warning(
            "object check skipped for %d stories in eval.obj_skip_ids: %s",
            len(skipped),
            ", ".join(skipped),
        )
    path = cfg.run_dir / OBJECTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return result


def current_settings(cfg: ExperimentConfig) -> dict[str, Any]:
    out = {}
    for name, key in CHECKED_SETTINGS.items():
        section, attr = key.split(".")
        out[name] = getattr(getattr(cfg, section), attr)
    return out


def settings_mismatches(cfg: ExperimentConfig, dataset: str) -> list[str]:
    """Settings that differ between the threshold's calibration and this run."""
    calibrated = cfg.eval.obj_threshold[dataset]
    return [
        f"{name}: the threshold was calibrated with {getattr(calibrated, name)!r}, "
        f"this run has {CHECKED_SETTINGS[name]}={value!r}"
        for name, value in current_settings(cfg).items()
        if getattr(calibrated, name) != value
    ]


def check_mismatches(mismatches: dict[str, list[str]], ignore: bool) -> None:
    lines = [f"{d} {m}" for d, ms in mismatches.items() for m in ms]
    if not lines:
        return
    if not ignore:
        raise ValueError(
            "object check settings differ from the ones eval.obj_threshold was calibrated "
            "with:\n  " + "\n  ".join(lines) + "\nrecalibrate with p13-eval --calibrate-objects, "
            "or pass --ignore-threshold-mismatch for a quick local test"
        )
    banner = "!" * 72
    log.warning(
        "%s\nIGNORING OBJECT THRESHOLD MISMATCH (--ignore-threshold-mismatch): these scores "
        "are not comparable with properly calibrated runs\n  %s\n%s",
        banner,
        "\n  ".join(lines),
        banner,
    )


def calibrate(cfg: ExperimentConfig) -> Path:
    """Fix ``eval.obj_threshold`` per dataset on the human stories of its calibration set.

    Threshold = the score that ``eval.obj_calibration_recall`` of the objects people mention
    reach on their own images. Check: the same objects on the images of an unrelated story
    (as for GROOViST: no shared image, for VWP no shared movie) should be found far less
    often. Stories in ``eval.obj_skip_ids`` are left out. Writes
    ``<run_dir>/obj_threshold.json`` and logs the line to put in the config.
    """
    refs = {
        dataset: [
            r
            for r in gv.calibration_references(cfg, dataset)
            if r.id not in cfg.eval.obj_skip_ids.get(dataset, [])
        ]
        for dataset in cfg.data.datasets
    }
    detector = load_detector(cfg)
    backend = hl.load_ner_backend(cfg.eval.spacy_model)
    lexicon = gv.load_lexicon(cfg.eval.concreteness_file)
    settings = {**current_settings(cfg), "device": detector.device}
    report = {
        dataset: {
            **calibrate_dataset(
                refs[dataset],
                detector,
                backend,
                lexicon,
                cfg.eval.obj_min_concreteness,
                cfg.eval.obj_query_template,
                cfg.eval.obj_calibration_recall,
            ),
            "calibration_subset": cfg.eval.calibration_subset[dataset],
            "skipped_ids": cfg.eval.obj_skip_ids.get(dataset, []),
            "settings": settings,
        }
        for dataset in cfg.data.datasets
    }
    out = cfg.run_dir / CALIBRATION_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for dataset, r in report.items():
        log.info(
            "objects %s on %s: threshold=%.4f from %d objects in %d stories; found on own "
            "images %.0f%%, on other images %.0f%%",
            dataset,
            r["calibration_subset"],
            r["threshold"],
            r["n_objects"],
            r["n_stories"],
            100 * r["own_found_share"],
            100 * r["other_found_share"],
        )
    log.info("put in the config: eval.obj_threshold: %s", threshold_line(report))
    log.info("wrote %s", out)
    return out


def threshold_line(report: dict[str, dict[str, Any]]) -> str:
    """The ``eval.obj_threshold`` value as one line of JSON (valid YAML), ready to paste."""
    return json.dumps(
        {d: {"threshold": r["threshold"], **r["settings"]} for d, r in report.items()}
    )


def calibrate_dataset(
    refs: list[StoryRecord],
    detector: Detector,
    backend: hl.NerBackend,
    lexicon: dict[str, float],
    min_concreteness: float,
    template: str,
    recall: float,
) -> dict[str, Any]:
    refs = sorted(refs, key=lambda r: r.id)
    sources = [gv.distractor_sources(r) for r in refs]
    own: list[float] = []
    other: list[float] = []
    for i, ref in enumerate(refs):
        objects = story_objects(ref.story, backend, lexicon, min_concreteness)
        own.extend(best_scores(objects, ref.images, detector, template))
        unrelated = gv.partner(refs, sources, i)
        if unrelated is not None:
            other.extend(best_scores(objects, unrelated.images, detector, template))
    if not own:
        raise ValueError(f"no objects in {len(refs)} reference stories: cannot fix the threshold")
    threshold = recall_threshold(own, recall)
    return {
        "threshold": threshold,
        "recall": recall,
        "n_stories": len(refs),
        "n_objects": len(own),
        "own_found_share": _share_at_least(own, threshold),
        "other_found_share": _share_at_least(other, threshold),
    }


def recall_threshold(scores: list[float], recall: float) -> float:
    """The highest threshold that at least ``recall`` of the scores reach."""
    needed = math.ceil(round(recall * len(scores), 9))
    return float(sorted(scores, reverse=True)[needed - 1])


def _share_at_least(values: list[float], threshold: float) -> float:
    return sum(v >= threshold for v in values) / len(values) if values else math.nan


def load_detector(cfg: ExperimentConfig) -> Detector:
    e = cfg.eval
    return _load_detector(
        e.region_model, cfg.data.max_image_side, gv.resolve_device(e.device), e.dtype
    )


@functools.lru_cache(maxsize=1)
def _load_detector(region_model: str, max_image_side: int, device: str, dtype: str) -> Detector:
    return _OwlDetector(region_model, max_image_side, device, dtype)


class _OwlDetector:
    def __init__(self, region_model: str, max_image_side: int, device: str, dtype: str) -> None:
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        log.info("objects: loading %s on %s in %s", region_model, device, dtype)
        self._torch = torch
        self.device = device
        self._dtype = getattr(torch, dtype)
        self._side = max_image_side
        self._owl = (
            Owlv2ForObjectDetection.from_pretrained(region_model, dtype=self._dtype)
            .to(device)
            .eval()
        )
        self._proc = Owlv2Processor.from_pretrained(region_model)
        self._cache: dict[tuple[str, str], float] = {}

    def scores(self, image_path: str, queries: list[str]) -> list[float]:
        todo = [q for q in dict.fromkeys(queries) if (image_path, q) not in self._cache]
        if todo:
            from PIL import Image

            with Image.open(image_path) as im:
                image = gv.shrink(im.convert("RGB"), self._side)
            inputs = self._proc(text=[todo], images=image, truncation=True, return_tensors="pt")
            with self._torch.no_grad():
                out = self._owl(
                    **{
                        k: v.to(self.device, self._dtype)
                        if v.is_floating_point()
                        else v.to(self.device)
                        for k, v in inputs.items()
                    }
                )
            best = out.logits[0].float().sigmoid().max(dim=0).values.cpu().tolist()
            for query, score in zip(todo, best, strict=True):
                self._cache[(image_path, query)] = score
        return [self._cache[(image_path, q)] for q in queries]
