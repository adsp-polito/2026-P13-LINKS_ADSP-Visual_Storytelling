"""Pairwise multimodal LLM judge.  **Owner: Nioosha.**

The judge sees the images of a sequence and two blinded stories (A / B, from
:func:`p13.eval.blinding.make_pairs`) and answers, for each criterion of :data:`CRITERIA`,
``A`` / ``B`` / ``tie`` / ``both_bad`` as one JSON object (:data:`JUDGE_PROMPT`). It also lists
the words of each story that are not in the images.

Backend, chosen by ``eval.judge_use_api``:

* ``false`` (default): a local Qwen3-VL (``eval.judge_model``, 4-bit if
  ``eval.judge_load_in_4bit``), loaded with :func:`p13.infer.model_loading.load_model`.
  Plan A: 32B on a big GPU; plan B: 8B in 4-bit on 16-24 GB.
* ``true``: an OpenAI-compatible ``/chat/completions`` endpoint at
  ``eval.judge_api_base_url``; the model name is ``eval.judge_model`` and the key is read
  from the environment variable named by ``eval.judge_api_key_env`` (``JUDGE_API_KEY`` in
  ``.env``). Images are sent as base64 data URLs.

**Order swap** (``eval.judge_order_swap``): every pair is judged twice with A and B swapped.
A criterion keeps its verdict only if both runs agree, otherwise it becomes ``tie``
(:func:`combine_swapped`); the share of disagreements measures position bias. An answer that
can't be read gives ``invalid`` for that criterion.

``eval.judge_n`` > 0 judges only that many pairs (split evenly over the datasets, seed
``experiment.seed``); 0 judges every pair. A judge that is the same model as one of the two
systems gets a warning (judges tend to prefer their own stories).

Outputs in ``<out_dir>`` (default ``<run_dir>/judge``):

* ``judge_verdicts.jsonl``: one row per item, written as it goes, so a stopped run continues
  where it left off (rows of another judge model or swap setting are refused).
* ``judge_summary.csv``: per criterion and system pair: wins, ties, both_bad, invalid, win
  rates, position disagreement and pairs with one story over 1.5x longer than the other.
* :func:`judge_agreement` compares the ``overall`` verdicts with the human check majorities
  (``human_check_items.csv``): agreement and Cohen's kappa in ``judge_vs_human.csv``.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from p13.common.config import ExperimentConfig
from p13.eval.blinding import (
    Pair,
    make_pairs,
    read_stories,
    system_label,
    unblind_one,
)
from p13.eval.human_check import NO_MAJORITY, image_data_url, load_records, sample_keys
from p13.eval.metrics import _write_csv

log = logging.getLogger(__name__)

Verdict = Literal["A", "B", "tie", "both_bad", "invalid"]
Backend = Callable[[Sequence[str], str], str]

CRITERIA: tuple[str, ...] = ("grounding", "coherence", "fluency", "engagement", "overall")
INVALID = "invalid"
SWAP = {"A": "B", "B": "A", "tie": "tie", "both_bad": "both_bad"}
LENGTH_RATIO = 1.5
VERDICTS_FILE = "judge_verdicts.jsonl"
SUMMARY_FILE = "judge_summary.csv"
AGREEMENT_FILE = "judge_vs_human.csv"
AGREEMENT_ITEMS_FILE = "judge_vs_human_items.csv"

JUDGE_PROMPT = """You are judging two short stories written for the image sequence above \
(__N__ images, in this order). Story A and story B are below.

Judge each criterion separately:
- grounding: the story states nothing that the images do not show. Invented names, dates, \
places or objects count against it. Plausible inferences ("they were happy", "a family day \
out") do not. Text that can be read in an image counts as shown.
- coherence: the sentences connect into one story that follows the image order.
- fluency: the text is grammatical and reads naturally.
- engagement: the story is interesting to read.
- overall: which story is better, with grounding first, then coherence, then engagement.

For each criterion answer "A", "B", "tie" (both about equally good) or "both_bad" (neither is \
acceptable). Do not prefer a story because it is longer or because of where it appears.

Story A:
__A__

Story B:
__B__

Answer with one JSON object and nothing else, in this form:
{"grounding": "A", "coherence": "B", "fluency": "tie", "engagement": "A", "overall": "A", \
"unsupported_a": "the words of story A that the images do not show, or an empty string", \
"unsupported_b": "the same for story B"}"""


def build_prompt(n_images: int, story_a: str, story_b: str) -> str:
    return (
        JUDGE_PROMPT.replace("__N__", str(n_images))
        .replace("__A__", story_a)
        .replace("__B__", story_b)
    )


def _verdict(value: object) -> str:
    text = str(value).strip().strip(".").lower().replace(" ", "_").replace("-", "_")
    return {"a": "A", "b": "B", "tie": "tie", "both_bad": "both_bad"}.get(text, INVALID)


def parse_judgement(text: str) -> dict[str, str]:
    """The judge's JSON answer as ``{criterion: verdict, "unsupported_a", "unsupported_b"}``.

    Reads the outermost ``{...}`` of ``text``. A criterion that is missing or not one of the
    four verdicts (case, spaces and a final dot ignored) is ``invalid``.
    """
    start, end = text.find("{"), text.rfind("}")
    answer: dict[str, Any] = {}
    if start != -1 and end > start:
        with contextlib.suppress(json.JSONDecodeError):
            loaded = json.loads(text[start : end + 1])
            if isinstance(loaded, dict):
                answer = loaded
    out = {c: _verdict(answer.get(c, "")) for c in CRITERIA}
    for side in ("a", "b"):
        words = answer.get(f"unsupported_{side}", "")
        out[f"unsupported_{side}"] = (
            ", ".join(map(str, words)) if isinstance(words, list) else str(words or "")
        )
    return out


def combine_swapped(first: Verdict, swapped: Verdict) -> Verdict:
    """Merge a verdict with its order-swapped twin (``swapped`` is in the swapped frame).

    Agreement keeps the verdict, disagreement gives ``tie``; ``invalid`` on either side gives
    ``invalid``.
    """
    if first == INVALID or swapped == INVALID:
        return INVALID
    if first not in SWAP or swapped not in SWAP:
        raise ValueError(f"unknown verdicts {first!r}, {swapped!r}")
    return first if first == SWAP[swapped] else "tie"


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float:
    """Cohen's kappa of two label lists of one length; NaN when chance agreement is 1."""
    if len(first) != len(second) or not first:
        raise ValueError("cohen_kappa needs two non-empty label lists of one length")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    count_a, count_b = Counter(first), Counter(second)
    expected = sum(count_a[k] * count_b[k] for k in count_a.keys() | count_b.keys()) / (n * n)
    if expected == 1.0:
        return float("nan")
    return (observed - expected) / (1.0 - expected)


class LocalJudge:
    """A local Qwen3-VL judge: greedy decoding of ``eval.judge_max_new_tokens`` tokens."""

    def __init__(self, cfg: ExperimentConfig, loader: Callable[..., tuple[Any, Any]] | None = None):
        from p13.infer.model_loading import load_model

        judge_cfg = copy.deepcopy(cfg)
        judge_cfg.model.name = cfg.eval.judge_model
        judge_cfg.model.load_in_4bit = cfg.eval.judge_load_in_4bit
        judge_cfg.model.adapter = None
        self.model, self.processor = (loader or load_model)(judge_cfg)
        self.max_new_tokens = cfg.eval.judge_max_new_tokens

    def __call__(self, images: Sequence[str], prompt: str) -> str:
        from p13.infer.generate import _inference_context, _open_rgb_images, build_messages

        messages = build_messages(images, prompt)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        pil = _open_rgb_images(images)
        try:
            inputs = self.processor(text=[text], images=pil, padding=True, return_tensors="pt")
        finally:
            for im in pil:
                im.close()
        device = getattr(self.model, "device", None)
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)
        start = int(inputs["input_ids"].shape[1])
        with _inference_context():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        return self.processor.batch_decode(
            [output[0][start:]], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]


class ApiJudge:
    """An OpenAI-compatible ``/chat/completions`` judge, temperature 0, with retries."""

    RETRY_STATUS = (429, 500, 502, 503, 504)

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        max_tokens: int,
        *,
        timeout: float = 120.0,
        retries: int = 3,
        opener: Callable[..., Any] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.opener = opener
        self.sleep = sleep

    def body(self, images: Sequence[str], prompt: str) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": image_data_url(p)}} for p in images
        ]
        content.append({"type": "text", "text": prompt})
        return {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }

    def __call__(self, images: Sequence[str], prompt: str) -> str:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(self.body(images, prompt)).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        for attempt in range(self.retries + 1):
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code not in self.RETRY_STATUS or attempt == self.retries:
                    raise RuntimeError(f"judge API answered HTTP {e.code} for {self.url}") from e
            except urllib.error.URLError as e:
                if attempt == self.retries:
                    raise RuntimeError(f"judge API at {self.url} not reachable: {e.reason}") from e
            self.sleep(2.0**attempt)
        message = payload["choices"][0]["message"]["content"]
        if isinstance(message, list):
            return "".join(part.get("text", "") for part in message if isinstance(part, dict))
        return str(message)


def make_backend(cfg: ExperimentConfig) -> Backend:
    """The judge backend that ``eval.judge_use_api`` asks for."""
    if not cfg.eval.judge_use_api:
        return LocalJudge(cfg)
    if not cfg.eval.judge_api_base_url:
        raise ValueError("eval.judge_use_api is true but eval.judge_api_base_url is empty")
    key = os.environ.get(cfg.eval.judge_api_key_env, "")
    if not key:
        raise ValueError(
            f"eval.judge_use_api is true but {cfg.eval.judge_api_key_env} is not set "
            "(put it in .env)"
        )
    return ApiJudge(
        cfg.eval.judge_api_base_url, cfg.eval.judge_model, key, cfg.eval.judge_max_new_tokens
    )


def _words(text: str) -> int:
    return len(text.split())


def judge_one(backend: Backend, images: Sequence[str], pair: Pair, order_swap: bool) -> dict:
    """Judge one pair (twice with ``order_swap``); return the verdict fields of its row."""
    a, b = pair.story_a.story, pair.story_b.story
    raw_first = backend(images, build_prompt(len(images), a, b))
    first = parse_judgement(raw_first)
    row: dict[str, object] = {"raw_first": raw_first}
    if order_swap:
        raw_swapped = backend(images, build_prompt(len(images), b, a))
        swapped = parse_judgement(raw_swapped)
        row["raw_swapped"] = raw_swapped
    for c in CRITERIA:
        row[f"{c}_first"] = first[c]
        if order_swap:
            back = swapped[c] if swapped[c] == INVALID else SWAP[swapped[c]]
            row[f"{c}_swapped"] = back
            row[c] = combine_swapped(first[c], swapped[c])
        else:
            row[c] = first[c]
    row["unsupported_a"] = first["unsupported_a"]
    row["unsupported_b"] = first["unsupported_b"]
    return row


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def judge_pairs(
    cfg: ExperimentConfig,
    left: Path,
    right: Path,
    backend: Backend | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Judge two GeneratedStory JSONL files against each other; return the verdicts file."""
    out = Path(out_dir) if out_dir is not None else cfg.run_dir / "judge"
    seed = cfg.experiment.seed
    left_stories, right_stories = read_stories(left), read_stories(right)
    pairs = make_pairs(left_stories, right_stories, seed=seed)
    if 0 < cfg.eval.judge_n < len(pairs):
        chosen = set(sample_keys([p.key for p in pairs], cfg.eval.judge_n, seed))
        pairs = [p for p in pairs if p.key in chosen]
    judged_models = {s.model for s in (*left_stories, *right_stories)}
    if cfg.eval.judge_model in judged_models:
        log.warning(
            "the judge %s also wrote some of the stories: judges tend to prefer their own "
            "outputs, lean more on the human check",
            cfg.eval.judge_model,
        )

    path = out / VERDICTS_FILE
    done = _read_rows(path)
    for row in done:
        if (row.get("judge_model"), row.get("order_swap")) != (
            cfg.eval.judge_model,
            cfg.eval.judge_order_swap,
        ):
            raise ValueError(
                f"{path} holds verdicts of {row.get('judge_model')} (order_swap="
                f"{row.get('order_swap')}); use another run folder or delete it"
            )
    finished = {row["item_id"] for row in done}
    todo = [p for p in pairs if p.item_id not in finished]
    if finished:
        log.info("judge: %d items already judged in %s, %d to go", len(finished), path, len(todo))
    if todo:
        records = load_records(cfg, [p.key for p in todo])
        backend = backend if backend is not None else make_backend(cfg)
        out.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for n, pair in enumerate(todo, 1):
                images = list(records[pair.key].images)
                dataset, split, story_id = pair.key
                words = (_words(pair.story_a.story), _words(pair.story_b.story))
                row = {
                    "item_id": pair.item_id,
                    "dataset": dataset,
                    "split": split,
                    "id": story_id,
                    "system_a": system_label(pair.story_a),
                    "system_b": system_label(pair.story_b),
                    "judge_model": cfg.eval.judge_model,
                    "backend": "api" if cfg.eval.judge_use_api else "local",
                    "order_swap": cfg.eval.judge_order_swap,
                    "words_a": words[0],
                    "words_b": words[1],
                    "length_flag": max(words) > LENGTH_RATIO * max(1, min(words)),
                    **judge_one(backend, images, pair, cfg.eval.judge_order_swap),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if n % 10 == 0 or n == len(todo):
                    log.info("judge: %d / %d items", n, len(todo))

    rows = [r for r in _read_rows(path) if r["item_id"] in {p.item_id for p in pairs}]
    summary = summary_rows(rows)
    _write_csv(out / SUMMARY_FILE, list(SUMMARY_COLUMNS), summary)
    for s in summary:
        if s["criterion"] == "overall":
            log.info(
                "judge overall: %s %d, %s %d, tie %d, both_bad %d, invalid %d, position "
                "disagreement %s",
                s["system_1"],
                s["wins_1"],
                s["system_2"],
                s["wins_2"],
                s["ties"],
                s["both_bad"],
                s["invalid"],
                "n/a"
                if s["position_disagreement"] == ""
                else f"{float(s['position_disagreement']):.2f}",
            )
    return path


SUMMARY_COLUMNS: tuple[str, ...] = (
    "criterion",
    "system_1",
    "system_2",
    "n_items",
    "wins_1",
    "wins_2",
    "ties",
    "both_bad",
    "invalid",
    "win_rate_1",
    "win_rate_2",
    "position_disagreement",
    "n_length_flagged",
)


def winner(row: dict[str, Any], criterion: str) -> str:
    """The criterion's verdict with A / B replaced by the system label."""
    verdict = row[criterion]
    if verdict == INVALID:
        return INVALID
    return unblind_one(verdict, {"A": row["system_a"], "B": row["system_b"]})


def summary_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, object]]:
    """Per criterion and system pair: counts, win rates (wins / items) and the share of items
    whose two orders disagreed (over items where both answers were valid)."""
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        pair = tuple(sorted((row["system_a"], row["system_b"])))
        by_pair.setdefault(pair, []).append(row)
    out: list[dict[str, object]] = []
    for (first, second), items in sorted(by_pair.items()):
        for c in CRITERIA:
            won = Counter(winner(r, c) for r in items)
            both = [
                r
                for r in items
                if f"{c}_swapped" in r and INVALID not in (r[f"{c}_first"], r[f"{c}_swapped"])
            ]
            split = sum(r[f"{c}_first"] != r[f"{c}_swapped"] for r in both)
            n = len(items)
            out.append(
                {
                    "criterion": c,
                    "system_1": first,
                    "system_2": second,
                    "n_items": n,
                    "wins_1": won[first],
                    "wins_2": won[second],
                    "ties": won["tie"],
                    "both_bad": won["both_bad"],
                    "invalid": won[INVALID],
                    "win_rate_1": won[first] / n,
                    "win_rate_2": won[second] / n,
                    "position_disagreement": split / len(both) if both else "",
                    "n_length_flagged": sum(bool(r["length_flag"]) for r in items),
                }
            )
    return out


def judge_agreement(cfg: ExperimentConfig, human_items: Path, verdicts: Path | None = None) -> Path:
    """Compare the judge's ``overall`` winners with the human majorities on the shared items.

    Items without a human majority or with an invalid judge answer are left out (counted).
    Writes ``judge_vs_human.csv`` (one row) and ``judge_vs_human_items.csv`` next to the
    verdicts file; returns the first.
    """
    verdicts = Path(verdicts) if verdicts is not None else cfg.run_dir / "judge" / VERDICTS_FILE
    rows = _read_rows(verdicts)
    if not rows:
        raise FileNotFoundError(f"no judge verdicts in {verdicts}: run p13-eval --judge first")
    judge = {(r["dataset"], r["split"], r["id"]): r for r in rows}
    human_items = Path(human_items)
    if not human_items.is_file():
        raise FileNotFoundError(f"{human_items} not found: run p13-eval --human-check-import")
    with human_items.open(encoding="utf-8", newline="") as f:
        human = {(r["dataset"], r["split"], r["id"]): r for r in csv.DictReader(f)}
    shared = sorted(judge.keys() & human.keys())
    if not shared:
        raise ValueError("the judge and the human check share no item")
    compared: list[dict[str, object]] = []
    skipped = Counter()
    for key in shared:
        j, h = judge[key], human[key]
        if {j["system_a"], j["system_b"]} != {h["system_a"], h["system_b"]}:
            raise ValueError(f"item {key} compares other systems in the judge and the human check")
        judged = winner(j, "overall")
        if judged == INVALID:
            skipped["invalid"] += 1
            continue
        if h["winner"] == NO_MAJORITY:
            skipped["no_majority"] += 1
            continue
        compared.append(
            {
                "dataset": key[0],
                "split": key[1],
                "id": key[2],
                "judge": judged,
                "human": h["winner"],
            }
        )
    out = verdicts.parent
    _write_csv(out / AGREEMENT_ITEMS_FILE, ["dataset", "split", "id", "judge", "human"], compared)
    judged_labels = [str(r["judge"]) for r in compared]
    human_labels = [str(r["human"]) for r in compared]
    row = {
        "n_shared": len(shared),
        "n_compared": len(compared),
        "n_no_human_majority": skipped["no_majority"],
        "n_judge_invalid": skipped["invalid"],
        "agreement": (
            sum(a == b for a, b in zip(judged_labels, human_labels, strict=True)) / len(compared)
            if compared
            else ""
        ),
        "cohen_kappa": cohen_kappa(judged_labels, human_labels) if compared else "",
    }
    path = out / AGREEMENT_FILE
    _write_csv(path, list(row), [row])
    log.info(
        "judge vs human: %d items compared, agreement %s, Cohen's kappa %s",
        len(compared),
        row["agreement"],
        row["cohen_kappa"],
    )
    return path
