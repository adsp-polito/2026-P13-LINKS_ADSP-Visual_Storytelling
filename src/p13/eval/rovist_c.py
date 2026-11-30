"""RoViST-C (Wang, Han & Poon, Findings of NAACL 2022): story coherence, reference-free.

Same model and scoring as the authors' ``coherence_scorer.py`` (https://github.com/usydnlp/rovist):

1. Split the story into sentences.
2. For every pair of consecutive sentences (A, B), the authors' ALBERT-large-v1 model,
   fine-tuned on VIST for sentence-order prediction, gives P(A before B is the right order):
   softmax index 1 of a linear head on ALBERT's pooled output, input
   ``[CLS] A [SEP] B [SEP]`` with segment 0 for ``[CLS] A [SEP]`` and 1 for ``B [SEP]``.
3. A pair whose two sentences are identical (after stripping spaces) gets 0 without the model.
4. Story score = mean over its pairs, in [0, 1]. Fewer than two sentences: no score.

Differences from the authors' code: sentences are split by the same rule as ``rovist_nr``
(``.``, ``!`` or ``?`` followed by a space) instead of NLTK's punkt, so no extra download is
needed; a pair longer than ALBERT's 512 tokens is truncated instead of crashing. The
weights are the authors' checkpoint converted to safetensors by ``data/download_rovist_c.py``.
ALBERT's tokenizer lower-cases, so lower-case stories (VIST references) are not penalised.
"""

from __future__ import annotations

import functools
import itertools
import logging
import math
from pathlib import Path
from typing import Any, Protocol

from p13.common.config import ExperimentConfig
from p13.common.schema import GeneratedStory

log = logging.getLogger(__name__)

MAX_TOKENS = 512


class Backend(Protocol):
    device: str

    def coherent_probs(self, pairs: list[tuple[str, str]]) -> list[float]: ...


def sentence_pairs(text: str) -> list[tuple[str, str]]:
    from p13.eval.metrics import sentence_texts

    sentences = sentence_texts(text)
    return list(itertools.pairwise(sentences))


def is_repeat(pair: tuple[str, str]) -> bool:
    return pair[0].strip() == pair[1].strip()


def story_scores(stories: list[str], backend: Backend, batch_size: int) -> list[float]:
    """RoViST-C of each story (NaN if it has fewer than two sentences); every model pair of
    all stories goes through the model in batches of ``batch_size``."""
    pairs = [sentence_pairs(s) for s in stories]
    todo = [p for ps in pairs for p in ps if not is_repeat(p)]
    probs = iter(
        [
            prob
            for start in range(0, len(todo), batch_size)
            for prob in backend.coherent_probs(todo[start : start + batch_size])
        ]
    )
    out = []
    for ps in pairs:
        values = [0.0 if is_repeat(p) else next(probs) for p in ps]
        out.append(sum(values) / len(values) if values else math.nan)
    return out


def score(gens: list[GeneratedStory], cfg: ExperimentConfig) -> dict[Any, float]:
    backend = load_backend(cfg)
    values = story_scores([g.story for g in gens], backend, cfg.eval.rovist_c_batch_size)
    return {g.key: v for g, v in zip(gens, values, strict=True) if not math.isnan(v)}


def load_backend(cfg: ExperimentConfig) -> Backend:
    from p13.eval.groovist import resolve_device

    weights = Path(cfg.eval.rovist_c_weights)
    if not weights.is_file():
        raise FileNotFoundError(
            f"{weights} not found: download the RoViST-C model with "
            "python data/download_rovist_c.py (or set eval.rovist_c_weights)"
        )
    return _load_backend(
        cfg.eval.rovist_c_base_model, str(weights), resolve_device(cfg.eval.device)
    )


@functools.lru_cache(maxsize=1)
def _load_backend(base_model: str, weights: str, device: str) -> Backend:
    return _ModelBackend(base_model, weights, device)


class _ModelBackend:
    def __init__(self, base_model: str, weights: str, device: str) -> None:
        import torch
        from safetensors.torch import load_file
        from transformers import AlbertConfig, AlbertModel, AutoTokenizer

        log.info("rovist_c: loading %s with %s on %s", base_model, weights, device)

        class SOPClassifier(torch.nn.Module):
            def __init__(self, config: Any) -> None:
                super().__init__()
                self.albert_model = AlbertModel(config)
                self.linear = torch.nn.Linear(config.hidden_size, 2)

            def forward(self, **inputs: Any) -> Any:
                return self.linear(self.albert_model(**inputs).pooler_output)

        self._torch = torch
        self.device = device
        self._tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = SOPClassifier(AlbertConfig.from_pretrained(base_model))
        model.load_state_dict(load_file(weights), strict=True)
        self._model = model.to(device).eval()

    def coherent_probs(self, pairs: list[tuple[str, str]]) -> list[float]:
        inputs = self._tokenizer(
            [a for a, _ in pairs],
            [b for _, b in pairs],
            padding=True,
            truncation="longest_first",
            max_length=MAX_TOKENS,
            return_token_type_ids=True,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            logits = self._model(**{k: v.to(self.device) for k, v in inputs.items()})
        return self._torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist()
