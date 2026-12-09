"""Hallucination checks: invented names, places and dates (``halluc_ner``) and ``halluc_any``.

``halluc_ner`` counts the distinct invented specifics of a story. Every story is lower-cased
first: the VIST and VWP references are lower-case, so the fine-tuned model writes lower-case
and the zero-shot model doesn't, and lower-casing checks every system the same way. Three
sources, merged by text:

1. spaCy NER: entities labelled PERSON, GPE, LOC or FAC (spaCy's DATE label is not used).
2. Name lists (``eval.first_names_file``, ``eval.places_file``, from
   ``data/download_names.py``), because spaCy misses names without capitals. A listed word or
   phrase counts if its last word is a noun or proper noun, it is not an inflected form of a
   common English word ("tours", "numbers"), and spaCy tags one of its words PROPN or it is
   not a common English word (not in the concreteness list).
3. Date patterns: years, decades, calendar dates and a month used as a time. Holidays,
   weekdays, seasons, relative time, ages, a bare month name, an amount after "$" and a count
   of a plural noun ("1500 people") don't count.

VWP stories also check the movie's character names (CSV ``char0``–``char4`` of every story of
the same movie in VWP train and val, from ``p13-prepare``'s ``vwp_<split>_characters.tsv`` and
``vwp_<split>_movies.tsv``; most test movies also have train stories that name more
characters, and the names are only used for checking, so this is no leakage): a model that
recognises the film and writes "rick" invents a name the shots don't show. They are matched like
a listed name; titles ("dr.", "mr.") are dropped.

Listed names, character names and the story are compared in one form (:func:`name_key`): "’"
as "'", a hyphen spaCy splits off joined again ("jean-luc") and a final dot dropped ("t.j."),
so names with initials, hyphens or a curly apostrophe also match.

A name or place doesn't count if it is only family or role words ("mom", "the man", "grandpa",
or VWP's rewrites "a person", "the first man": spaCy can tag these PERSON), a weekday ("sunday"
is also a listed first name), or contains a VIST placeholder ("male", "female", "location",
"organization": the dataset's masked names). A possessive "'s" is dropped first, written with
or without a space ("grandpa's", "grandpa 's").

Every counted span is written to ``<run_dir>/halluc_ner_spans.jsonl`` for error analysis.

``halluc_ner_any`` is 1 if ``halluc_ner`` finds at least one invented specific, else 0. Its
mean over a group is the name / place / date hallucination rate of the decision rule; it doesn't
grow with the number of objects a story mentions.

``halluc_any`` is 1 if ``halluc_ner`` or the object check (:mod:`p13.eval.objects`) finds at
least one hallucination, else 0. An extra column only, not in the decision rule: the object
check misses about 1 in 10 real objects by design, so ``halluc_any`` grows with story length.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from p13.common.config import ExperimentConfig
from p13.common.schema import GeneratedStory
from p13.common.subset import data_dir

log = logging.getLogger(__name__)

NER_LABELS = frozenset({"PERSON", "GPE", "LOC", "FAC"})
NER_SPANS_FILE = "halluc_ner_spans.jsonl"
NAME_SOURCE = "name_list"
PLACE_SOURCE = "place_list"
DATE_SOURCE = "date"
CHARACTER_SOURCE = "vwp_character"
VWP_CHARACTER_SPLITS = ("train", "val")

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE_PATTERNS = (
    re.compile(r"(?<!\$)(?<!\$ )\b(?:1[5-9]|20)\d\ds?\b"),
    re.compile(r"(?:\bthe\s+|')[1-9]0s\b"),
    re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"),
    re.compile(rf"\b(?:{_MONTHS})\s+{_DAY}\b"),
    re.compile(rf"\b(?:{_MONTHS})\s+(?:1[5-9]|20)\d\d\b"),
    re.compile(rf"\b{_DAY}\s+(?:of\s+)?(?:{_MONTHS})\b"),
    re.compile(rf"\b(?:(?:in|last|early|late|since|until|during)\s+|mid-)(?:{_MONTHS})\b"),
)
HOLIDAY_PATTERNS = (
    re.compile(r"\b(?:4th|fourth)\s+of\s+july\b"),
    re.compile(r"\bjuly\s+(?:4th|4|fourth)\b"),
)
NAME_POS = frozenset({"NOUN", "PROPN"})
VIST_PLACEHOLDERS = frozenset({"male", "female", "location", "organization"})
POSSESSIVE = re.compile(r"['’]s$")
_FILLER_TEXT = """
    the a an my our his her their your another other
    first second third fourth fifth sixth seventh eighth ninth tenth
    """
FILLER_WORDS = frozenset(_FILLER_TEXT.split())
_NOT_NAME_TEXT = """
    mom mommy mum mother ma mama dad daddy father pa papa grandma grandpa granny gran granda
    grandad granddad grandmother grandfather nana nan nanna aunt auntie aunty uncle cousin
    brother sister son daughter grandson granddaughter niece nephew wife husband bride groom
    baby man woman boy girl guy lady kid friend family person parent grandparent child
    moms dads grandmas grandpas aunts uncles cousins brothers sisters sons daughters wives
    husbands babies men women boys girls guys ladies kids friends families people parents
    grandparents children
    monday tuesday wednesday thursday friday saturday sunday
    """
NOT_NAME_WORDS = frozenset(_NOT_NAME_TEXT.split())

_TITLE_TEXT = "dr mr mrs ms miss mx sir madam lord lady st prof sgt capt lt col gen rev"
TITLES = frozenset(_TITLE_TEXT.split())
CHARACTER_NAME = re.compile(r"[a-z][a-z.'’-]*")
SPACED_HYPHEN = re.compile(r"\s*-\s*")
TRAILING_DOT = re.compile(r"\s*\.$")

Token = tuple[str, str, str]


@dataclass(frozen=True)
class Parsed:
    tokens: list[Token]
    ents: list[tuple[str, str]]
    counts: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Span:
    text: str
    source: str


class NerBackend(Protocol):
    def parse(self, text: str) -> Parsed: ...


def find_dates(text: str) -> list[str]:
    """Specific dates in ``text``, longest first when matches overlap, holidays left out."""
    holidays = [m.span() for p in HOLIDAY_PATTERNS for m in p.finditer(text)]
    found = [m.span() for p in DATE_PATTERNS for m in p.finditer(text)]
    kept: list[tuple[int, int]] = []
    for start, end in sorted(found, key=lambda s: (s[0] - s[1], s[0])):
        if any(start < e and s < end for s, e in [*kept, *holidays]):
            continue
        kept.append((start, end))
    return [text[s:e] for s, e in sorted(kept)]


def find_listed(
    tokens: list[Token], listed: dict[str, str], common: dict[str, float] | set[str]
) -> list[Span]:
    """Listed names and places in the token sequence, longest match first, no overlaps.

    ``listed`` maps a lower-cased word or phrase to its source. A match counts if its last
    token is a noun or proper noun, a single word is not an inflected form of a common word,
    and one of its tokens is tagged PROPN or the phrase is not a common English word.
    """
    longest = max((_token_count(phrase) for phrase in listed), default=0)
    spans: list[Span] = []
    i = 0
    while i < len(tokens):
        for n in range(min(longest, len(tokens) - i), 0, -1):
            window = tokens[i : i + n]
            phrase = name_key(" ".join(word for word, *_ in window))
            if phrase in listed and _is_listed_name(window, phrase, common):
                spans.append(Span(phrase, listed[phrase]))
                i += n
                break
        else:
            i += 1
    return spans


def name_key(text: str) -> str:
    """The form a name is matched in: lower-cased, "’" as "'", spaCy's split hyphen joined
    again ("jean - luc" -> "jean-luc") and a final dot dropped (spaCy splits "t.j." into "t.j"
    and ".")."""
    text = " ".join(text.lower().replace("’", "'").split())
    return TRAILING_DOT.sub("", SPACED_HYPHEN.sub("-", text))


def _token_count(phrase: str) -> int:
    """Most spaCy tokens ``phrase`` can take: its words, each hyphen and a final dot."""
    return len(phrase.split()) + 2 * phrase.count("-") + 1


def _is_listed_name(window: list[Token], phrase: str, common: dict[str, float] | set[str]) -> bool:
    if window[-1][1] not in NAME_POS:
        return False
    word, _, lemma = window[0]
    if len(window) == 1 and lemma != word and lemma in common:
        return False
    return any(pos == "PROPN" for _, pos, _ in window) or phrase not in common


def invented_specifics(
    story: str,
    backend: NerBackend,
    listed: dict[str, str],
    common: dict[str, float] | set[str],
) -> list[Span]:
    """Distinct invented names, places and specific dates of a story (lower-cased first).

    A name or place that is part of a date ("june" in "june 1998") counts only as the date, and
    one that is part of a longer name or place counts only as the longer one ("john" in
    "john smith"). A number that counts a plural noun ("1500 people") is not a date.
    """
    text = story.lower().replace("’", "'")
    parsed = backend.parse(text)
    dates = [d for d in find_dates(text) if d not in parsed.counts]
    spans = [Span(_clean(t), label) for t, label in parsed.ents if label in NER_LABELS]
    spans += find_listed(parsed.tokens, listed, common)
    spans = [s for s in spans if not is_not_a_name(s.text)]
    spans = [s for s in spans if not any(_contains(d, s.text) for d in dates)]
    spans = _drop_contained(spans)
    spans += [Span(d, DATE_SOURCE) for d in dates]
    seen: set[str] = set()
    distinct = []
    for span in spans:
        key = " ".join(span.text.split())
        if key and key not in seen:
            seen.add(key)
            distinct.append(Span(key, span.source))
    return distinct


def is_not_a_name(text: str) -> bool:
    """True for family or role words, weekdays and spans with a VIST placeholder."""
    words = _clean(text).split()
    if VIST_PLACEHOLDERS.intersection(words):
        return True
    content = [w for w in words if w not in FILLER_WORDS]
    return bool(content) and all(w in NOT_NAME_WORDS for w in content)


def _clean(text: str) -> str:
    """Lower-cased words of ``text`` with a possessive "'s" / "’s" dropped."""
    words = (POSSESSIVE.sub("", w) for w in text.lower().split())
    return " ".join(w for w in words if w)


def _drop_contained(spans: list[Span]) -> list[Span]:
    """Spans in their order, without those inside a longer span (whole words)."""
    longest_first = sorted({" ".join(s.text.split()) for s in spans}, key=len, reverse=True)
    kept: list[str] = []
    for text in longest_first:
        if not any(_contains(longer, text) for longer in kept):
            kept.append(text)
    return [s for s in spans if " ".join(s.text.split()) in kept]


def _contains(longer: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(' '.join(phrase.split()))}(?!\w)", longer) is not None


_ner_last: tuple[list[GeneratedStory], ExperimentConfig, dict[Any, float]] | None = None


def ner_scores(gens: list[GeneratedStory], cfg: ExperimentConfig) -> dict[Any, float]:
    """``halluc_ner`` per story, computed once per group within one ``evaluate`` run (so
    ``halluc_any`` reuses it and the span file gets each span once)."""
    global _ner_last
    if _ner_last is None or _ner_last[0] is not gens or _ner_last[1] is not cfg:
        _ner_last = (gens, cfg, _ner_group(gens, cfg))
    return _ner_last[2]


def ner_any_scores(gens: list[GeneratedStory], cfg: ExperimentConfig) -> dict[Any, float]:
    """``halluc_ner_any`` per story: 1.0 if a name, place or date is found."""
    return {key: float(n > 0) for key, n in ner_scores(gens, cfg).items()}


def any_scores(gens: list[GeneratedStory], refs: Any, cfg: ExperimentConfig) -> dict[Any, float]:
    """``halluc_any`` per story: 1.0 if a name, place, date or missing object is found."""
    from p13.eval import objects

    ner = ner_scores(gens, cfg)
    missing = objects.detection(gens, refs, cfg).missing
    return {g.key: float(ner[g.key] > 0 or missing[g.key] > 0) for g in gens}


def _ner_group(gens: list[GeneratedStory], cfg: ExperimentConfig) -> dict[Any, float]:
    from p13.eval.groovist import load_lexicon

    backend = load_ner_backend(cfg.eval.spacy_model)
    listed = load_name_lists(cfg.eval.first_names_file, cfg.eval.places_file)
    common = load_lexicon(cfg.eval.concreteness_file)
    out: dict[Any, float] = {}
    rows: list[dict[str, Any]] = []
    for g in gens:
        characters = story_characters(g, str(data_dir(cfg, "vwp")))
        names = {**listed, **dict.fromkeys(characters, CHARACTER_SOURCE)}
        spans = [
            Span(s.text, CHARACTER_SOURCE) if name_key(s.text) in characters else s
            for s in invented_specifics(g.story, backend, names, common)
        ]
        out[g.key] = float(len(spans))
        rows.extend(
            {
                "dataset": g.dataset,
                "split": g.split,
                "id": g.id,
                "model": g.model,
                "adapter": g.adapter,
                "prompt_id": g.prompt_id,
                "text": s.text,
                "source": s.source,
            }
            for s in spans
        )
    path = cfg.run_dir / NER_SPANS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return out


def story_characters(g: GeneratedStory, jsonl_dir: str) -> frozenset[str]:
    """Character names of the story's movie for a VWP story, else none."""
    if g.dataset != "vwp":
        return frozenset()
    characters = load_vwp_characters(str(jsonl_dir))
    if (g.split, g.id) not in characters:
        raise ValueError(
            f"vwp {g.split} story {g.id} is not in the characters file of {jsonl_dir}: "
            "re-run p13-prepare for this split"
        )
    return characters[(g.split, g.id)]


def character_names(names: list[str]) -> list[str]:
    """CSV character names in their :func:`name_key` form ("T.J." -> "t.j"), titles left out."""
    out = []
    for name in names:
        name = name.strip().lower()
        if CHARACTER_NAME.fullmatch(name) and name.replace(".", "") not in TITLES:
            out.append(name_key(name))
    return out


@functools.lru_cache(maxsize=4)
def load_vwp_characters(jsonl_dir: str) -> dict[tuple[str, str], frozenset[str]]:
    """(split, story id) -> the character names of every story of its movie, over VWP train and
    val together (both files are required)."""
    from p13.common.subset import read_groups
    from p13.data.vwp import characters_path, movies_path, read_characters

    stories: dict[tuple[str, str], tuple[str, list[str]]] = {}
    for split in VWP_CHARACTER_SPLITS:
        files = (characters_path(jsonl_dir, split), movies_path(jsonl_dir, split))
        for file in files:
            if not file.is_file():
                raise FileNotFoundError(
                    f"{file} not found: halluc_ner needs the VWP character names of train and "
                    f"val, written by p13-prepare (re-run it for vwp {split})"
                )
        per_story = read_characters(files[0])
        movie_of = read_groups(files[1])
        missing = sorted(set(per_story) - set(movie_of))
        if missing:
            raise ValueError(f"{files[1]} has no movie for stories {missing[:5]}")
        for story_id, names in per_story.items():
            stories[(split, story_id)] = (movie_of[story_id], names)
    per_movie: dict[str, set[str]] = defaultdict(set)
    for movie, names in stories.values():
        per_movie[movie].update(character_names(names))
    return {key: frozenset(per_movie[movie]) for key, (movie, _) in stories.items()}


@functools.lru_cache(maxsize=2)
def load_name_lists(first_names_file: str, places_file: str) -> dict[str, str]:
    """Lower-cased names and places, one per line; a phrase in both lists is a place."""
    listed = {name: NAME_SOURCE for name in _read_list(first_names_file, "eval.first_names_file")}
    listed.update({place: PLACE_SOURCE for place in _read_list(places_file, "eval.places_file")})
    return listed


def _read_list(path: str, key: str) -> list[str]:
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(
            f"{file} not found: halluc_ner needs a name list there, one name per line "
            f"(or set {key})"
        )
    lines = file.read_text(encoding="utf-8").splitlines()
    return [name_key(line) for line in lines if line.strip()]


@functools.lru_cache(maxsize=1)
def load_ner_backend(spacy_model: str) -> NerBackend:
    return _SpacyBackend(spacy_model)


class _SpacyBackend:
    def __init__(self, spacy_model: str) -> None:
        import spacy

        log.info("hallucination checks: loading %s", spacy_model)
        self._nlp = spacy.load(spacy_model)
        self._parsed: dict[str, Parsed] = {}

    def parse(self, text: str) -> Parsed:
        if text not in self._parsed:
            doc = self._nlp(text)
            self._parsed[text] = Parsed(
                tokens=[(t.lower_, t.pos_, t.lemma_.lower()) for t in doc],
                ents=[(e.text, e.label_) for e in doc.ents],
                counts=frozenset(
                    t.lower_
                    for t in doc
                    if t.dep_ == "nummod" and t.head.i == t.i + 1 and t.head.tag_ == "NNS"
                ),
            )
        return self._parsed[text]
