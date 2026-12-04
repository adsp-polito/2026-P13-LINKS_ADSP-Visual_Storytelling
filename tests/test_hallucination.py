"""halluc_ner rules with a fake spaCy backend: no models or name lists downloaded."""

from __future__ import annotations

import csv
import json

import pytest

from p13.common.config import load_config
from p13.common.jsonl import write_jsonl
from p13.common.schema import GeneratedStory, StoryRecord
from p13.eval import groovist as gv
from p13.eval import hallucination as hl
from p13.eval.hallucination import Parsed, Span, find_dates, find_listed, invented_specifics
from p13.eval.metrics import RUN_SIDE_FILES, evaluate

LISTED = {
    "maria": "name_list",
    "will": "name_list",
    "new york": "place_list",
    "paris": "place_list",
}
COMMON = {"will", "rose", "paris"}


class FakeBackend:
    def __init__(self, ents=None, pos=None, lemmas=None, counts=frozenset()):
        self.ents = ents or {}
        self.pos = pos or {}
        self.lemmas = lemmas or {}
        self.counts = frozenset(counts)
        self.texts = []

    def parse(self, text):
        self.texts.append(text)
        words = text.replace(".", " .").replace(",", " ,").split()
        return Parsed(
            tokens=[(w, self.pos.get(w, "NOUN"), self.lemmas.get(w, w)) for w in words],
            ents=self.ents.get(text, []),
            counts=self.counts,
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("we went there in 1998 .", ["1998"]),
        ("music from the 1980s and the 80s and the '90s", ["1980s", "the 80s", "'90s"]),
        ("the photo is dated 12/05/2010", ["12/05/2010"]),
        ("on march 3 and the 3rd of july", ["march 3", "3rd of july"]),
        ("in june 1998 we left", ["june 1998"]),
        ("in june , last october , mid-august", ["in june", "last october", "mid-august"]),
    ],
)
def test_find_dates_counts_specific_dates(text, expected):
    assert find_dates(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "we celebrated christmas and the 4th of july",
        "on friday we went out last week",
        "it was a warm summer day this weekend",
        "a man in his 50s sat down",
        "we may go , the band will march",
        "this may be the best day",
        "it cost $ 2000 and later $2000",
        "fireworks on july 4th and on july 4",
    ],
)
def test_find_dates_skips_vague_times_holidays_and_bare_months(text):
    assert find_dates(text) == []


def test_find_dates_counts_overlapping_matches_once():
    assert find_dates("since 12/05/1998 and may 5th 2001") == ["12/05/1998", "may 5th", "2001"]


def test_listed_phrase_counts_if_propn_or_not_a_common_word():
    tokens = [
        ("maria", "NOUN", "maria"),
        ("will", "AUX", "will"),
        ("go", "VERB", "go"),
        ("to", "ADP", "to"),
        ("paris", "NOUN", "paris"),
        ("and", "CCONJ", "and"),
        ("will", "PROPN", "will"),
    ]
    assert find_listed(tokens, LISTED, COMMON) == [
        Span("maria", "name_list"),
        Span("will", "name_list"),
    ]


def test_listed_word_must_be_a_noun_and_not_an_inflected_common_word():
    tokens = [
        ("irish", "ADJ", "irish"),
        ("tours", "NOUN", "tour"),
        ("na", "PROPN", "to"),
        ("maria", "NOUN", "maria"),
    ]
    listed = {**LISTED, "irish": "name_list", "tours": "place_list", "na": "name_list"}
    assert find_listed(tokens, listed, {*COMMON, "tour", "to"}) == [Span("maria", "name_list")]


def test_listed_phrases_match_longest_first():
    tokens = [(w, pos, w) for w, pos in [("new", "ADJ"), ("york", "NOUN"), ("is", "AUX")]]
    assert find_listed(tokens, {**LISTED, "york": "place_list"}, COMMON) == [
        Span("new york", "place_list")
    ]


def test_invented_specifics_lower_cases_and_merges_sources():
    text = "maria met maria in paris in 1998."
    backend = FakeBackend(
        ents={text: [("Maria", "PERSON"), ("paris", "GPE"), ("1998", "DATE")]},
        pos={"paris": "PROPN"},
    )
    spans = invented_specifics("Maria met Maria in Paris in 1998.", backend, LISTED, COMMON)
    assert backend.texts == [text]
    assert spans == [Span("maria", "PERSON"), Span("paris", "GPE"), Span("1998", "date")]


def test_a_name_inside_a_date_counts_only_as_the_date():
    text = "june left in june 1998."
    backend = FakeBackend(ents={text: [("june", "PERSON")]}, pos={"june": "PROPN"})
    names = {**LISTED, "june": "name_list"}
    assert invented_specifics(text, backend, names, COMMON) == [Span("june 1998", "date")]


def test_a_possessive_is_dropped_from_a_name():
    text = "we saw john's car and john."
    backend = FakeBackend(ents={text: [("john's", "PERSON")]})
    names = {**LISTED, "john": "name_list"}
    assert invented_specifics(text, backend, names, COMMON) == [Span("john", "PERSON")]


def test_a_name_inside_a_longer_name_counts_once():
    text = "john smith met mary jane and john."
    backend = FakeBackend(ents={text: [("john smith", "PERSON"), ("mary jane", "PERSON")]})
    names = {**LISTED, "john": "name_list", "mary": "place_list", "jane": "name_list"}
    assert invented_specifics(text, backend, names, COMMON) == [
        Span("john smith", "PERSON"),
        Span("mary jane", "PERSON"),
    ]


def test_a_number_counting_a_plural_noun_is_not_a_date():
    text = "1500 people came in 1998."
    backend = FakeBackend(counts={"1500"})
    assert invented_specifics(text, backend, LISTED, COMMON) == [Span("1998", "date")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mom", True),
        ("the man", True),
        ("my grandpa 's", True),
        ("my grandpa's", True),
        ("mom’s", True),
        ("the location's", True),
        ("a person", True),
        ("the first man", True),
        ("another woman", True),
        ("the kids", True),
        ("john's", False),
        ("sunday", True),
        ("the location monument", True),
        ("male", True),
        ("maria", False),
        ("new york", False),
        ("uncle bob", False),
    ],
)
def test_is_not_a_name(text, expected):
    assert hl.is_not_a_name(text) is expected


def test_role_words_weekdays_and_placeholders_are_not_names():
    text = "mom and maria met on sunday at the location monument."
    backend = FakeBackend(
        ents={text: [("mom", "PERSON"), ("maria", "PERSON"), ("the location monument", "FAC")]}
    )
    names = {**LISTED, "sunday": "name_list"}
    assert invented_specifics(text, backend, names, COMMON) == [Span("maria", "PERSON")]


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("T.J.", "t.j"),
        ("t.j .", "t.j"),
        ("Jean-Luc", "jean-luc"),
        ("jean - luc", "jean-luc"),
        ("O’Neil", "o'neil"),
        ("  New   York ", "new york"),
        ("st. louis", "st. louis"),
    ],
)
def test_name_key_joins_what_spacy_splits(text, key):
    assert hl.name_key(text) == key


def test_find_listed_matches_names_with_initials_hyphens_and_curly_apostrophes():
    listed = dict.fromkeys(["t.j", "jean-luc", "o'neil"], hl.CHARACTER_SOURCE)
    pos = {"saw": "VERB", "at": "ADP", "and": "CCONJ", ".": "PUNCT", "-": "PUNCT"}
    words = ["rick", "saw", "t.j", ".", "at", "home", "and", "jean", "-", "luc", "and", "o’neil"]
    tokens = [(w, pos.get(w, "PROPN"), w) for w in words]
    assert find_listed(tokens, listed, COMMON) == [
        Span("t.j", hl.CHARACTER_SOURCE),
        Span("jean-luc", hl.CHARACTER_SOURCE),
        Span("o'neil", hl.CHARACTER_SOURCE),
    ]


def test_invented_specifics_counts_a_curly_apostrophe_name_once():
    backend = FakeBackend(ents={"o'neil smiled .": [("o'neil", "PERSON")]})
    names = {**LISTED, "o'neil": "name_list"}
    assert invented_specifics("O’Neil smiled .", backend, names, COMMON) == [
        Span("o'neil", "PERSON")
    ]
    assert backend.texts == ["o'neil smiled ."]


def test_invented_specifics_ignores_other_entity_labels():
    text = "the dog ran on the beach on the weekend."
    backend = FakeBackend(ents={text: [("the beach", "ORG"), ("the weekend", "DATE")]})
    assert invented_specifics(text, backend, LISTED, COMMON) == []


def test_load_name_lists_reads_one_name_per_line(tmp_path):
    names, places = tmp_path / "names.txt", tmp_path / "places.txt"
    names.write_text("Maria\n\n  John \n", encoding="utf-8")
    places.write_text("New   York\nparis\n", encoding="utf-8")
    hl.load_name_lists.cache_clear()
    assert hl.load_name_lists(str(names), str(places)) == {
        "maria": "name_list",
        "john": "name_list",
        "new york": "place_list",
        "paris": "place_list",
    }


def test_load_name_lists_names_the_missing_file(tmp_path):
    (tmp_path / "names.txt").write_text("maria\n", encoding="utf-8")
    hl.load_name_lists.cache_clear()
    with pytest.raises(FileNotFoundError, match=r"eval\.places_file"):
        hl.load_name_lists(str(tmp_path / "names.txt"), str(tmp_path / "missing.txt"))


def _setup(tmp_path, story_dict, generated_dict, monkeypatch, stories, metric_names="halluc_ner"):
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
    monkeypatch.setattr(hl, "load_ner_backend", lambda name: FakeBackend())
    monkeypatch.setattr(hl, "load_name_lists", lambda a, b: LISTED)
    monkeypatch.setattr(gv, "load_lexicon", lambda path: dict.fromkeys(COMMON, 3.0))
    cfg = load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={tmp_path / 'processed'}",
            f"output.dir={tmp_path / 'outputs'}",
            f"eval.metrics=[{metric_names}]",
        ],
    )
    return cfg, tmp_path / "gens.jsonl"


def _spans(cfg):
    path = cfg.run_dir / hl.NER_SPANS_FILE
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_evaluate_scores_halluc_ner_and_writes_spans(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    stories = {"s1": "Maria went to New York in 1998. Maria smiled.", "s2": "A dog ran."}
    cfg, gens = _setup(
        tmp_path, story_dict, generated_dict, monkeypatch, stories, "halluc_ner,halluc_ner_any"
    )
    out = evaluate(cfg, [gens])
    with out.open(encoding="utf-8", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert rows["s1"]["halluc_ner"] == "3.0"
    assert rows["s2"]["halluc_ner"] == "0.0"
    assert rows["s1"]["halluc_ner_any"] == "1.0"
    assert rows["s2"]["halluc_ner_any"] == "0.0"
    assert [(r["id"], r["text"], r["source"]) for r in _spans(cfg)] == [
        ("s1", "maria", "name_list"),
        ("s1", "new york", "place_list"),
        ("s1", "1998", "date"),
    ]


def test_evaluate_replaces_the_span_file_each_run(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    stories = {"s1": "Maria smiled.", "s2": "A dog ran."}
    cfg, gens = _setup(tmp_path, story_dict, generated_dict, monkeypatch, stories)
    evaluate(cfg, [gens])
    evaluate(cfg, [gens])
    assert len(_spans(cfg)) == 1


def test_evaluate_removes_old_span_file_when_halluc_ner_is_not_asked(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    stories = {"s1": "Maria smiled.", "s2": "A dog ran."}
    cfg, gens = _setup(tmp_path, story_dict, generated_dict, monkeypatch, stories)
    evaluate(cfg, [gens])
    cfg.eval.metrics = ["length"]
    evaluate(cfg, [gens])
    assert not (cfg.run_dir / hl.NER_SPANS_FILE).exists()
    assert hl.NER_SPANS_FILE in RUN_SIDE_FILES


def test_character_names_drop_titles_and_odd_entries():
    names = ["Rick", "Dr.", "MR", "T.J.", "Ilsa ", "", "Mary Jane", "O'Neil", "Jean-Luc", "O’Brien"]
    assert hl.character_names(names) == ["rick", "t.j", "ilsa", "o'neil", "jean-luc", "o'brien"]


def _vwp_setup(tmp_path, story_dict, generated_dict, monkeypatch, stories, splits=("train", "val")):
    from p13.common.subset import write_groups
    from p13.data.vwp import characters_path, movies_path, write_characters

    processed = tmp_path / "processed"
    write_jsonl(
        processed / "vwp_train.jsonl",
        [
            StoryRecord.model_validate({**story_dict, "id": i, "dataset": "vwp", "split": "train"})
            for i in ["v1", "v2", "v3"]
        ],
    )
    write_jsonl(
        tmp_path / "gens.jsonl",
        [
            GeneratedStory.model_validate(
                {**generated_dict, "id": i, "dataset": "vwp", "split": "train", "story": text}
            )
            for i, text in stories.items()
        ],
    )
    files = {
        "train": (
            {"v1": ("Rick", "Dr."), "v2": ("Ilsa", "Grace"), "v3": ("Neo", "T.J.", "O’Neil")},
            {"v1": "tt1", "v2": "tt1", "v3": "tt2"},
        ),
        "val": ({"x1": ("Trinity",), "v1": ("Zed",)}, {"x1": "tt2", "v1": "tt9"}),
    }
    for split in splits:
        characters, movies = files[split]
        write_characters(characters_path(processed, split), characters)
        write_groups(movies_path(processed, split), movies)
    hl.load_vwp_characters.cache_clear()
    monkeypatch.setattr(
        hl, "load_ner_backend", lambda name: FakeBackend(pos={"with": "ADP", "grace": "NOUN"})
    )
    monkeypatch.setattr(hl, "load_name_lists", lambda a, b: LISTED)
    monkeypatch.setattr(gv, "load_lexicon", lambda path: dict.fromkeys({*COMMON, "grace"}, 3.0))
    return load_config(
        "configs/e0_zeroshot.yaml",
        [
            f"data.jsonl_dir={processed}",
            f"output.dir={tmp_path / 'outputs'}",
            "eval.metrics=[halluc_ner,halluc_ner_any]",
        ],
    ), tmp_path / "gens.jsonl"


def test_vwp_character_names_of_the_movie_in_train_and_val_count(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    stories = {
        "v1": "rick and ilsa walk. neo and zed wait.",
        "v2": "she moved with grace. dr. no.",
        "v3": "neo meets trinity.",
    }
    cfg, gens = _vwp_setup(tmp_path, story_dict, generated_dict, monkeypatch, stories)
    out = evaluate(cfg, [gens])
    with out.open(encoding="utf-8", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert rows["v1"]["halluc_ner"] == "2.0"
    assert rows["v2"]["halluc_ner_any"] == "0.0"
    assert rows["v3"]["halluc_ner"] == "2.0"
    assert [(r["id"], r["text"], r["source"]) for r in _spans(cfg)] == [
        ("v1", "rick", "vwp_character"),
        ("v1", "ilsa", "vwp_character"),
        ("v3", "neo", "vwp_character"),
        ("v3", "trinity", "vwp_character"),
    ]


def test_vwp_character_names_with_initials_or_curly_apostrophes_count(
    tmp_path, story_dict, generated_dict, monkeypatch
):
    stories = {"v3": "T.J. waved. O'Neil smiled."}
    cfg, gens = _vwp_setup(tmp_path, story_dict, generated_dict, monkeypatch, stories)
    ents = {"t.j. waved. o'neil smiled.": [("t.j.", "PERSON"), ("o'neil", "PERSON")]}
    monkeypatch.setattr(hl, "load_ner_backend", lambda name: FakeBackend(ents=ents))
    out = evaluate(cfg, [gens])
    with out.open(encoding="utf-8", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert rows["v3"]["halluc_ner"] == "2.0"
    assert [(r["text"], r["source"]) for r in _spans(cfg)] == [
        ("t.j.", "vwp_character"),
        ("o'neil", "vwp_character"),
    ]


def test_vwp_needs_the_characters_file(tmp_path, story_dict, generated_dict, monkeypatch):
    cfg, gens = _vwp_setup(
        tmp_path, story_dict, generated_dict, monkeypatch, {"v1": "rick."}, splits=("train",)
    )
    with pytest.raises(FileNotFoundError, match=r"vwp_val_characters\.tsv"):
        evaluate(cfg, [gens])
