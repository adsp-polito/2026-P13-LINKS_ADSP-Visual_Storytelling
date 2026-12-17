"""VIST → unified JSONL.  **Owner: Parsa.**

Expected raw layout (see ``data/README.md``)::

    data/raw/vist/sis/{train,val,test}.story-in-sequence.json
    data/raw/vist/dii/{train,val,test}.description-in-isolation.json   (optional)
    data/raw/vist/dis/{train,val,test}.description-in-sequence.json    (optional)
    data/raw/vist/images/{train,val,test}/<photo_flickr_id>.<ext>

Pipeline for :func:`prepare`:

1. Group SIS annotations by ``story_id``; order photos by ``worker_arranged_photo_order``.
   Every story must come from one ``album_id`` (else ``ValueError``). Broken characters are
   repaired (:func:`repair_mojibake`) and bare placeholders get their brackets here (see
   "Placeholders" below).
2. Drop a whole sequence if any image is missing or broken (``images.is_valid_image``).
3. Resize images to long side ≤ ``cfg.data.max_image_side`` (``images.resize_long_side``)
   into ``data/images/vist/<split>/``, turned upright by their EXIF tag
   (``images.upright_turn``), except the photos in :data:`KEEP_ORIENTATION`.
4. Rewrite placeholders ``[male]`` / ``[female]`` / ``[location]`` / ``[organization]``
   in the story (:func:`rewrite_story_placeholders`), then undo PTB tokenisation
   (``text.detokenize``: "does n't" -> "doesn't", "home ." -> "home.").
5. Attach per-photo DII / DIS text if those files exist.
6. Write ``data/processed/vist_<split>.jsonl`` (``write_jsonl``), ``vist_<split>_groups.tsv``
   (id -> album, for the cluster bootstrap in eval) and the committed id lists, at most one
   story per album: for val the dev list (``vist_val_dev200``), for test the final test list
   (``vist_test_1010``). See :func:`_write_id_lists`.

Placeholders in the story text. VIST hid names word by word. In the SIS ``text`` people are
``[male]`` / ``[female]``, but places and organizations are the BARE words ``location`` /
``organization``: "Minute Maid Park" -> ``location location location``. The same words are also
used normally ("a unique location"), so the rules run in this order:

a. mark: bare words that hide a name -> ``[location]`` / ``[organization]``
   (:func:`mark_bare_placeholders`);
b. collapse runs: several placeholders in a row are one name;
c. context rules: the word before picks the phrase (titles, "st.", "my friend", "named", ...);
d. article fix: "a organization" -> "an organization", "the [location]" -> "the place".

b-d are :func:`rewrite_story_placeholders`. ``original_text`` is used only in step a, to find the
positions of the placeholders; it is never written to the JSONL.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from p13.common.config import ExperimentConfig
from p13.common.jsonl import write_jsonl
from p13.common.schema import MAX_IMAGES, MIN_IMAGES, StoryRecord
from p13.common.subset import (
    groups_path,
    sample_ids,
    subset_path,
    write_groups,
)
from p13.data.id_lists import (
    check_committed_lists,
    ensure_count_list,
    ensure_id_list,
    one_per_group,
)
from p13.data.images import find_image, is_valid_image, resize_long_side
from p13.data.text import detokenize

log = logging.getLogger(__name__)

# Photos whose EXIF tag is wrong although ``images.upright_turn`` would follow it. Found by
# looking at every tagged photo of vist_val_dev200, vist_test_1010 and vist_train_1000 (#50).
KEEP_ORIENTATION: frozenset[str] = frozenset(
    {
        "433031095",  # test: a cake on a table, stored upright with a stale quarter-turn tag
    }
)

# Edit here if the team decides on different wording.
PLACEHOLDERS: dict[str, str] = {
    "[male]": "a man",
    "[female]": "a woman",
    "[location]": "a place",
    "[organization]": "an organization",
}
_PLACEHOLDER_RE = re.compile(r"\[(male|female|location|organization)\]", re.IGNORECASE)

# Annotation field used as text. "text" is lower-cased and tokenised;
# "original_text" keeps the raw casing. Edit here if the team decides otherwise.
TEXT_FIELD = "text"

# Why a whole story can be dropped (keys of the ``drop_counts`` dict).
DROP_REASONS = ("bad_length", "empty_story", "empty_sentence", "missing_image", "broken_image")


def rewrite_placeholders(text: str) -> str:
    """Replace VIST anonymisation tokens with generic noun phrases.

    Later mentions of the same placeholder use "the" instead of "a/an":
    ``"[male] went home . [male] slept"`` → ``"a man went home . the man slept"``.
    """
    seen: set[str] = set()

    def sub(m: re.Match[str]) -> str:
        key = f"[{m.group(1).lower()}]"
        phrase = PLACEHOLDERS[key]
        if key in seen:
            phrase = "the " + phrase.split(" ", 1)[1]
        seen.add(key)
        return phrase

    return _PLACEHOLDER_RE.sub(sub, text)


# Typographic characters that only appear after the repair -> the plain ones VIST uses.
_PLAIN_PUNCTUATION = str.maketrans({"\u2018": "'", "\u2019": "'", "\u2026": "..."})
# Upper-case letters that start a broken sequence; they never occur in repaired (lower-case) text.
_STILL_BROKEN_RE = re.compile("[\u00c2\u00c3]")


def repair_mojibake(text: str) -> str:
    """Undo UTF-8 text that was read as cp1252, up to three times in a row in the VIST files.

    Repeats "encode as cp1252, decode as UTF-8" until it fails, so "caf\u00e9" comes back with
    its accent; then curly apostrophes and the one-character ellipsis become plain ASCII. ASCII
    text is returned as it is. A sentence that lost a character in the source (train 6890) stays
    partly broken; :func:`group_sis` counts those.
    """
    if text.isascii():
        return text
    while True:
        try:
            repaired = text.encode("cp1252").decode("utf-8")
        except UnicodeError:
            break
        if repaired == text:
            break
        text = repaired
    return text.translate(_PLAIN_PUNCTUATION)


# In SIS ``text`` VIST hid every word of a place or organization name as a BARE word
# (no brackets): "Minute Maid Park" -> "location location location". Only ``original_text``
# shows which bare words hide a name ("a unique location" is a real word). It is read only for
# that and is never written to the JSONL.
_BARE_PLACEHOLDERS: dict[str, str] = {"location": "[location]", "organization": "[organization]"}
_WORD_RE = re.compile(r"[a-z0-9]+")


def mark_bare_placeholders(text: str, original: str) -> tuple[str, bool]:
    """Bracket the bare ``location`` / ``organization`` words of ``text`` that hide a name.

    If ``original`` does not have the word at all, every bare one is a placeholder. Otherwise
    the tokens of ``text`` are lined up with the words of ``original`` (``difflib``) and only
    the unmatched ones are. Returns ``(text, ok)``: ``ok`` is False, and ``text`` is returned
    unchanged, when the line-up does not agree with the word counts (0 such sentences in the
    real train/val/test files).
    """
    tokens = text.split()
    words = _WORD_RE.findall(original.lower())
    out = list(tokens)
    for word, bracketed in _BARE_PLACEHOLDERS.items():
        n_text = tokens.count(word)
        if not n_text:
            continue
        n_original = words.count(word)
        real: set[int] = set()
        if n_original:
            matcher = difflib.SequenceMatcher(None, tokens, words, autojunk=False)
            for block in matcher.get_matching_blocks():
                real.update(range(block.a, block.a + block.size))
        hidden = [i for i, t in enumerate(tokens) if t == word and i not in real]
        if len(hidden) != max(n_text - n_original, 0):
            return text, False
        for i in hidden:
            out[i] = bracketed
    return (" ".join(out), True) if out != tokens else (text, True)


# Context rules of :func:`rewrite_story_placeholders` (words compared lower-case, final "."
# removed, so "mr" and "mr." are the same). Edit here if the team decides otherwise.
_PERSON_NOUN = {"[male]": "man", "[female]": "woman"}
_OTHER_NOUN = {"[location]": "place", "[organization]": "organization"}
# Not "that": before a name it joins two clauses ("i heard that [male] won" -> "that a man won").
_DETERMINERS = frozenset(
    {
        *("a", "an", "the", "this", "these", "those", "some"),
        *("my", "our", "your", "his", "her", "their", "its"),
    }
)
_TITLE_NOUN = {"mr": "man", "mrs": "woman", "ms": "woman", "miss": "woman", "dr": "doctor"}
# "i 'll miss [female]" is the verb, but "going to miss [female] 's for preschool" is a title.
_MISS_VERB_AFTER = frozenset({"i", "you", "we", "they", "to", "will", "'ll", "not", "n't"})
_SAINT_WORDS = frozenset({"st", "saint"})
# Relation and pet words: "my friend [female]" -> "my friend" (the word already says who).
# Not "friends": a list of names follows it ("my friends [female] and [male] were there").
_RELATION_WORDS = frozenset(
    {
        *("friend", "buddy", "pal", "boyfriend", "girlfriend", "fiance", "fiancee"),
        *("wife", "husband", "brother", "sister", "son", "daughter"),
        *("uncle", "aunt", "cousin", "nephew", "niece", "grandson", "granddaughter"),
        *("grandpa", "grandma", "grandfather", "grandmother", "granny", "nana", "papa"),
        *("mom", "dad", "mother", "father", "mommy", "daddy", "coach", "neighbor", "teacher"),
        *("dog", "cat", "puppy"),
    }
)
# "a dog named [male] ran" -> "a dog ran", but "she was named [female]" stays as it is.
_NAMED_KEPT_AFTER = frozenset(["is", "was", "were", "be", "been", "being", "got"])
_LITTLE_NOUN = {"man": "little boy", "woman": "little girl"}


def _is_verb_miss(out: list[str], next_token: str) -> bool:
    """True if the last word of ``out`` is the verb "miss", not the title."""
    return (
        out[-1].lower() == "miss"
        and len(out) >= 2
        and out[-2].lower() in _MISS_VERB_AFTER
        and next_token != "'s"
    )


def _indefinite(noun: str) -> str:
    return "an" if noun[0] in "aeiou" else "a"


def _append_noun(out: list[str], noun: str, seen: set[str], *, definite: bool = False) -> None:
    """Append ``noun`` with a fitting article; ``seen`` = nouns already mentioned in the story.

    After "a"/"an" only the article is fixed ("a organization" -> "an organization"); after
    another determiner the bare noun is used ("my [female]" -> "my woman", "the [location]"
    -> "the place"); otherwise "a <noun>" for the first mention and "the <noun>" after.
    """
    prev = out[-1].lower() if out else ""
    if prev in ("a", "an"):
        out[-1] = _indefinite(noun)
        out.append(noun)
    elif prev in _DETERMINERS:
        out.append(noun)
    elif definite or noun in seen:
        out.append(f"the {noun}")
    else:
        out.append(f"{_indefinite(noun)} {noun}")
    seen.add(noun)


def rewrite_story_placeholders(text: str) -> str:
    """Rewrite the placeholders of one tokenised story into generic noun phrases.

    1. A run of placeholders is one name: ``[male] [male]`` ("Baby David") and a mixed-gender
       ``[female] [male]`` ("Marilyn Monroe") are one person, with the gender of the first
       word; ``[location]`` / ``[organization]`` runs merge only with the same type.
    2. The word before decides the phrase: mr / mrs / ms / miss -> "the man" / "the woman"
       (the title's gender wins); dr -> "a doctor"; st / saint -> "a saint" ("st. [male] 's
       day" -> "a saint 's day"); a relation or pet word ("my friend [female]", "our dog
       [male]") or "named" (unless after is / was / ...) -> the placeholder is dropped and
       does not count as a mention; "little" -> "a little boy" / "a little girl"; "baby" ->
       "a baby" ("baby [male] 's birthday" -> "a baby 's birthday", "my baby [female]" ->
       "my baby").
    3. Article: see :func:`_append_noun`.

    :func:`rewrite_placeholders` (used for DII / DIS) is unchanged.
    """
    tokens = text.split()
    out: list[str] = []
    seen: set[str] = set()
    i = 0
    while i < len(tokens):
        key = tokens[i].lower()
        if key not in PLACEHOLDERS:
            out.append(tokens[i])
            i += 1
            continue
        group = _PERSON_NOUN if key in _PERSON_NOUN else {key: ""}
        i += 1
        while i < len(tokens) and tokens[i].lower() in group:
            i += 1

        prev = out[-1].lower().rstrip(".") if out else ""
        if key in _OTHER_NOUN:
            _append_noun(out, _OTHER_NOUN[key], seen)
        elif prev in _TITLE_NOUN and not _is_verb_miss(out, tokens[i] if i < len(tokens) else ""):
            out.pop()
            _append_noun(out, _TITLE_NOUN[prev], seen, definite=prev != "dr")
        elif prev in _SAINT_WORDS:
            out.pop()
            _append_noun(out, "saint", seen)
        elif prev in _RELATION_WORDS:
            continue
        elif prev == "named":
            if len(out) >= 2 and out[-2].lower() in _NAMED_KEPT_AFTER:
                _append_noun(out, _PERSON_NOUN[key], seen)
            else:
                out.pop()
        elif prev == "little":
            out.pop()
            _append_noun(out, _LITTLE_NOUN[_PERSON_NOUN[key]], seen)
        elif prev == "baby":
            out.pop()
            _append_noun(out, "baby", seen)
        else:
            _append_noun(out, _PERSON_NOUN[key], seen)
    return " ".join(out)


@dataclass(frozen=True)
class RawStory:
    story_id: str
    photo_ids: list[str]
    sentences: list[str]
    album_id: str


def _flatten(annotations: list) -> Iterator[dict]:
    """VIST wraps each annotation in a one-element list; accept wrapped and flat items."""
    for item in annotations:
        if isinstance(item, dict):
            yield item
        else:
            yield from item


def group_sis(sis: dict) -> list[RawStory]:
    """Step 1: flat SIS annotation list → ordered stories.

    Stories keep the order in which their ``story_id`` first appears in the file;
    photos inside a story are sorted by ``worker_arranged_photo_order``. Raises
    ``ValueError`` if an annotation has no ``album_id`` or the annotations of one story
    name more than one ``album_id`` (0 such cases in the real train/val/test files).
    Every sentence goes through :func:`repair_mojibake`, and then through
    :func:`mark_bare_placeholders` if it has an ``original_text``.
    """
    by_story: dict[str, list[dict]] = defaultdict(list)
    for ann in _flatten(sis["annotations"]):
        by_story[str(ann["story_id"])].append(ann)

    n_marked = n_unaligned = n_repaired = 0
    still_broken: list[str] = []

    def sentence(ann: dict) -> str:
        nonlocal n_marked, n_unaligned, n_repaired
        text = repair_mojibake(ann[TEXT_FIELD].strip())
        n_repaired += text != ann[TEXT_FIELD].strip()
        if _STILL_BROKEN_RE.search(text):
            still_broken.append(str(ann["story_id"]))
        original = ann.get("original_text")
        if not original:
            return text
        marked, ok = mark_bare_placeholders(text, original)
        n_unaligned += not ok
        n_marked += marked.count("[location]") + marked.count("[organization]")
        n_marked -= text.count("[location]") + text.count("[organization]")
        return marked

    stories = []
    for story_id, anns in by_story.items():
        anns.sort(key=lambda a: int(a["worker_arranged_photo_order"]))
        if any(a.get("album_id") in (None, "") for a in anns):
            raise ValueError(f"VIST story {story_id} has an annotation without album_id")
        albums = sorted({str(a["album_id"]) for a in anns})
        if len(albums) != 1:
            raise ValueError(f"VIST story {story_id} spans {len(albums)} albums: {albums}")
        stories.append(
            RawStory(
                story_id=story_id,
                photo_ids=[str(a["photo_flickr_id"]) for a in anns],
                sentences=[sentence(a) for a in anns],
                album_id=albums[0],
            )
        )
    log.info(
        "VIST SIS: %d bare location/organization words marked as placeholders; "
        "%d sentences left unchanged because the line-up with original_text disagreed",
        n_marked,
        n_unaligned,
    )
    log.info("VIST SIS: broken characters repaired in %d sentences", n_repaired)
    if still_broken:
        log.warning("VIST SIS: characters still broken in stories %s", still_broken)
    return stories


def per_photo_text(path: Path) -> dict[str, str]:
    """Step 5: ``photo_flickr_id`` → description from a DII or DIS file ({} if absent).

    If a photo has several descriptions, the first one in the file is kept.
    """
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    texts: dict[str, str] = {}
    for ann in _flatten(data["annotations"]):
        texts.setdefault(str(ann["photo_flickr_id"]), ann[TEXT_FIELD].strip())
    return texts


def _aligned(photo_ids: list[str], texts: dict[str, str]) -> list[str]:
    """Per-photo texts in story order, placeholders rewritten.

    All or nothing, because the schema wants ``[]`` or exactly one text per image.
    """
    out = [rewrite_placeholders(texts.get(pid, "")) for pid in photo_ids]
    return out if all(out) else []


def build_records(
    stories: list[RawStory],
    *,
    split: str,
    raw_image_dir: Path,
    out_image_dir: Path,
    max_image_side: int,
    dii: dict[str, str] | None = None,
    dis: dict[str, str] | None = None,
) -> tuple[list[StoryRecord], dict[str, int]]:
    """Steps 2–5: return ``(records, drop_counts)``; log how many stories were dropped and why.

    A story is dropped as a whole (``drop_counts`` says why) if it has a bad number of
    photos, no text, an empty sentence, or any photo that is missing or cannot be decoded.
    If a story has both missing and broken photos, it counts as ``missing_image``.
    Images are only resized for stories that are kept.
    """
    dii = dii or {}
    dis = dis or {}
    drops = dict.fromkeys(DROP_REASONS, 0)
    photo_status: dict[str, Path | str] = {}  # photo id -> valid raw path, or drop reason

    def check(photo_id: str) -> Path | str:
        if photo_id not in photo_status:
            raw = find_image(raw_image_dir, photo_id)
            if raw is None:
                photo_status[photo_id] = "missing_image"
            elif not is_valid_image(raw):
                photo_status[photo_id] = "broken_image"
            else:
                photo_status[photo_id] = raw
        return photo_status[photo_id]

    records: list[StoryRecord] = []
    for story in stories:
        if not MIN_IMAGES <= len(story.photo_ids) <= MAX_IMAGES:
            drops["bad_length"] += 1
            continue
        if not any(story.sentences):
            drops["empty_story"] += 1
            continue
        if not all(story.sentences):
            drops["empty_sentence"] += 1
            continue
        text = detokenize(rewrite_story_placeholders(" ".join(story.sentences)))
        checks = [check(pid) for pid in story.photo_ids]
        failed = {c for c in checks if isinstance(c, str)}
        if failed:
            # "missing_image" wins: it means the download is incomplete (blocks dev-200 lists).
            drops["missing_image" if "missing_image" in failed else "broken_image"] += 1
            continue

        images = []
        for pid, raw in zip(story.photo_ids, checks, strict=True):
            dst = out_image_dir / f"{pid}.jpg"
            resize_long_side(raw, dst, max_side=max_image_side, upright=pid not in KEEP_ORIENTATION)
            images.append(dst.as_posix())
        records.append(
            StoryRecord(
                id=story.story_id,
                dataset="vist",
                split=split,
                images=images,
                story=text,
                dis=_aligned(story.photo_ids, dis),
                dii=_aligned(story.photo_ids, dii),
            )
        )

    log.info(
        "VIST %s: kept %d of %d stories (%d with DII), dropped %s",
        split,
        len(records),
        len(stories),
        sum(bool(r.dii) for r in records),
        drops,
    )
    return records, drops


def _write_id_lists(
    cfg: ExperimentConfig,
    split: str,
    records: list[StoryRecord],
    drops: dict[str, int],
    album_of: dict[str, str],
) -> None:
    """Committed id lists (seed ``cfg.experiment.seed``), at most one story per album.

    * val: ``vist_val_dev<N>``, N = ``data.dev_subset_size`` stories from N different
      albums, for prompt tuning.
    * test: ``vist_test_<n>``, one story per album (n = 1010 on our images): the final
      test list. The 5 stories of an album use photos of the same event; one is enough.
      An existing ``vist_test_<n>`` is kept, never replaced by one with another size.
    * train: no list.

    Every committed list of the split is checked first: raises if a listed story was not
    built (e.g. one of its images is missing or broken).
    """
    built = {r.id for r in records}
    check_committed_lists(cfg.data.splits_dir, "vist", split, built, drops)
    if split not in ("val", "test"):
        return
    seed = cfg.experiment.seed
    per_album = one_per_group(built, album_of, seed)
    if split == "val":
        size = cfg.data.dev_subset_size
        if len(per_album) < size:
            log.warning("VIST val: only %d albums, so the dev list is smaller", len(per_album))
        path = subset_path(cfg.data.splits_dir, "vist", "val", size)
        ensure_id_list(path, sample_ids(per_album, size, seed), built, drops)
    else:
        ids = sorted(per_album, key=lambda i: (len(i), i))
        ensure_count_list(cfg.data.splits_dir, "vist", "test", ids, built, drops)


def prepare(cfg: ExperimentConfig, split: str) -> Path:
    """Run steps 1–6 for one split; return the written JSONL path.

    Fails (and writes nothing) if the split's raw image folder is missing or no story
    could be built, so a bad run never replaces a good JSONL with an empty one.
    """
    raw_dir = Path(cfg.data.raw_dir) / "vist"
    sis_path = raw_dir / "sis" / f"{split}.story-in-sequence.json"
    if not sis_path.is_file():
        raise FileNotFoundError(f"{sis_path} not found; see data/README.md to download VIST")
    raw_image_dir = raw_dir / "images" / split
    if not raw_image_dir.is_dir():
        raise FileNotFoundError(
            f"{raw_image_dir} not found; download the VIST {split} images first "
            "(or run only the splits you have, e.g. --split val)"
        )
    with sis_path.open(encoding="utf-8") as f:
        stories = group_sis(json.load(f))

    records, drops = build_records(
        stories,
        split=split,
        raw_image_dir=raw_image_dir,
        out_image_dir=Path(cfg.data.image_dir) / "vist" / split,
        max_image_side=cfg.data.max_image_side,
        dii=per_photo_text(raw_dir / "dii" / f"{split}.description-in-isolation.json"),
        dis=per_photo_text(raw_dir / "dis" / f"{split}.description-in-sequence.json"),
    )
    out_path = Path(cfg.data.jsonl_dir) / f"vist_{split}.jsonl"
    if not records:
        raise RuntimeError(
            f"VIST {split}: no stories were built (dropped {drops}); "
            f"is {raw_image_dir} complete? {out_path} was not changed."
        )
    n = write_jsonl(out_path, records)
    log.info("VIST %s: wrote %d records to %s", split, n, out_path)

    album_of = {s.story_id: s.album_id for s in stories}
    write_groups(
        groups_path(cfg.data.jsonl_dir, "vist", split), {r.id: album_of[r.id] for r in records}
    )
    _write_id_lists(cfg, split, records, drops, album_of)
    return out_path
