"""VWP (Visual Writing Prompts) → unified JSONL.  **Owner: Parsa.**

Source: VWP v2.1 on Hugging Face (``tonyhong/vwp``); see ``data/README.md``.
Expected raw layout (``python data/download_vwp.py --split val`` creates it)::

    data/raw/vwp/vwp_v2.1_{train,val,test}.csv
    data/raw/vwp/images/{train,val}/<image_key>.jpg    e.g. tt0047396_0010_0_shot_0667_img_0.jpg

Pipeline for :func:`prepare`:

1. Read the CSV (:func:`read_csv`): one story per row. Its images are the row's own
   ``link0..k`` in that order (writers picked different shots of the same scene).
2. Story text = ``anonymised_story`` (lower-cased and tokenised, like VIST ``text``),
   with character names the anonymiser missed masked (:func:`mask_leaked_names`: its own
   placeholder for that name if the same story shows it, else "a person") and numbered
   placeholders rewritten (:func:`rewrite_placeholders`), then PTB tokenisation undone
   (``text.detokenize``: "does n't" -> "doesn't", "home ." -> "home.").
3. Drop a whole story if (train only) it uses a shot that is also in val: same movie and
   shot number, read from the val CSV (:func:`shots_of`), so training never sees a frame
   of the val/test stories; if its links do not match ``img_id_list`` and the text
   segments (same count, no gaps),
   if it repeats an earlier story, if it has a bad number of images, no text, or any
   image that is missing or cannot be decoded (``drop_counts`` says why).
4. Resize images to long side ≤ ``cfg.data.max_image_side`` into ``data/images/vwp/<split>/``.
5. Write ``data/processed/vwp_<split>.jsonl``, ``vwp_<split>_groups.tsv`` (id -> scene,
   for the cluster bootstrap in eval), ``vwp_<split>_movies.tsv`` (id -> movie, the CSV
   ``imdb_id``), ``vwp_<split>_characters.tsv`` (id -> the CSV character names, for the
   hallucination check in eval; :func:`characters_path`; these two list every CSV story, also
   the dropped ones, because the names of a movie don't depend on its images) and the
   committed id lists, with
   no movie in two sets (VWP itself splits by scene, not by movie): **test** =
   ``vwp_val_791`` (VWP val, one story per image sequence), **validation** =
   ``vwp_train_dev200`` (one story per scene, from a few train movies that are not in val)
   and **train** = ``vwp_train_<n>`` (every kept story of the other train movies that are
   not in val). See :func:`_write_id_lists`.

The test split is blind (the CSV has images but no stories), so :func:`prepare` refuses it.
"""

from __future__ import annotations

import ast
import csv
import difflib
import logging
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from p13.common.config import ExperimentConfig
from p13.common.jsonl import write_jsonl
from p13.common.schema import MAX_IMAGES, MIN_IMAGES, StoryRecord
from p13.common.subset import (
    groups_path,
    read_ids,
    sample_ids,
    subset_file,
    subset_path,
    write_groups,
)
from p13.data.id_lists import (
    check_committed_lists,
    committed_lists,
    count_lists,
    ensure_count_list,
    ensure_id_list,
    one_per_group,
)
from p13.data.images import find_image, is_valid_image, resize_long_side
from p13.data.text import detokenize

log = logging.getLogger(__name__)

# Edit here if the team decides on different wording.
NOUNS: dict[str, str] = {
    "male": "man",
    "female": "woman",
    "location": "place",
    "organization": "organization",
    "person": "person",  # character names the VWP anonymiser missed
}
_ORDINALS = (
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
)
_PLACEHOLDER_RE = re.compile(r"\[(male|female|location|organization|person)(\d*)\]", re.IGNORECASE)

# Character names that are also English words in VWP stories (checked on train + val
# v2.1: each one is used as a normal word in stories where it is not a character name).
WORD_NAMES = frozenset(
    {
        "will",
        "guy",
        "judge",
        "rob",
        "art",
        "lake",
        "gay",
        "bill",
        "ward",
        "mark",
        "wolf",
        "nick",
        "ray",
        "dean",
        "grace",
        "frank",
        "dash",
        "marshall",
        "max",
        "mike",
        "billy",
        "scott",
        "mickey",
    }
)

# Image URLs end in <folder>/<shot file>, the folder being tt<imdb>_<scene>[_<n>]. The same
# shot can sit in two scene folders (270 shots in train), so local files are named after
# folder + file (unique for every URL), not after the shot alone.
_URL_RE = re.compile(r"/(tt\d+_[^/]*)/(shot_\d+_img_\d+)\.\w+$")
_EMPTY = ("", "{}")  # how the VWP CSV marks an empty cell
_MOVIE_RE = re.compile(r"tt\d+")  # CSV imdb_id, e.g. "tt0047396"
_N_LINKS, _N_CHARS = 10, 5

# Why a whole story can be dropped (keys of the ``drop_counts`` dict).
DROP_REASONS = (
    "val_overlap",  # first, so every train story that shares a shot with val is counted here
    "link_count_mismatch",
    "duplicate",
    "bad_length",
    "empty_story",
    "missing_image",
    "broken_image",
)


def csv_name(split: str) -> str:
    return f"vwp_v2.1_{split}.csv"


def _ordinal(rank: int) -> str:
    return _ORDINALS[rank] if rank < len(_ORDINALS) else f"no. {rank + 1}"


def rewrite_placeholders(text: str) -> str:
    """Replace numbered VWP placeholders (``[male0]``, ``[female1]`` ...) with noun phrases.

    One character of a kind: "a man", then "the man" (same as VIST).
    Several of a kind: "a man" / "another man" / "a third man" on first mention,
    then "the first man" / "the second man" / "the third man".
    """
    order: dict[str, list[str]] = defaultdict(list)
    for m in _PLACEHOLDER_RE.finditer(text):
        kind, idx = m.group(1).lower(), m.group(2)
        if idx not in order[kind]:
            order[kind].append(idx)
    seen: set[tuple[str, str]] = set()

    def sub(m: re.Match[str]) -> str:
        kind, idx = m.group(1).lower(), m.group(2)
        noun = NOUNS[kind]
        rank = order[kind].index(idx)
        first_mention = (kind, idx) not in seen
        seen.add((kind, idx))
        if first_mention:
            if rank == 0:
                return ("an " if noun[0] in "aeiou" else "a ") + noun
            return f"another {noun}" if rank == 1 else f"a {_ordinal(rank)} {noun}"
        return f"the {_ordinal(rank)} {noun}" if len(order[kind]) > 1 else f"the {noun}"

    return _PLACEHOLDER_RE.sub(sub, text)


def _name_re(name: str) -> re.Pattern[str]:
    """Whole-word, case-insensitive match of a name; a final dot is optional ("T.J.")."""
    core = re.escape(name.rstrip("."))
    return re.compile(rf"(?<!\w){core}\.?(?!\w)", re.IGNORECASE)


# Tokens of a lower-cased story, split the same way the VWP anonymiser splits its text, so
# that both versions of a story line up token by token: placeholders, titles ("dr.") and
# initials ("t.j", "t.j.", "w.") keep their dot; any other word does not ("around." ->
# "around" "."); "hasn't" -> "has" "n't"; clitics ("'s") and punctuation. Straight and
# curly apostrophes are both handled. Only used to line up two versions of a story.
_TOKEN_RE = re.compile(
    r"\[[a-z]+\d*\]"
    r"|(?:dr|mr|mrs|ms)\."
    r"|[a-z](?:\.[a-z])+\.?"
    r"|[a-z]\.(?!\w)"
    r"|[a-z0-9]+(?=n['\u2019]t)"
    r"|n['\u2019]t"
    r"|[a-z0-9]+"
    r"|['\u2019][a-z]+"
    r"|[^\w\s]"
)
_PERSON_PLACEHOLDER_RE = re.compile(r"\[(?:male|female)\d+\]")


def anonymiser_placeholder(name: str, original: str, anonymised: str) -> str | None:
    """The placeholder the VWP anonymiser used for ``name`` elsewhere in the same story.

    The anonymiser sometimes replaces a name in one sentence and misses it in another.
    Lining up the original and the anonymised story word by word (``difflib``) shows which
    ``[maleN]`` / ``[femaleN]`` stands where the original has the name. Returns it only if
    every such spot agrees on one placeholder, else ``None``.
    """
    orig = _TOKEN_RE.findall(original.lower())
    anon = _TOKEN_RE.findall(anonymised.lower())
    forms = {name.lower(), name.lower().rstrip(".")}
    votes: set[str] = set()
    matcher = difflib.SequenceMatcher(None, orig, anon, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            for o, a in zip(orig[i1:i2], anon[j1:j2], strict=True):
                if o in forms and _PERSON_PLACEHOLDER_RE.fullmatch(a):
                    votes.add(a)
    return votes.pop() if len(votes) == 1 else None


def _sentence_ends(name: str, anonymised: str, original: str) -> list[bool]:
    """For each match of ``name`` in ``anonymised``: does its final dot also end a sentence?

    In "grab T.J. T.J. was", the dot after the first "T.J." ends the sentence too, and the
    name pattern would swallow it. True if the match ends with "." and is followed by two
    spaces (VWP joins the per-shot texts with two spaces) or by the end of the text; or, when
    the name occurs as often in ``original`` as in ``anonymised``, if the same occurrence in
    ``original`` is followed by a capital letter or the end of the text.
    """
    pattern = _name_re(name)
    matches = list(pattern.finditer(anonymised))
    in_original = [
        bool(re.match(r"\s+[A-Z\"']|\s*$", original[m.end() :])) for m in pattern.finditer(original)
    ]
    same_count = len(in_original) == len(matches)
    ends = []
    for k, m in enumerate(matches):
        after = anonymised[m.end() :]
        if not m.group(0).endswith(".") or after.lstrip().startswith("."):
            ends.append(False)  # no dot swallowed, or a full stop is already there
            continue
        ends.append(after.startswith("  ") or not after.strip() or (same_count and in_original[k]))
    return ends


def mask_leaked_names(anonymised: str, names: list[str], original: str) -> str:
    """Replace character names the VWP anonymiser missed.

    * If the same story shows which placeholder the anonymiser used for the name
      (:func:`anonymiser_placeholder`), that placeholder is reused, so the character stays
      one person with the right gender.
    * Otherwise the name becomes ``[personN]`` ("a person").
    * A dot swallowed with a dotted name ("T.J.") is put back when it also ended a sentence.

    A name that is also an English word (``WORD_NAMES``) is replaced only if the original
    story never uses it in lower case; otherwise masking could break a normal word
    ("a guy"), so the name is kept.
    """
    leaked = []
    for name in names:
        if not name.rstrip(".").strip():
            continue  # a name like "." would match every word boundary
        pattern = _name_re(name)
        if not pattern.search(anonymised):
            continue
        low = name.lower().rstrip(".")
        if low in WORD_NAMES and re.search(rf"(?<!\w){re.escape(low)}(?!\w)", original):
            continue
        leaked.append((name, pattern))
    # Longer names first, so "Alan" is not half-replaced by the pattern for "Al".
    leaked.sort(key=lambda x: len(x[0]), reverse=True)
    n_person = 0
    for name, pattern in leaked:
        placeholder = anonymiser_placeholder(name, original, anonymised)
        if placeholder is None:
            placeholder = f"[person{n_person}]"
            n_person += 1
        ends = iter(_sentence_ends(name, anonymised, original))
        anonymised = pattern.sub(
            lambda m, p=placeholder, e=ends: p + (" ." if next(e) else ""), anonymised
        )
    return anonymised


def story_text(anonymised: str, names: list[str], original: str) -> str:
    """Final story text: leaked names masked, placeholders rewritten, then detokenised."""
    return detokenize(rewrite_placeholders(mask_leaked_names(anonymised, names, original))).strip()


def image_key(url: str) -> str:
    """``.../tt0047396_0010_0/shot_0667_img_0.jpg`` → ``tt0047396_0010_0_shot_0667_img_0``."""
    m = _URL_RE.search(url)
    if m is None:
        raise ValueError(f"unexpected VWP image URL: {url}")
    return "_".join(m.groups())


# (movie id, shot number), e.g. ("tt0047396", "0667"). VWP cuts a movie into scenes in more
# than one way, so one shot can sit in a train scene and a val scene under two folder names.
Shot = tuple[str, str]
_KEY_SHOT_RE = re.compile(r"^(tt\d+)_.*_shot_(\d+)_img_\d+$")  # from image_key
_LISTED_SHOT_RE = re.compile(r"^(tt\d+)_(\d+)_\d+$")  # img_id_list entry "tt0047396_0667_0"


@dataclass(frozen=True)
class RawStory:
    story_id: str
    scene_id: str
    image_keys: tuple[str, ...]  # one per link0..k, in that order (see image_key)
    urls: tuple[str, ...]
    n_listed: int  # len(img_id_list)
    n_texts: int  # non-empty text0..9 segments (one per shot)
    text: str  # final story text (see story_text)
    aligned: bool = True  # links and texts both fill slots 0..n-1 with no gap
    listed_shots: frozenset[Shot] = frozenset()  # (movie, shot) of each img_id_list entry
    movie_id: str = ""  # CSV imdb_id, e.g. "tt0047396": the movie of every image
    characters: tuple[str, ...] = ()  # CSV char0..char4 as written, empty cells and repeats out


def read_csv(path: Path) -> list[RawStory]:
    """Step 1–2: one :class:`RawStory` per CSV row, in file order.

    Raises if two rows share a ``story_id``, because record ids must be unique per split,
    or if a row's ``imdb_id`` is not the movie of its image folders (``tt<imdb>_...``; they
    match on every row of VWP v2.1), because the id lists split the data by movie.
    """
    stories = []
    seen_ids: set[str] = set()
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            story_id = row["story_id"].strip()
            if story_id in seen_ids:
                raise ValueError(f"{path}: duplicate story_id {story_id!r}")
            seen_ids.add(story_id)
            link_slots = [i for i in range(_N_LINKS) if row[f"link{i}"].strip() not in _EMPTY]
            text_slots = [i for i in range(_N_LINKS) if row[f"text{i}"].strip()]
            urls = tuple(row[f"link{i}"].strip() for i in link_slots)
            keys = tuple(image_key(u) for u in urls)
            movie_id = row["imdb_id"].strip()
            folders = {m.group(1) for k in keys if (m := _KEY_SHOT_RE.match(k))}
            if not _MOVIE_RE.fullmatch(movie_id) or folders - {movie_id}:
                raise ValueError(
                    f"{path}: story {story_id!r} has imdb_id {movie_id!r} "
                    f"but images from {sorted(folders)}"
                )
            names = [c for i in range(_N_CHARS) if (c := row[f"char{i}"].strip()) not in _EMPTY]
            listed = [str(x) for x in ast.literal_eval(row["img_id_list"])]
            stories.append(
                RawStory(
                    story_id=story_id,
                    scene_id=row["scene_full_id"].strip(),
                    image_keys=keys,
                    urls=urls,
                    n_listed=len(listed),
                    n_texts=len(text_slots),
                    text=story_text(row["anonymised_story"], names, row["story"]),
                    aligned=link_slots == list(range(len(link_slots)))
                    and text_slots == list(range(len(text_slots))),
                    listed_shots=frozenset(
                        m.groups() for x in listed if (m := _LISTED_SHOT_RE.match(x))
                    ),
                    movie_id=movie_id,
                    characters=tuple(dict.fromkeys(names)),
                )
            )
    return stories


def shots_of(story: RawStory) -> set[Shot]:
    """Every (movie, shot) of ``story``, from its image keys and from ``img_id_list``.

    The image number is ignored on purpose: two frames of one shot look almost the same.
    """
    shots = set(story.listed_shots)
    for key in story.image_keys:
        if m := _KEY_SHOT_RE.match(key):
            shots.add((m.group(1), m.group(2)))
    return shots


def image_urls(stories: list[RawStory]) -> dict[str, str]:
    """Image key → URL for every image linked in ``stories`` (used by data/download_vwp.py)."""
    urls: dict[str, str] = {}
    for story in stories:
        for key, url in zip(story.image_keys, story.urls, strict=True):
            if urls.setdefault(key, url) != url:
                raise ValueError(f"image {key} has two URLs: {urls[key]} and {url}")
    return urls


def build_records(
    stories: list[RawStory],
    *,
    split: str,
    raw_image_dir: Path,
    out_image_dir: Path,
    max_image_side: int,
    exclude_shots: set[Shot] | frozenset[Shot] = frozenset(),
) -> tuple[list[StoryRecord], dict[str, int]]:
    """Steps 3–4: return ``(records, drop_counts)``; log how many stories were dropped and why.

    Checks run in ``DROP_REASONS`` order, so a story is counted under its first problem.
    A story that uses any shot in ``exclude_shots`` (the val shots, for train) is dropped as
    ``val_overlap``. For duplicates (same images and same text), the first story is kept.
    If a story has both missing and broken images, it counts as ``missing_image``.
    Images are only resized for stories that are kept.
    """
    drops = dict.fromkeys(DROP_REASONS, 0)
    seen: set[tuple[tuple[str, ...], str]] = set()
    status: dict[str, Path | str] = {}  # image key -> valid raw path, or drop reason

    def check(key: str) -> Path | str:
        if key not in status:
            raw = find_image(raw_image_dir, key)
            if raw is None:
                status[key] = "missing_image"
            elif not is_valid_image(raw):
                status[key] = "broken_image"
            else:
                status[key] = raw
        return status[key]

    records: list[StoryRecord] = []
    for story in stories:
        if exclude_shots and not exclude_shots.isdisjoint(shots_of(story)):
            drops["val_overlap"] += 1
            continue
        n = len(story.image_keys)
        if not story.aligned or n != story.n_listed or n != story.n_texts:
            drops["link_count_mismatch"] += 1
            continue
        key = (story.image_keys, story.text)
        if key in seen:
            drops["duplicate"] += 1
            continue
        seen.add(key)
        if not MIN_IMAGES <= n <= MAX_IMAGES:
            drops["bad_length"] += 1
            continue
        if not story.text:
            drops["empty_story"] += 1
            continue
        checks = [check(k) for k in story.image_keys]
        failed = {c for c in checks if isinstance(c, str)}
        if failed:
            # "missing_image" wins: it means the download is incomplete (blocks dev-200 lists).
            drops["missing_image" if "missing_image" in failed else "broken_image"] += 1
            continue

        images = []
        for k, raw in zip(story.image_keys, checks, strict=True):
            dst = out_image_dir / f"{k}.jpg"
            resize_long_side(raw, dst, max_side=max_image_side)
            images.append(dst.as_posix())
        records.append(
            StoryRecord(
                id=story.story_id, dataset="vwp", split=split, images=images, story=story.text
            )
        )

    log.info("VWP %s: kept %d of %d stories, dropped %s", split, len(records), len(stories), drops)
    return records, drops


def movies_path(jsonl_dir: str | Path, split: str) -> Path:
    """``<jsonl_dir>/vwp_<split>_movies.tsv``: story id -> movie (CSV ``imdb_id``).

    Same format as the groups file (``id<TAB>group`` header), so ``read_groups`` reads it.
    """
    return Path(jsonl_dir) / f"vwp_{split}_movies.tsv"


def characters_path(jsonl_dir: str | Path, split: str) -> Path:
    """``<jsonl_dir>/vwp_<split>_characters.tsv``: story id -> its character names.

    Names come from the CSV ``char0..char4`` as written (e.g. "Rick", "T.J.", or a title
    such as "Dr."), so eval can spot a movie character name the model invented. A line
    is ``id<TAB>name|name|...`` after an ``id<TAB>characters`` header; a story without
    names has an empty column. Read it with :func:`read_characters`.
    """
    return Path(jsonl_dir) / f"vwp_{split}_characters.tsv"


def write_characters(path: str | Path, characters: dict[str, tuple[str, ...]]) -> None:
    """Write :func:`characters_path` lines in the given order (like ``write_groups``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["id\tcharacters\n", *(f"{i}\t{'|'.join(n)}\n" for i, n in characters.items())]
    path.write_text("".join(lines), encoding="utf-8")


def read_characters(path: str | Path) -> dict[str, list[str]]:
    """Inverse of :func:`write_characters`; an empty column gives ``[]``."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "id\tcharacters":
        raise ValueError(f"{path}: expected an 'id<TAB>characters' header")
    out: dict[str, list[str]] = {}
    for line in lines[1:]:
        if not line:
            continue
        story_id, names = line.split("\t", 1)
        out[story_id] = names.split("|") if names else []
    return out


def pick_validation_movies(
    ids: set[str], movie_of: dict[str, str], scene_of: dict[str, str], n_scenes: int, seed: int
) -> set[str]:
    """Whole movies, in a seeded random order, until they hold at least ``n_scenes`` scenes.

    Movies are sorted before the shuffle, so the pick is deterministic. Raises if that would
    take every movie, because then nothing is left for the train list.
    """
    scenes: dict[str, set[str]] = defaultdict(set)
    for i in ids:
        scenes[movie_of[i]].add(scene_of[i])
    order = sorted(scenes)
    random.Random(seed).shuffle(order)
    picked: set[str] = set()
    n = 0
    for movie in order:
        if n >= n_scenes:
            break
        picked.add(movie)
        n += len(scenes[movie])
    if n < n_scenes or len(picked) == len(order):
        total = sum(len(s) for s in scenes.values())
        raise ValueError(
            f"not enough VWP train movies: {len(order)} movies with {total} scenes cannot "
            f"give {n_scenes} validation scenes and keep at least one movie for train"
        )
    return picked


def _check_movie_split(
    lists: dict[str, list[str]],
    train_name: str,
    samples: set[str],
    movie_of: dict[str, str],
    scene_of: dict[str, str],
    test_movies: set[str],
) -> None:
    """Raise unless the VWP train lists keep test, validation and train apart.

    ``lists`` maps each list name to its ids; ``train_name`` is the train list, ``samples``
    are smaller samples of it and every other list is a validation list. No list may have a
    story from a test movie, a sample may only have stories of the train list, and no
    validation list may share a movie or a scene with the train list.
    """
    train = lists[train_name]
    train_movies = {movie_of[i] for i in train}
    train_scenes = {scene_of[i] for i in train}
    for name, ids in sorted(lists.items()):
        movies = {movie_of[i] for i in ids}
        used = movies & test_movies
        if used:
            raise RuntimeError(
                f"{name} has stories from {len(used)} movie(s) of VWP val, our test set "
                f"(e.g. {min(used)}); delete it and run p13-prepare again"
            )
        if name == train_name:
            continue
        if name in samples:
            extra = set(ids) - set(train)
            if extra:
                raise RuntimeError(
                    f"{name} has {len(extra)} stories that are not in {train_name} "
                    f"(e.g. {min(extra)}); delete {name} and make it again"
                )
            continue
        shared_movies = movies & train_movies
        shared_scenes = {scene_of[i] for i in ids} & train_scenes
        if shared_movies or shared_scenes:
            raise RuntimeError(
                f"{name} and {train_name} share {len(shared_movies)} movie(s) and "
                f"{len(shared_scenes)} scene(s); delete {name} and run p13-prepare again"
            )


def _write_id_lists(
    cfg: ExperimentConfig,
    split: str,
    records: list[StoryRecord],
    drops: dict[str, int],
    scene_of: dict[str, str],
    movie_of: dict[str, str],
    test_movies: set[str],
) -> None:
    """Committed id lists (seed ``cfg.experiment.seed``), with no movie in two sets.

    * val: ``vwp_val_<n>``, one story per image sequence (n = 791 on VWP v2.1): the final
      **test** list. Several writers often told a story about the same shots; one is enough.
      An existing ``vwp_val_<n>`` is kept, never replaced by one with another size.
    * train: VWP splits by scene, not by movie (38 of the 42 val movies are also in train),
      so stories of ``test_movies`` (every movie in the val CSV) go into no list. From the
      other movies, whole movies are picked (:func:`pick_validation_movies`) until they hold
      N = ``data.dev_subset_size`` scenes: the **validation** list ``vwp_train_dev<N>``, one
      story per scene. Every kept story of the remaining movies is the **train** list
      ``vwp_train_<n>``, named by its size and kept like ``vwp_val_<n>``. If there are
      several, the largest is the train list and the others are samples of it
      (``vwp_train_1000``, from ``data/choose_vwp_train.py``).

    Every committed list of the split is checked first: raises if a listed story was not
    built (e.g. one of its images is missing or broken). For train, the lists as they will
    be after this run (committed files win) are checked with :func:`_check_movie_split`
    before anything is written, so an old dev list that is not movie-disjoint stops the run.
    """
    seed = cfg.experiment.seed
    splits_dir = cfg.data.splits_dir
    built = {r.id for r in records}
    check_committed_lists(splits_dir, "vwp", split, built, drops)
    if split != "train":
        sequence_of = {r.id: "\n".join(r.images) for r in records}
        ids = sorted(one_per_group(built, sequence_of, seed), key=lambda i: (len(i), i))
        ensure_count_list(splits_dir, "vwp", "val", ids, built, drops)
        return

    size = cfg.data.dev_subset_size
    pool = {i for i in built if movie_of[i] not in test_movies}
    val_movies = pick_validation_movies(pool, movie_of, scene_of, size, seed)
    val_pool = {i for i in pool if movie_of[i] in val_movies}
    dev_ids = sample_ids(one_per_group(val_pool, scene_of, seed), size, seed)
    train_pool = [i for i in pool if movie_of[i] not in val_movies]
    train_ids = sorted(train_pool, key=lambda i: (len(i), i))

    dev_path = subset_path(splits_dir, "vwp", "train", size)
    sized = sorted(count_lists(splits_dir, "vwp", "train"), key=lambda p: len(read_ids(p)))
    samples = {p.name for p in sized[:-1]}
    new_train_path = subset_file(splits_dir, "vwp", "train", str(len(train_ids)))
    train_path = sized[-1] if sized else new_train_path
    lists = {p.name: read_ids(p) for p in committed_lists(splits_dir, "vwp", "train")}
    lists.setdefault(dev_path.name, dev_ids)
    lists.setdefault(train_path.name, train_ids)
    _check_movie_split(lists, train_path.name, samples, movie_of, scene_of, test_movies)
    log.info(
        "VWP train lists: %d stories of %d val movies in no list; validation %d movies, "
        "%d scenes, %d stories (%d unused); train %d movies, %d stories",
        len(built) - len(pool),
        len({movie_of[i] for i in built} & test_movies),
        len(val_movies),
        len({scene_of[i] for i in val_pool}),
        len(dev_ids),
        len(val_pool) - len(dev_ids),
        len({movie_of[i] for i in train_ids}),
        len(train_ids),
    )
    ensure_count_list(splits_dir, "vwp", "train", train_ids, built, drops, samples)
    ensure_id_list(dev_path, dev_ids, built, drops)


def prepare(cfg: ExperimentConfig, split: str) -> Path:
    """Run steps 1–5 for one split; return the written JSONL path.

    Fails (and writes nothing) for the blind test split, if the CSV or the split's raw
    image folder is missing, or if no story could be built, so a bad run never replaces
    a good JSONL with an empty one.
    """
    if split == "test":
        raise ValueError("VWP test is blind (its CSV has no stories); use --split train or val")
    raw_dir = Path(cfg.data.raw_dir) / "vwp"
    csv_path = raw_dir / csv_name(split)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"{csv_path} not found; run: python data/download_vwp.py --split {split}"
        )
    raw_image_dir = raw_dir / "images" / split
    if not raw_image_dir.is_dir():
        raise FileNotFoundError(
            f"{raw_image_dir} not found; run: python data/download_vwp.py --split {split}"
        )
    exclude_shots: set[Shot] = set()
    test_movies: set[str] = set()
    if split == "train":
        val_csv = raw_dir / csv_name("val")
        if not val_csv.is_file():
            raise FileNotFoundError(
                f"{val_csv} not found: train drops every story that shares a shot with val "
                "and leaves the val movies out of its id lists; "
                "run: python data/download_vwp.py --split train"
            )
        val_stories = read_csv(val_csv)
        exclude_shots = set().union(*(shots_of(s) for s in val_stories))
        test_movies = {s.movie_id for s in val_stories}
    stories = read_csv(csv_path)
    records, drops = build_records(
        stories,
        split=split,
        raw_image_dir=raw_image_dir,
        out_image_dir=Path(cfg.data.image_dir) / "vwp" / split,
        max_image_side=cfg.data.max_image_side,
        exclude_shots=exclude_shots,
    )
    out_path = Path(cfg.data.jsonl_dir) / f"vwp_{split}.jsonl"
    if not records:
        raise RuntimeError(
            f"VWP {split}: no stories were built (dropped {drops}); "
            f"is {raw_image_dir} complete? {out_path} was not changed."
        )
    n = write_jsonl(out_path, records)
    log.info("VWP %s: wrote %d records to %s", split, n, out_path)

    scene_of = {s.story_id: s.scene_id for s in stories}
    movie_of = {s.story_id: s.movie_id for s in stories}
    write_groups(
        groups_path(cfg.data.jsonl_dir, "vwp", split), {r.id: scene_of[r.id] for r in records}
    )
    write_groups(movies_path(cfg.data.jsonl_dir, split), movie_of)
    write_characters(
        characters_path(cfg.data.jsonl_dir, split), {s.story_id: s.characters for s in stories}
    )
    _write_id_lists(cfg, split, records, drops, scene_of, movie_of, test_movies)
    return out_path
