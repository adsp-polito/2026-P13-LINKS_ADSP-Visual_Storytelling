"""Choose the VIST train stories for LoRA: 1,000 main stories and a reserve.  **Owner: Parsa.**

    python data/choose_vist_train.py

Needs only the SIS files (``data/raw/vist/sis/``), no images, so the choice is fixed before the
image parts are downloaded. Writes ``data/splits/vist_train_candidates.tsv`` (committed) with the
columns ``story_id``, ``event_type``, ``role`` (``main`` / ``reserve``) and ``order``.

Why not simply one image part: VIST cut its 13 train parts in the order of the SIS file, which is
sorted by event type. ``train_split.10`` has complete stories of only 5 of the 69 event types.

Rules:

* every event type gets its share of full VIST train (counted in albums), at least 1 story;
* one story per album, at most ``MAX_PER_OWNER`` albums per photographer;
* no album, photographer or photo of val or test;
* five different photos, none of them a video frame or "all rights reserved" (licence 0);
* not story 6890, which has a broken character in the source.

Reserve: ``RESERVE_SHARE`` per event type, at least ``MIN_RESERVE`` where the type has enough
albums. A main story whose photos turn out to be missing is replaced by the reserve story of the
same event type with the lowest ``order``. Unusable stories (Flickr's "no longer available"
image, broken files) can come together in one event type (2 main ``party`` and 2 main
``amusement_park`` stories in the real image parts), so a small reserve is not enough. If an
event type has no complete reserve story left, its slot stays empty and the final list is a bit
shorter than 1,000.

The file is a ``.tsv`` on purpose: ``p13-prepare`` reads every ``vist_train_*.txt`` in
``data/splits/`` and stops if a listed story cannot be built. The final list will be
``vist_train_1000.txt``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from p13.common.config import DEFAULT_SEED
from p13.data.vist import RawStory, group_sis

TARGET = 1000
RESERVE_SHARE = 0.30
MIN_RESERVE = 3
MAX_PER_OWNER = 3
SKIP_STORIES = frozenset({"6890"})
ALL_RIGHTS_RESERVED = "0"
COLUMNS = ("story_id", "event_type", "role", "order")


@dataclass(frozen=True)
class Candidate:
    story_id: str
    event_type: str
    role: str  # "main" or "reserve"
    order: int  # 1, 2, ... within event type and role


def quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` in proportion to ``sizes`` (largest remainder), at least 1 each."""
    if total < len(sizes):
        raise ValueError(f"{total} stories are not enough for {len(sizes)} event types")
    n = sum(sizes.values())
    exact = {t: total * size / n for t, size in sizes.items()}
    out = {t: max(1, math.floor(x)) for t, x in exact.items()}
    # Sort by what is still missing: a type already raised to 1 has out > exact, so it comes last.
    by_rest = sorted(out, key=lambda t: (out[t] - exact[t], t))
    for t in by_rest[: max(0, total - sum(out.values()))]:
        out[t] += 1
    # Only if many tiny types were raised to 1: take the surplus from the largest types.
    while sum(out.values()) > total:
        out[max(out, key=lambda t: (out[t], t))] -= 1
    return out


def eval_groups(splits: Iterable[dict]) -> tuple[set[str], set[str], set[str]]:
    """Album ids, photographers and photo ids used by the stories of ``splits`` (val, test)."""
    albums: set[str] = set()
    owners: set[str] = set()
    photos: set[str] = set()
    for sis in splits:
        owner = {str(a["id"]): a["owner"] for a in sis["albums"]}
        for story in group_sis(sis):
            albums.add(story.album_id)
            owners.add(owner[story.album_id])
            photos.update(story.photo_ids)
    return albums, owners, photos


def skip_reason(
    story: RawStory,
    images: dict[str, dict],
    owner: str,
    used: tuple[set[str], set[str], set[str]],
) -> str:
    """Why ``story`` cannot be chosen; ``""`` if it can. ``used`` is from :func:`eval_groups`."""
    albums, owners, photos = used
    info = [images.get(p) for p in story.photo_ids]
    if len(story.photo_ids) != 5 or len(set(story.photo_ids)) != 5:
        return "not five different photos"
    if story.story_id in SKIP_STORIES or not all(story.sentences):
        return "broken or empty text"
    if any(i is None for i in info):
        return "photo not in the image list"
    if any(i["media"] != "photo" for i in info):
        return "video frame"
    if any(str(i["license"]) == ALL_RIGHTS_RESERVED for i in info):
        return "all rights reserved"
    if story.album_id in albums or photos & set(story.photo_ids):
        return "album or photo in val/test"
    if owner in owners:
        return "photographer in val/test"
    return ""


def choose(
    train: dict, evals: Iterable[dict], total: int = TARGET, seed: int = DEFAULT_SEED
) -> tuple[list[Candidate], Counter]:
    """Return the candidates (main first, then reserve) and the counts of skipped stories.

    Raises ``ValueError`` if an event type cannot fill its main quota. Deterministic: the input
    is sorted first, and rare event types choose first, so the photographer limit never takes
    their few albums.
    """
    event = {str(a["id"]): a["vist_label"] for a in train["albums"]}
    owner = {str(a["id"]): a["owner"] for a in train["albums"]}
    images = {str(i["id"]): i for i in train["images"]}
    used = eval_groups(evals)
    skipped: Counter = Counter()
    usable: dict[str, list[str]] = defaultdict(list)
    stories = group_sis(train)
    for s in stories:
        reason = skip_reason(s, images, owner[s.album_id], used)
        if reason:
            skipped[reason] += 1
        else:
            usable[s.album_id].append(s.story_id)

    sizes = Counter(event[a] for a in {s.album_id for s in stories})
    main = quotas(sizes, total)
    reserve = {t: max(MIN_RESERVE, math.ceil(RESERVE_SHARE * q)) for t, q in main.items()}
    rng = random.Random(seed)
    albums_of: dict[str, list[str]] = defaultdict(list)
    for a in sorted(usable):
        albums_of[event[a]].append(a)
    queue = {t: rng.sample(albums_of[t], len(albums_of[t])) for t in sorted(albums_of)}

    per_owner: Counter = Counter()
    out: list[Candidate] = []
    for role, need in (("main", main), ("reserve", reserve)):
        for t in sorted(main, key=lambda t: (sizes[t], t)):
            taken, left = 0, []
            for a in queue.get(t, []):
                if taken < need[t] and per_owner[owner[a]] < MAX_PER_OWNER:
                    taken += 1
                    per_owner[owner[a]] += 1
                    out.append(Candidate(rng.choice(sorted(usable[a])), t, role, taken))
                else:
                    left.append(a)
            queue[t] = left
            if role == "main" and taken < need[t]:
                raise ValueError(f"event type {t}: only {taken} of {need[t]} main stories")
    out.sort(key=lambda c: (c.role != "main", c.event_type, c.order))
    return out, skipped


def to_tsv(candidates: list[Candidate]) -> str:
    rows = [COLUMNS, *((c.story_id, c.event_type, c.role, str(c.order)) for c in candidates)]
    return "".join("\t".join(row) + "\n" for row in rows)


def write_once(path: Path, text: str) -> None:
    """Write ``path``; an existing file is kept, and it is an error if it would change."""
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{path} exists with another choice; a committed list never changes")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--sis-dir", type=Path, default=Path("data/raw/vist/sis"))
    ap.add_argument("--out", type=Path, default=Path("data/splits/vist_train_candidates.tsv"))
    args = ap.parse_args(argv)
    train, val, test = (
        json.loads((args.sis_dir / f"{s}.story-in-sequence.json").read_text(encoding="utf-8"))
        for s in ("train", "val", "test")
    )
    candidates, skipped = choose(train, [val, test], total=TARGET)
    write_once(args.out, to_tsv(candidates))
    roles = Counter(c.role for c in candidates)
    types = {c.event_type for c in candidates if c.role == "main"}
    print(f"skipped stories: {dict(skipped)}")
    print(f"{args.out}: {roles['main']} main, {roles['reserve']} reserve, {len(types)} event types")
    return 0


if __name__ == "__main__":
    sys.exit(main())
