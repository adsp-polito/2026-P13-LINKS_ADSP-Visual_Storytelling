"""Take the photos of our VIST train candidates out of the 13 image parts.  **Owner: Parsa.**

Run from the repo root, one mode at a time::

    python data/extract_vist_train.py --archive ~/Downloads/train_split.10.tar.gz
    python data/extract_vist_train.py --download [--parts 11 12]
    python data/extract_vist_train.py --finish

``--archive`` reads one part that is already on disk and never changes or deletes it.
``--download`` gets every part that is not done yet, one at a time: download, check, extract,
then delete the downloaded file. ``--finish`` runs after all parts and writes the final list.

Input: ``data/splits/vist_train_candidates.tsv`` (``choose_vist_train.py``), the SIS train file
and ``data/raw/vist/part_links.tsv`` (columns ``file``, ``bytes``, ``sha1``, ``drive_id``,
``resourcekey``; private, never commit it).

Output:

* ``data/raw/vist/images/train/<photo_id>.<ext>``: only good photos of the candidates. Broken
  files and Flickr's "no longer available" image are counted, but not written;
* ``data/raw/vist/train_extract/<part>.tsv``: one row per photo found in the part. It is written
  last, so this file means "part done";
* with ``--finish``: ``data/splits/vist_train_1000.txt``, ``vist_train_1000_events.tsv`` (our event
  types next to full train) and ``vist_train_1000_photos.tsv`` (album, part, date, SHA-256,
  licence; the album shows that no photo comes from a val or test album). ``date`` is the day of
  the extraction, so after a new extraction on another day ``--finish`` stops with "exists with
  other content" for the committed photo table even when every photo is the same.

A main story without five good photos is replaced by the next complete reserve story of the same
event type. If a type has no complete reserve left, its slot stays empty (as in
``choose_vist_train.py``) and the list is shorter: ``vist_train_<n>.txt`` with the real size.
Below ``MIN_STORIES`` nothing is written: the team decides.

Safe to stop and run again: finished parts are skipped, a download continues where it stopped,
and an existing photo is never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from dataclasses import astuple, dataclass, fields
from pathlib import Path, PurePosixPath

from p13.data.images import IMAGE_EXTENSIONS, find_image, is_valid_image
from p13.data.vist import RawStory, group_sis

MIN_STORIES = 500  # team rule: never train on fewer than about 500 stories
# Flickr's "This photo is no longer available" image: a valid JPEG, so only its hash shows it.
PLACEHOLDER_SHA256 = "e29a55808b2b6bb0681116206863eda419e5012384ed75bda880bf87e440676f"
TAR_FOLDER = ("images", "train")
PART_RE = re.compile(r"train_split\.(\d+)\.tar\.gz")
URL = (
    "https://drive.usercontent.google.com/download"
    "?id={drive_id}&export=download&confirm=t&resourcekey={resourcekey}"
)
GZIP_MAGIC = b"\x1f\x8b"
MAX_FAILURES = 5  # downloads in a row that bring no new bytes
SPARE_BYTES = 5_000_000_000  # disk space to leave free
LOG_EVERY = 2000  # files read


@dataclass(frozen=True)
class Part:
    file: str
    bytes: int
    sha1: str
    drive_id: str
    resourcekey: str

    @property
    def number(self) -> int:
        return int(PART_RE.fullmatch(self.file)[1])


@dataclass(frozen=True)
class Photo:
    photo_id: str
    part: str
    date: str  # day of the extraction
    sha256: str
    licence: str
    status: str  # "ok", "placeholder" or "broken"


@dataclass(frozen=True)
class Wanted:
    """The candidate stories and what we need to know about them."""

    candidates: list[dict[str, str]]  # rows of vist_train_candidates.tsv
    photos_of: dict[str, list[str]]  # story id -> its photo ids
    licence: dict[str, str]  # photo id -> Flickr licence code, for all needed photos
    album: dict[str, str]  # photo id -> VIST album id, for all needed photos
    albums_per_event: Counter  # full VIST train


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def to_tsv(header: list[str], rows: list[tuple]) -> str:
    return "".join("\t".join(map(str, row)) + "\n" for row in [header, *rows])


def write_once(path: Path, text: str) -> None:
    """Write ``path`` in one step; an existing file is kept, and must have the same content."""
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{path} exists with other content; it is never overwritten")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_parts(path: Path) -> list[Part]:
    parts = [Part(**{**row, "bytes": int(row["bytes"])}) for row in read_tsv(path)]
    for p in parts:
        if not PART_RE.fullmatch(p.file):
            raise ValueError(f"{path}: unexpected file name {p.file!r}")
    return parts


def load_wanted(candidates_tsv: Path, sis: dict) -> Wanted:
    candidates = read_tsv(candidates_tsv)
    stories: dict[str, RawStory] = {s.story_id: s for s in group_sis(sis)}
    photos_of = {c["story_id"]: stories[c["story_id"]].photo_ids for c in candidates}
    licence = {str(i["id"]): str(i["license"]) for i in sis["images"]}
    event = {str(a["id"]): a["vist_label"] for a in sis["albums"]}
    return Wanted(
        candidates=candidates,
        photos_of=photos_of,
        licence={p: licence[p] for photos in photos_of.values() for p in photos},
        album={
            p: stories[c["story_id"]].album_id for c in candidates for p in photos_of[c["story_id"]]
        },
        albums_per_event=Counter(event[a] for a in {s.album_id for s in stories.values()}),
    )


def check_archive(path: Path, part: Part) -> None:
    """Raise unless ``path`` has the official size and sha1."""
    size = path.stat().st_size
    if size != part.bytes:
        raise ValueError(f"{path} has {size} bytes, expected {part.bytes}")
    print(f"{part.file}: checking sha1 ...", flush=True)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha1").hexdigest()
    if digest != part.sha1:
        raise ValueError(f"{path} has sha1 {digest}, expected {part.sha1}")


def photo_name(member_name: str) -> tuple[str, str] | None:
    """``images/train/<photo_id>.<ext>`` -> ``(photo_id, ext)``; None for any other path."""
    path = PurePosixPath(member_name)
    ext = path.suffix.lower()
    if path.parts[:-1] != TAR_FOLDER or ext not in IMAGE_EXTENSIONS:
        return None
    return path.stem, ext


def save_photo(data: bytes, photo_id: str, ext: str, image_dir: Path) -> str:
    """Write one good photo and return its status. An existing file must have the same bytes."""
    if hashlib.sha256(data).hexdigest() == PLACEHOLDER_SHA256:
        return "placeholder"
    old = find_image(image_dir, photo_id)
    if old is not None:
        if old.read_bytes() != data:
            raise RuntimeError(f"{old} exists with other content; it is never overwritten")
        return "ok"
    tmp = image_dir / f".{photo_id}{ext}.tmp"
    try:
        tmp.write_bytes(data)
        if not is_valid_image(tmp):
            return "broken"
        os.replace(tmp, image_dir / f"{photo_id}{ext}")
        return "ok"
    finally:
        tmp.unlink(missing_ok=True)


def extract_part(
    archive: Path, part: Part, wanted: Wanted, image_dir: Path, state_dir: Path
) -> list[Photo]:
    """Check ``archive``, save the photos we need and mark the part as done."""
    # A part is only "done" for one set of photos: stop if the candidates changed in between.
    write_once(state_dir / "photo_ids.txt", "".join(f"{p}\n" for p in sorted(wanted.licence)))
    check_archive(archive, part)
    image_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().isoformat()
    found: dict[str, Photo] = {}
    size = 0
    with tarfile.open(archive, mode="r|gz") as tar:
        for n, member in enumerate(tar, start=1):
            if n % LOG_EVERY == 0:
                print(f"  {n} files read, {len(found)} needed photos found", flush=True)
            name = photo_name(member.name)
            if not member.isfile() or name is None or name[0] not in wanted.licence:
                continue
            photo_id, ext = name
            data = tar.extractfile(member).read()
            status = save_photo(data, photo_id, ext, image_dir)
            digest = hashlib.sha256(data).hexdigest()
            photo = Photo(photo_id, part.file, today, digest, wanted.licence[photo_id], status)
            if found.setdefault(photo_id, photo) != photo:
                raise RuntimeError(f"{archive} has two different files for photo {photo_id}")
            size += len(data)
    photos = sorted(found.values(), key=lambda p: p.photo_id)
    write_once(
        state_dir / f"{part.file}.tsv",
        to_tsv([f.name for f in fields(Photo)], [astuple(p) for p in photos]),
    )
    print_summary(part, photos, size, wanted)
    return photos


def print_summary(part: Part, photos: list[Photo], size: int, wanted: Wanted) -> None:
    status = Counter(p.status for p in photos)
    print(
        f"{part.file}: {len(photos)} needed files ({size / 1e6:.0f} MB): {status['ok']} good, "
        f"{status['placeholder']} placeholder, {status['broken']} broken"
    )
    here = {p.photo_id for p in photos}
    good = {p.photo_id for p in photos if p.status == "ok"}
    for role in ("main", "reserve"):
        ids = [c["story_id"] for c in wanted.candidates if c["role"] == role]
        ids = [i for i in ids if here & set(wanted.photos_of[i])]
        bad = [i for i in ids if not good.issuperset(wanted.photos_of[i])]
        print(f"  {role}: {len(ids) - len(bad)} of {len(ids)} stories complete; not: {bad}")


def download(part: Part, dst: Path) -> None:
    """Get ``part`` with curl. A half file is continued; stops after ``MAX_FAILURES``."""
    url = URL.format(drive_id=part.drive_id, resourcekey=part.resourcekey)
    cmd = ["curl", "--fail", "--location", "--continue-at", "-"]
    cmd += ["--speed-limit", "10000", "--speed-time", "60", "--output", str(dst), url]
    failures = 0
    while True:
        have = dst.stat().st_size if dst.exists() else 0
        if have == part.bytes:
            return
        if have > part.bytes:
            dst.unlink()
            raise RuntimeError(f"{part.file}: too many bytes; deleted it, run the command again")
        free = shutil.disk_usage(dst.parent).free
        if free < part.bytes - have + SPARE_BYTES:
            raise RuntimeError(f"{part.file}: only {free / 1e9:.0f} GB free on the disk")
        print(f"{part.file}: downloading, {have / 1e9:.1f} of {part.bytes / 1e9:.1f} GB here")
        sys.stdout.flush()
        # No check=True: its error message would show the private link.
        code = subprocess.run(cmd).returncode
        now = dst.stat().st_size if dst.exists() else 0
        if now:
            with dst.open("rb") as f:
                if f.read(2) != GZIP_MAGIC:
                    dst.unlink()
                    raise RuntimeError(
                        f"{part.file}: Google Drive sent a web page, not the archive "
                        "(daily limit?). Try again later"
                    )
        if now == part.bytes:
            return
        failures = 0 if now > have else failures + 1
        if failures == MAX_FAILURES:
            raise RuntimeError(f"{part.file}: download failed (curl exit code {code})")
        time.sleep(10 * (failures + 1))


def download_all(
    parts: list[Part], wanted: Wanted, part_dir: Path, image_dir: Path, state_dir: Path
) -> None:
    """Download, extract and delete each part that is not done yet, one at a time."""
    part_dir.mkdir(parents=True, exist_ok=True)
    for part in parts:
        if (state_dir / f"{part.file}.tsv").exists():
            print(f"{part.file}: already done")
            continue
        archive = part_dir / part.file
        download(part, archive)
        try:
            extract_part(archive, part, wanted, image_dir, state_dir)
        except ValueError:  # wrong sha1: continuing this file would never help
            archive.unlink()
            raise
        archive.unlink()
        print(f"{part.file}: done, deleted the downloaded file", flush=True)


def final_choice(wanted: Wanted, good: set[str]) -> tuple[list[str], list[str], Counter]:
    """Return the chosen story ids, one text line per replaced story, and the gaps per type."""
    queue: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in sorted(wanted.candidates, key=lambda c: int(c["order"])):
        queue[c["event_type"], c["role"]].append(c)

    def complete(c: dict) -> bool:
        return good.issuperset(wanted.photos_of[c["story_id"]])

    chosen, notes = [], []
    gaps: Counter = Counter()
    for event in sorted(wanted.albums_per_event):
        reserve = iter([c for c in queue[event, "reserve"] if complete(c)])
        for c in queue[event, "main"]:
            use = c if complete(c) else next(reserve, None)
            if use is None:
                gaps[event] += 1
                notes.append(f"{event}: {c['story_id']} has no replacement")
                continue
            if use is not c:
                notes.append(f"{event}: {c['story_id']} -> {use['story_id']}")
            chosen.append(use["story_id"])
    return sorted(chosen, key=lambda i: (len(i), i)), notes, gaps


def read_state(parts: list[Part], state_dir: Path) -> dict[str, Photo]:
    """All photos found, by id. A good copy wins if a photo is in two parts."""
    missing = [p.number for p in parts if not (state_dir / f"{p.file}.tsv").exists()]
    if missing:
        raise RuntimeError(f"these parts are not done yet: {missing}")
    photos: dict[str, Photo] = {}
    for part in parts:
        for row in read_tsv(state_dir / f"{part.file}.tsv"):
            photo = Photo(**row)
            if photo.photo_id not in photos or photo.status == "ok":
                photos[photo.photo_id] = photo
    return photos


def check_on_disk(photos: list[Photo], image_dir: Path) -> None:
    """Raise if a photo of the final list is gone or changed since the extraction."""
    for p in photos:
        path = find_image(image_dir, p.photo_id)
        if path is None or hashlib.sha256(path.read_bytes()).hexdigest() != p.sha256:
            raise RuntimeError(f"photo {p.photo_id} is missing or changed in {image_dir}")


def finish(
    parts: list[Part],
    wanted: Wanted,
    image_dir: Path,
    state_dir: Path,
    splits_dir: Path,
    minimum: int = MIN_STORIES,
) -> bool:
    """Write the final list and its two tables; False (nothing written) below ``minimum``."""
    write_once(state_dir / "photo_ids.txt", "".join(f"{p}\n" for p in sorted(wanted.licence)))
    photos = read_state(parts, state_dir)
    good = {i for i, p in photos.items() if p.status == "ok"}
    chosen, notes, gaps = final_choice(wanted, good)
    absent = len(wanted.licence.keys() - photos.keys())
    print(f"photos: {len(good)} good of {len(wanted.licence)} needed, {absent} in no part")
    print(f"main stories without five good photos: {len(notes)}")
    for note in notes:
        print(f"  {note}")
    if gaps:
        print(f"empty slots (no complete reserve left): {dict(gaps)}")
    total = len(chosen)
    if total < minimum:
        print(f"only {total} stories, fewer than {minimum}. Nothing written.")
        return False

    used = [photos[p] for p in sorted({p for i in chosen for p in wanted.photos_of[i]})]
    check_on_disk(used, image_dir)
    event = {c["story_id"]: c["event_type"] for c in wanted.candidates}
    ours = Counter(event[i] for i in chosen)
    n_albums = sum(wanted.albums_per_event.values())
    events = [
        (t, ours[t], f"{ours[t] / total:.4f}", n, f"{n / n_albums:.4f}")
        for t, n in sorted(wanted.albums_per_event.items())
    ]
    stem = f"vist_train_{total}"
    header = ["event_type", "our_stories", "our_share", "full_train_albums", "full_train_share"]
    write_once(splits_dir / f"{stem}_events.tsv", to_tsv(header, events))
    rows = [
        (p.photo_id, wanted.album[p.photo_id], p.part, p.date, p.sha256, p.licence) for p in used
    ]
    header = ["photo_id", "album_id", "part", "date", "sha256", "licence"]
    write_once(splits_dir / f"{stem}_photos.tsv", to_tsv(header, rows))
    write_once(splits_dir / f"{stem}.txt", "".join(f"{i}\n" for i in chosen))
    print(f"wrote {splits_dir / stem}.txt and its two tables")
    return True


def lock(state_dir: Path) -> io.TextIOWrapper:
    """Keep a second copy of this script from working on the same files."""
    state_dir.mkdir(parents=True, exist_ok=True)
    f = (state_dir / "lock").open("w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as err:
        f.close()
        raise RuntimeError("this script is already running in another terminal") from err
    return f


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path, help="extract one part that is already on disk")
    mode.add_argument("--download", action="store_true", help="download and extract the others")
    mode.add_argument("--finish", action="store_true", help="write the final list after all parts")
    ap.add_argument("--parts", type=int, nargs="+", help="with --download: only these numbers")
    ap.add_argument("--vist-dir", type=Path, default=Path("data/raw/vist"))
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    args = ap.parse_args(argv)
    if args.parts and not args.download:
        ap.error("--parts works only with --download")

    parts = read_parts(args.vist_dir / "part_links.tsv")
    unknown = set(args.parts or []) - {p.number for p in parts}
    if unknown:
        ap.error(f"unknown part numbers: {sorted(unknown)}")
    image_dir = args.vist_dir / "images" / "train"
    state_dir = args.vist_dir / "train_extract"
    with lock(state_dir):
        sis_path = args.vist_dir / "sis" / "train.story-in-sequence.json"
        sis = json.loads(sis_path.read_text(encoding="utf-8"))
        wanted = load_wanted(args.splits_dir / "vist_train_candidates.tsv", sis)
        print(f"{len(wanted.candidates)} candidate stories, {len(wanted.licence)} photos needed")
        if args.finish:
            return 0 if finish(parts, wanted, image_dir, state_dir, args.splits_dir) else 1
        if args.archive:
            archive = args.archive.expanduser()
            part = next((p for p in parts if p.file == archive.name), None)
            if part is None:
                ap.error(f"{archive.name} is not in part_links.tsv")
            if (state_dir / f"{part.file}.tsv").exists():
                print(f"{part.file}: already done")
                return 0
            extract_part(archive, part, wanted, image_dir, state_dir)
            return 0
        todo = [p for p in parts if not args.parts or p.number in args.parts]
        download_all(todo, wanted, args.vist_dir / "parts", image_dir, state_dir)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue", file=sys.stderr)
        sys.exit(130)
