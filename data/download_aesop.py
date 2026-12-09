"""Download AESOP v1.0 (JSON splits + clean 3-panel images) into data/raw/aesop/.

Run from the repo root with the venv active::

    python data/download_aesop.py
    python data/download_aesop.py --raw-dir ~/codes/data/adsp/aesop
    python data/download_aesop.py --delete-archives
    python data/download_aesop.py --skip-images

Downloads the official Adobe Research v1.0 release archives (`data.tar.gz` and
`previews.tar.gz`) into `<raw-dir>/archives/` via `.part` temp files, then extracts:

* From `data.tar.gz`: `train.json`, `test.json`, `character_names.json`, `objects.json`
  (skips raw cliparts and 7,000 `scene.json` folders).
* From `previews.tar.gz`: only `image_renderings/<storyid>/<panel>` (clean 3-panel renders),
  skipping `previews/previews/` which has story text printed on the images.

Safe to stop and run again: existing archives and extracted files of matching byte size are
reused, and every write goes through a `.part` / `.tmp` file first.
AESOP is for non-commercial academic research only; never commit raw files (`data/README.md`).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import json
import os
import sys
import tarfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path, PurePosixPath

RELEASE_URL = "https://github.com/adobe-research/aesop/releases/download/v1.0/{name}"
DATA_ARCHIVE = "data.tar.gz"
PREVIEWS_ARCHIVE = "previews.tar.gz"
DATA_FILES = frozenset({"train.json", "test.json", "character_names.json", "objects.json"})
REQUIRED_DATA_FILES = frozenset({"train.json", "test.json"})
IMAGE_DIR_NAME = "image_renderings"
IMAGE_PREFIXES = frozenset({(), ("previews",), ("data",), ("data", "previews")})
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_RAW_DIR = Path("data/raw/aesop")
EXPECTED_SHA256: dict[str, str] = {
    DATA_ARCHIVE: "694ad33c2c054b981dd4dd1a511e91d863039a37bdb3bde31290ca17070ab4b8",
    PREVIEWS_ARCHIVE: "bc3b9aea8ea5039998efc0488b85734fec5bafcc3ffc62b8633f65167d766151",
}

CHUNK_SIZE = 1 << 20  # 1 MiB
LOG_EVERY_BYTES = 100 * CHUNK_SIZE  # 100 MiB
NETWORK_ERRORS = (OSError, http.client.HTTPException)


def clean_parts(member_name: str) -> tuple[str, ...] | None:
    """Normalise an archive path; reject absolute paths, `..`, and macOS metadata files."""
    pure = PurePosixPath(member_name)
    if pure.is_absolute():
        return None
    parts = tuple(p for p in pure.parts if p not in ("", "."))
    if not parts or ".." in parts:
        return None
    if any(p == "__MACOSX" or p.startswith("._") for p in parts):
        return None
    return parts


def data_target(member_name: str, raw_dir: Path) -> Path | None:
    """Destination for top-level JSON metadata files inside `data.tar.gz`, else None."""
    parts = clean_parts(member_name)
    if parts is None:
        return None
    if len(parts) == 1 and parts[0] in DATA_FILES:
        return raw_dir / parts[0]
    if len(parts) == 2 and parts[0] == "data" and parts[1] in DATA_FILES:
        return raw_dir / parts[1]
    return None


def image_target(member_name: str, raw_dir: Path) -> Path | None:
    """Destination for clean panel images under `image_renderings/`, else None."""
    parts = clean_parts(member_name)
    if parts is None or IMAGE_DIR_NAME not in parts:
        return None
    idx = parts.index(IMAGE_DIR_NAME)
    if parts[:idx] not in IMAGE_PREFIXES:
        return None
    tail = parts[idx + 1 :]
    if len(tail) < 2:
        return None
    if PurePosixPath(tail[-1]).suffix.lower() not in IMAGE_SUFFIXES:
        return None
    return raw_dir.joinpath(IMAGE_DIR_NAME, *tail)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 of `path` by streaming in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def check_sha256(name: str, digest: str) -> None:
    """Verify `digest` matches the pinned v1.0 release SHA-256 for `name`."""
    expected = EXPECTED_SHA256.get(name)
    if expected is not None and digest != expected:
        raise ValueError(
            f"{name} has SHA-256 {digest}, expected {expected}: "
            "archive is corrupted or the upstream release changed"
        )


def fetch(url: str, dst: Path, retries: int = 3, timeout: int = 120) -> str:
    """Stream `url` to `dst` via a `.part` file with retries; return SHA-256 hex digest."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            digest = hashlib.sha256()
            written = 0
            next_log = LOG_EVERY_BYTES
            with urllib.request.urlopen(url, timeout=timeout) as response:
                header_len = response.headers.get("Content-Length")
                expected_len = int(header_len) if header_len and header_len.isdigit() else None
                with tmp.open("wb") as out:
                    while chunk := response.read(CHUNK_SIZE):
                        out.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
                        if written >= next_log:
                            total_str = (
                                f" / {expected_len / 1e6:.0f} MB"
                                if expected_len is not None
                                else ""
                            )
                            print(f"  {dst.name}: {written / 1e6:.0f}{total_str} downloaded ...")
                            next_log += LOG_EVERY_BYTES
            if expected_len is not None and written != expected_len:
                raise http.client.IncompleteRead(b"", expected_len - written)
            hex_digest = digest.hexdigest()
            check_sha256(dst.name, hex_digest)
            os.replace(tmp, dst)
            return hex_digest
        except NETWORK_ERRORS as err:
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                raise
            print(f"  retry {attempt}/{retries - 1} for {dst.name} after {err!r}", file=sys.stderr)
            time.sleep(2 * attempt)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    raise AssertionError("unreachable")


def ensure_archive(name: str, archive_dir: Path) -> tuple[Path, str]:
    """Reuse existing archive in `archive_dir` or download it from the v1.0 GitHub release."""
    dst = archive_dir / name
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"reusing existing {dst} ({dst.stat().st_size / 1e6:.1f} MB), computing SHA-256 ...")
        digest = sha256_file(dst)
        try:
            check_sha256(name, digest)
        except ValueError as err:
            dst.unlink(missing_ok=True)
            raise ValueError(f"{err} (deleted corrupted {dst}; re-run to download again)") from err
        return dst, digest
    url = RELEASE_URL.format(name=name)
    print(f"downloading {url} -> {dst} ...")
    digest = fetch(url, dst)
    print(f"saved {dst.name} ({dst.stat().st_size / 1e6:.1f} MB, sha256={digest[:12]}...)")
    return dst, digest


def extract_selected(
    archive_path: Path,
    selector: Callable[[str, Path], Path | None],
    raw_dir: Path,
    progress_every: int = 2000,
) -> tuple[int, int]:
    """Stream `archive_path` and extract regular files matched by `selector`.

    Returns `(extracted_count, skipped_existing_count)`.
    """
    extracted = 0
    already_here = 0
    with tarfile.open(archive_path, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            dst = selector(member.name, raw_dir)
            if dst is None:
                continue
            if dst.is_file() and dst.stat().st_size == member.size:
                already_here += 1
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            try:
                with src, tmp.open("wb") as out:
                    while chunk := src.read(CHUNK_SIZE):
                        out.write(chunk)
                os.replace(tmp, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            extracted += 1
            if progress_every > 0 and extracted % progress_every == 0:
                print(f"  extracted {extracted} files from {archive_path.name} ...")
    return extracted, already_here


def write_sources(raw_dir: Path, info: dict[str, object]) -> None:
    """Atomically write `sources.json` recording archive URLs, hashes, and counts."""
    out = raw_dir / "sources.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)


def delete_archives(archive_dir: Path) -> int:
    """Remove downloaded `.tar.gz` bundles in `archive_dir` and return bytes freed."""
    freed = 0
    for name in (DATA_ARCHIVE, PREVIEWS_ARCHIVE):
        path = archive_dir / name
        if path.is_file():
            freed += path.stat().st_size
            path.unlink()
    if archive_dir.is_dir() and not any(archive_dir.iterdir()):
        archive_dir.rmdir()
    return freed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument(
        "--skip-images",
        action="store_true",
        help="download and extract only data.tar.gz JSON files (skip 1.7 GB previews.tar.gz)",
    )
    p.add_argument(
        "--delete-archives",
        action="store_true",
        help="delete archives/*.tar.gz after extraction to free 2.1 GB of disk space",
    )
    args = p.parse_args(argv)

    raw_dir = args.raw_dir.expanduser()
    archive_dir = raw_dir / "archives"
    start = time.monotonic()

    data_tar, data_sha = ensure_archive(DATA_ARCHIVE, archive_dir)
    print(f"extracting JSON metadata from {data_tar.name} ...")
    data_new, data_here = extract_selected(data_tar, data_target, raw_dir, progress_every=0)
    missing = sorted(name for name in REQUIRED_DATA_FILES if not (raw_dir / name).is_file())
    if missing:
        raise ValueError(f"{data_tar} did not contain required file(s): {missing}")
    print(f"JSON files ready: {data_new} extracted, {data_here} already here")

    sources: dict[str, object] = {
        "source": "AESOP v1.0 (Adobe Research, ICCV 2021, non-commercial academic use)",
        "downloaded": datetime.date.today().isoformat(),
        "data_archive": {
            "url": RELEASE_URL.format(name=DATA_ARCHIVE),
            "sha256": data_sha,
            "extracted": data_new,
            "already_here": data_here,
        },
    }

    if not args.skip_images:
        prev_tar, prev_sha = ensure_archive(PREVIEWS_ARCHIVE, archive_dir)
        print(f"extracting clean panel images ({IMAGE_DIR_NAME}/) from {prev_tar.name} ...")
        img_new, img_here = extract_selected(prev_tar, image_target, raw_dir)
        if img_new + img_here == 0:
            raise ValueError(f"no {IMAGE_DIR_NAME}/ images found inside {prev_tar}")
        print(f"panel images ready: {img_new} extracted, {img_here} already here")
        sources["previews_archive"] = {
            "url": RELEASE_URL.format(name=PREVIEWS_ARCHIVE),
            "sha256": prev_sha,
            "extracted_images": img_new,
            "already_here_images": img_here,
        }

    write_sources(raw_dir, sources)
    if args.delete_archives:
        freed = delete_archives(archive_dir)
        print(f"deleted archives in {archive_dir} (freed {freed / 1e6:.1f} MB)")
    print(f"done in {time.monotonic() - start:.0f} s -> {raw_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
