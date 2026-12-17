"""Image checks and resizing shared by all dataset loaders."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PIL import Image, UnidentifiedImageError

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff")

EXIF_ORIENTATION = 0x0112
_QUARTER_TURNS = {6: Image.Transpose.ROTATE_270, 8: Image.Transpose.ROTATE_90}


def find_image(directory: Path, stem: str) -> Path | None:
    """Return ``directory/<stem>.<ext>`` for the first known extension that exists."""
    for ext in IMAGE_EXTENSIONS:
        for cand in (directory / f"{stem}{ext}", directory / f"{stem}{ext.upper()}"):
            if cand.is_file():
                return cand
    return None


def is_valid_image(path: Path) -> bool:
    """True if PIL can fully decode the file.

    Truncated, corrupt, empty and too-large files (PIL's decompression-bomb limit) fail.
    """
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() leaves the image unusable; reopen and decode
            im.load()
            return im.width > 0 and im.height > 0
    except Image.DecompressionBombError:
        log.warning("%s is too large to decode safely; treating it as broken", path)
        return False
    except (OSError, UnidentifiedImageError, ValueError, SyntaxError):
        return False


def upright_turn(im: Image.Image) -> Image.Transpose | None:
    """The turn that shows ``im`` upright, read from its EXIF orientation tag, or None.

    * 3 (upside down): turn by 180 degrees.
    * 6 or 8 (quarter turn): turn only if the stored photo is landscape. Many Flickr photos are
      already turned upright but keep the old tag; a quarter turn would lay them on their side.
      In VIST val / test this was true for all 21 tagged portrait photos, and turning the 56
      tagged landscape photos was right for all but one (``vist.KEEP_ORIENTATION``).
    * any other value (1, mirrored, broken): no turn.
    """
    try:
        tag = im.getexif().get(EXIF_ORIENTATION)
    except (OSError, SyntaxError, ValueError):  # unreadable EXIF block: show it as stored
        return None
    if tag == 3:
        return Image.Transpose.ROTATE_180
    if tag in _QUARTER_TURNS and im.width > im.height:
        return _QUARTER_TURNS[tag]
    return None


def _output_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Size after scaling the long side to ``max_side`` (never upscales)."""
    scale = max_side / max(width, height)
    if scale >= 1:
        return width, height
    return max(1, round(width * scale)), max(1, round(height * scale))


def _is_up_to_date(src: Path, dst: Path, max_side: int, upright: bool) -> bool:
    """True if ``dst`` decodes fully and has the size a fresh resize of ``src`` gives.

    A photo turned by 180 degrees keeps its size, so it is never taken as up to date.
    """
    if not is_valid_image(dst):
        return False
    with Image.open(src) as im_src, Image.open(dst) as im_dst:
        turn = upright_turn(im_src) if upright else None
        if turn == Image.Transpose.ROTATE_180:
            return False
        w, h = im_src.size
        if turn is not None:
            w, h = h, w
        return im_dst.size == _output_size(w, h, max_side)


def resize_long_side(
    src: Path, dst: Path, max_side: int = 448, quality: int = 90, *, upright: bool = True
) -> Path:
    """Write ``src`` as RGB JPEG to ``dst`` with its long side ≤ ``max_side`` (never upscales).

    With ``upright`` the photo is first turned as :func:`upright_turn` says (``dst`` has no
    EXIF tag, so every reader shows it the same way). An existing ``dst`` is reused only if it
    decodes fully and has exactly the size a fresh resize gives; otherwise it is redone. The
    image is written to a temp file and then moved into place, so a crash never leaves a
    half-written ``dst``.
    """
    if dst.exists() and _is_up_to_date(src, dst, max_side, upright):
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        with Image.open(src) as im:
            turn = upright_turn(im) if upright else None
            im = im.convert("RGB")
            if turn is not None:
                im = im.transpose(turn)
            size = _output_size(*im.size, max_side)
            if size != im.size:
                im = im.resize(size, Image.LANCZOS)
            im.save(tmp, format="JPEG", quality=quality)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst
