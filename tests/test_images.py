"""Tests for image checks and resizing (p13.data.images)."""

import logging
from pathlib import Path

import pytest
from PIL import Image, ImageOps

from p13.data import images
from p13.data.images import is_valid_image, resize_long_side


def _make(path: Path, size=(800, 400)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "red").save(path)
    return path


def test_too_large_image_is_invalid_and_logged(tmp_path, monkeypatch, caplog):
    src = _make(tmp_path / "big.jpg")  # 320k pixels
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # more than 2x the limit -> bomb
    with caplog.at_level(logging.WARNING):
        assert not is_valid_image(src)
    assert "too large" in caplog.text


def test_resize_redoes_half_written_image(tmp_path):
    src = _make(tmp_path / "src.jpg")
    good = _make(tmp_path / "good.jpg", (448, 224)).read_bytes()
    dst = tmp_path / "out" / "src.jpg"
    dst.parent.mkdir(parents=True)
    dst.write_bytes(good[: len(good) // 2])  # truncated, like a crash during save

    resize_long_side(src, dst, max_side=448)

    assert is_valid_image(dst)
    with Image.open(dst) as im:
        assert im.size == (448, 224)


def test_resize_redoes_image_made_with_old_max_side(tmp_path):
    src = _make(tmp_path / "src.jpg")
    dst = tmp_path / "out" / "src.jpg"
    resize_long_side(src, dst, max_side=224)

    resize_long_side(src, dst, max_side=448)

    with Image.open(dst) as im:
        assert im.size == (448, 224)


def test_resize_reuses_up_to_date_image(tmp_path):
    src = _make(tmp_path / "src.jpg")
    dst = resize_long_side(src, tmp_path / "out" / "src.jpg", max_side=448)
    before = dst.stat().st_mtime_ns

    resize_long_side(src, dst, max_side=448)

    assert dst.stat().st_mtime_ns == before  # not rewritten


def test_resize_leaves_no_partial_file_on_failure(tmp_path, monkeypatch):
    src = _make(tmp_path / "src.jpg")
    dst = tmp_path / "out" / "src.jpg"

    def crash(*args, **kwargs):
        raise OSError("simulated crash")

    monkeypatch.setattr(images.os, "replace", crash)
    with pytest.raises(OSError, match="simulated crash"):
        resize_long_side(src, dst, max_side=448)

    assert list((tmp_path / "out").iterdir()) == []  # no dst and no temp file left


def _tagged(path: Path, size=(800, 400), tag=6) -> Path:
    """A JPEG with an EXIF orientation tag; its top-left quarter is red, the rest blue."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, "blue")
    im.paste("red", (0, 0, size[0] // 2, size[1] // 2))
    exif = Image.Exif()
    exif[images.EXIF_ORIENTATION] = tag
    im.save(path, exif=exif, quality=95)
    return path


def _corners(im: Image.Image) -> list[str]:
    """Colour name of the four corners, clockwise from top-left."""
    w, h = im.size
    points = [(2, 2), (w - 3, 2), (w - 3, h - 3), (2, h - 3)]
    return ["red" if im.getpixel(p)[0] > 128 else "blue" for p in points]


@pytest.mark.parametrize("tag", [3, 6, 8])
def test_tagged_landscape_photo_is_turned_like_exif_transpose(tmp_path, tag):
    src = _tagged(tmp_path / "src.jpg", tag=tag)
    dst = resize_long_side(src, tmp_path / "out" / "src.jpg", max_side=448)
    with Image.open(src) as im:
        expected = ImageOps.exif_transpose(im).convert("RGB")
    with Image.open(dst) as im:
        assert im.size == ((448, 224) if tag == 3 else (224, 448))
        assert _corners(im) == _corners(expected)
        assert images.EXIF_ORIENTATION not in im.getexif()


@pytest.mark.parametrize(("size", "tag"), [((400, 800), 6), ((400, 800), 8), ((500, 500), 6)])
def test_quarter_turn_tag_on_portrait_or_square_photo_is_ignored(tmp_path, size, tag):
    src = _tagged(tmp_path / "src.jpg", size=size, tag=tag)
    dst = resize_long_side(src, tmp_path / "out" / "src.jpg", max_side=448)
    with Image.open(dst) as im:
        assert im.size == images._output_size(*size, 448)
        assert _corners(im) == ["red", "blue", "blue", "blue"]


@pytest.mark.parametrize("tag", [1, 2, 7, 56648])
def test_other_tags_are_ignored(tmp_path, tag):
    src = _tagged(tmp_path / "src.jpg", tag=tag)
    dst = resize_long_side(src, tmp_path / "out" / "src.jpg", max_side=448)
    with Image.open(dst) as im:
        assert (im.size, _corners(im)) == ((448, 224), ["red", "blue", "blue", "blue"])


def test_upright_false_keeps_the_photo_as_stored(tmp_path):
    src = _tagged(tmp_path / "src.jpg", tag=6)
    dst = resize_long_side(src, tmp_path / "out" / "src.jpg", max_side=448, upright=False)
    with Image.open(dst) as im:
        assert (im.size, _corners(im)) == ((448, 224), ["red", "blue", "blue", "blue"])


def test_sideways_image_from_before_the_fix_is_redone(tmp_path):
    src = _tagged(tmp_path / "src.jpg", tag=6)
    dst = resize_long_side(src, tmp_path / "out" / "src.jpg", max_side=448, upright=False)

    resize_long_side(src, dst, max_side=448)

    with Image.open(dst) as im:
        assert im.size == (224, 448)
    before = dst.stat().st_mtime_ns
    resize_long_side(src, dst, max_side=448)
    assert dst.stat().st_mtime_ns == before  # now up to date


def test_upside_down_photo_is_always_written_again(tmp_path):
    src = _tagged(tmp_path / "src.jpg", tag=3)
    dst = resize_long_side(src, tmp_path / "out" / "src.jpg", max_side=448, upright=False)

    resize_long_side(src, dst, max_side=448)  # same size, so the size check alone can't tell

    with Image.open(dst) as im:
        assert _corners(im) == ["blue", "blue", "red", "blue"]


def test_up_to_date_check_compares_width_and_height(tmp_path):
    src = _make(tmp_path / "src.jpg", (800, 400))
    dst = _make(tmp_path / "out" / "src.jpg", (448, 300))  # right long side, wrong short side

    resize_long_side(src, dst, max_side=448)

    with Image.open(dst) as im:
        assert im.size == (448, 224)
