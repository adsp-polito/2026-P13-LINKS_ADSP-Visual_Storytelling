"""Offline tests for data/download_aesop.py: archive path filtering, tar streaming, and safety."""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest


def _module():
    spec = importlib.util.spec_from_file_location("dl_aesop", "data/download_aesop.py")
    assert spec is not None and spec.loader is not None
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    return dl


def _write_tar_gz(path: Path, files: dict[str, bytes], symlinks: dict[str, str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, mode="w:gz") as tar:
        for name, payload in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        for name, link_target in (symlinks or {}).items():
            info = tarfile.TarInfo(name=name)
            info.type = tarfile.SYMTYPE
            info.linkname = link_target
            tar.addfile(info)


@pytest.mark.parametrize(
    "bad_path",
    [
        "/etc/passwd",
        "../train.json",
        "data/../../secret.txt",
        "__MACOSX/data/._train.json",
        "previews/image_renderings/0001/._0.png",
        "",
        ".",
    ],
)
def test_clean_parts_rejects_unsafe_and_macos_paths(bad_path):
    assert _module().clean_parts(bad_path) is None


def test_data_target_picks_only_top_level_metadata_jsons(tmp_path):
    dl = _module()
    assert dl.data_target("./data/train.json", tmp_path) == tmp_path / "train.json"
    assert dl.data_target("test.json", tmp_path) == tmp_path / "test.json"
    assert dl.data_target("data/character_names.json", tmp_path) == (
        tmp_path / "character_names.json"
    )
    assert dl.data_target("data/stories/0001/scene.json", tmp_path) is None
    assert dl.data_target("data/cliparts/boy.png", tmp_path) is None


def test_image_target_keeps_clean_renderings_and_skips_text_previews(tmp_path):
    dl = _module()
    assert dl.image_target("previews/image_renderings/0001/0.png", tmp_path) == (
        tmp_path / "image_renderings" / "0001" / "0.png"
    )
    assert dl.image_target("./data/previews/image_renderings/0001/p1.jpg", tmp_path) == (
        tmp_path / "image_renderings" / "0001" / "p1.jpg"
    )
    # Must skip previews/previews/ because those strips have ground-truth text drawn on them.
    assert dl.image_target("previews/previews/0001.png", tmp_path) is None
    assert dl.image_target("previews/image_renderings/README.txt", tmp_path) is None
    assert dl.image_target("other/image_renderings/0001/0.png", tmp_path) is None


def test_main_extracts_selected_files_skips_symlinks_and_resumes(tmp_path, monkeypatch):
    dl = _module()
    monkeypatch.setattr(dl, "EXPECTED_SHA256", {})
    raw_dir = tmp_path / "aesop"
    archives = raw_dir / "archives"
    _write_tar_gz(
        archives / "data.tar.gz",
        {
            "./data/train.json": b'[{"storyid": "1"}]',
            "./data/test.json": b'[{"storyid": "2"}]',
            "./data/character_names.json": b'{"Mike": "boy1"}',
            "./data/stories/1/scene.json": b"{}",
            "./data/._train.json": b"macos-junk",
        },
        symlinks={"./data/objects.json": "/etc/passwd"},
    )
    _write_tar_gz(
        archives / "previews.tar.gz",
        {
            "previews/image_renderings/0001/0.png": b"img0",
            "previews/image_renderings/0001/1.png": b"img1",
            "previews/image_renderings/0001/2.png": b"img2",
            "previews/previews/0001.png": b"strip-with-text",
        },
    )

    assert dl.main(["--raw-dir", str(raw_dir)]) == 0
    assert (raw_dir / "train.json").read_bytes() == b'[{"storyid": "1"}]'
    assert (raw_dir / "test.json").read_bytes() == b'[{"storyid": "2"}]'
    assert not (raw_dir / "objects.json").exists()
    assert not (raw_dir / "stories").exists()
    assert not (raw_dir / "previews").exists()
    assert sorted(p.name for p in (raw_dir / "image_renderings" / "0001").iterdir()) == [
        "0.png",
        "1.png",
        "2.png",
    ]

    # Second run reuses existing files without re-extracting.
    assert dl.main(["--raw-dir", str(raw_dir)]) == 0
    sources = json.loads((raw_dir / "sources.json").read_text(encoding="utf-8"))
    assert sources["data_archive"]["extracted"] == 0
    assert sources["data_archive"]["already_here"] == 3
    assert sources["previews_archive"]["extracted_images"] == 0
    assert sources["previews_archive"]["already_here_images"] == 3


def test_main_fails_loudly_when_required_json_is_missing(tmp_path, monkeypatch):
    dl = _module()
    monkeypatch.setattr(dl, "EXPECTED_SHA256", {})
    raw_dir = tmp_path / "aesop"
    _write_tar_gz(raw_dir / "archives" / "data.tar.gz", {"./data/train.json": b"[]"})
    with pytest.raises(ValueError, match=r"test\.json"):
        dl.main(["--raw-dir", str(raw_dir), "--skip-images"])


def test_check_sha256_accepts_expected_and_rejects_mismatch():
    dl = _module()
    dl.check_sha256(dl.DATA_ARCHIVE, dl.EXPECTED_SHA256[dl.DATA_ARCHIVE])
    dl.check_sha256(dl.PREVIEWS_ARCHIVE, dl.EXPECTED_SHA256[dl.PREVIEWS_ARCHIVE])
    with pytest.raises(ValueError, match="SHA-256"):
        dl.check_sha256(dl.DATA_ARCHIVE, "0" * 64)


def test_corrupt_existing_archive_is_deleted_on_hash_failure(tmp_path):
    dl = _module()
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir(parents=True)
    bad = archive_dir / dl.DATA_ARCHIVE
    bad.write_bytes(b"corrupted-archive-bytes")

    with pytest.raises(ValueError, match="deleted corrupted"):
        dl.ensure_archive(dl.DATA_ARCHIVE, archive_dir)
    assert not bad.exists()


def test_corrupt_fresh_download_never_leaves_archive_or_part_file(tmp_path, monkeypatch):
    dl = _module()

    class FakeResponse:
        def __init__(self):
            self.headers = {"Content-Length": "7"}
            self._buf = io.BytesIO(b"bad-tar")

        def read(self, n):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(dl.urllib.request, "urlopen", lambda url, timeout=120: FakeResponse())
    dst = tmp_path / "archives" / dl.DATA_ARCHIVE

    with pytest.raises(ValueError, match="SHA-256"):
        dl.fetch("https://example.com/data.tar.gz", dst)
    assert not dst.exists()
    assert not dst.with_name(dst.name + ".part").exists()


def test_delete_archives_flag_removes_tarballs_after_extraction(tmp_path, monkeypatch):
    dl = _module()
    monkeypatch.setattr(dl, "EXPECTED_SHA256", {})
    raw_dir = tmp_path / "aesop"
    archives = raw_dir / "archives"
    _write_tar_gz(
        archives / "data.tar.gz",
        {
            "./data/train.json": b'[{"storyid": "1"}]',
            "./data/test.json": b'[{"storyid": "2"}]',
        },
    )
    assert dl.main(["--raw-dir", str(raw_dir), "--skip-images", "--delete-archives"]) == 0
    assert (raw_dir / "train.json").is_file()
    assert not (archives / "data.tar.gz").exists()
    assert not archives.exists()
