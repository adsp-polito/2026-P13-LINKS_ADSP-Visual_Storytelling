"""data/extract_vist_train.py on tiny made-up parts; no network."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile

import pytest
from PIL import Image


def _module():
    spec = importlib.util.spec_from_file_location("extract_vist", "data/extract_vist_train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["extract_vist"] = mod  # dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


ev = _module()
PLACEHOLDER = b"fake Flickr placeholder"


def _img(n, fmt="JPEG"):
    out = io.BytesIO()
    Image.new("RGB", (8, 6), (n % 256, 10, 10)).save(out, format=fmt)
    return out.getvalue()


def _photos(story):
    return [f"{story}{k}" for k in range(5)]


def _files(*stories):
    return {f"images/train/{p}.jpg": _img(int(p)) for s in stories for p in _photos(s)}


class World:
    """Candidates 10, 11 (main) and 12, 13 (reserve) of "beach", 20 (main) of "party"."""

    def __init__(self, root):
        self.vist, self.splits = root / "vist", root / "splits"
        self.images = self.vist / "images" / "train"
        self.state = self.vist / "train_extract"
        self.part_dir = self.vist / "parts"
        self.store = root / "store"  # the "server"
        for d in (self.vist / "sis", self.splits, self.store):
            d.mkdir(parents=True)
        event = {"10": "beach", "11": "beach", "12": "beach", "13": "beach", "20": "party"}
        sis = {"albums": [], "images": [], "annotations": []}
        for story, label in event.items():
            sis["albums"].append({"id": f"a{story}", "vist_label": label})
            for k, p in enumerate(_photos(story)):
                sis["images"].append({"id": p, "license": "4"})
                ann = {"album_id": f"a{story}", "story_id": story, "photo_flickr_id": p}
                sis["annotations"].append([{**ann, "worker_arranged_photo_order": k, "text": "x"}])
        path = self.vist / "sis" / "train.story-in-sequence.json"
        path.write_text(json.dumps(sis), encoding="utf-8")
        self.candidates = self.splits / "vist_train_candidates.tsv"
        rows = ["10 beach main 1", "11 beach main 2", "20 party main 1"]
        rows += ["12 beach reserve 1", "13 beach reserve 2"]
        text = "\n".join(["story_id event_type role order", *rows]) + "\n"
        self.candidates.write_text(text.replace(" ", "\t"), encoding="utf-8")
        self.links = []

    def part(self, number, files, links=()):
        path = self.store / f"train_split.{number}.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            for name in links:
                info = tarfile.TarInfo(name)
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(info)
        data = path.read_bytes()
        sha1 = hashlib.sha1(data).hexdigest()
        self.links.append(f"{path.name}\t{len(data)}\t{sha1}\tid{number}\tkey{number}\n")
        header = "file\tbytes\tsha1\tdrive_id\tresourcekey\n"
        (self.vist / "part_links.tsv").write_text(header + "".join(self.links), encoding="utf-8")
        return path

    def run(self, *args):
        dirs = ["--vist-dir", str(self.vist), "--splits-dir", str(self.splits)]
        return ev.main([*map(str, args), *dirs])

    def names(self):
        return sorted(p.name for p in self.images.iterdir())

    def status(self, number):
        rows = ev.read_tsv(self.state / f"train_split.{number}.tar.gz.tsv")
        return {r["photo_id"]: r["status"] for r in rows}

    def finish(self, minimum):
        parts = ev.read_parts(self.vist / "part_links.tsv")
        sis = json.loads((self.vist / "sis" / "train.story-in-sequence.json").read_text())
        wanted = ev.load_wanted(self.candidates, sis)
        return ev.finish(parts, wanted, self.images, self.state, self.splits, minimum=minimum)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "PLACEHOLDER_SHA256", hashlib.sha256(PLACEHOLDER).hexdigest())
    monkeypatch.setattr(ev, "SPARE_BYTES", 0)
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    return World(tmp_path)


@pytest.fixture
def curl(world, monkeypatch):
    """A fake curl: continues the output file with at most ``chunk`` bytes per call."""

    class Curl:
        calls = 0
        chunk = 10**9
        page = None  # sent instead of the archive

    def run(cmd, **kwargs):
        Curl.calls += 1
        assert cmd[0] == "curl" and cmd[cmd.index("--continue-at") + 1] == "-"
        dst = ev.Path(cmd[cmd.index("--output") + 1])
        have = dst.stat().st_size if dst.exists() else 0
        data = (world.store / dst.name).read_bytes() if Curl.page is None else Curl.page
        assert f"id={'id' + dst.name.split('.')[1]}&" in cmd[-1]
        with dst.open("ab") as f:
            f.write(data[have : have + Curl.chunk])
        return subprocess.CompletedProcess(cmd, 0 if have + Curl.chunk >= len(data) else 18)

    monkeypatch.setattr(ev.subprocess, "run", run)
    return Curl


def test_takes_only_needed_photos_and_keeps_the_archive(world, capsys):
    files = {**_files("10"), "images/train/999.jpg": _img(9), "images/val/110.jpg": _img(1)}
    del files["images/train/100.jpg"]
    files["images/train/100.png"] = _img(100, "PNG")
    files["../images/train/111.jpg"] = files["/images/train/112.jpg"] = _img(3)
    archive = world.part(0, files, links=["images/train/113.jpg"])
    before = archive.read_bytes()
    assert world.run("--archive", archive) == 0
    assert world.names() == ["100.png", "101.jpg", "102.jpg", "103.jpg", "104.jpg"]
    assert (world.images / "101.jpg").read_bytes() == _img(101)
    assert archive.read_bytes() == before
    out = capsys.readouterr().out
    assert "5 needed files" in out
    assert "main: 1 of 1 stories complete" in out


def test_table_has_part_date_hash_and_licence(world):
    world.run("--archive", world.part(3, _files("10")))
    row = ev.read_tsv(world.state / "train_split.3.tar.gz.tsv")[0]
    assert row["photo_id"] == "100"
    assert row["part"] == "train_split.3.tar.gz"
    assert row["date"] == ev.datetime.date.today().isoformat()
    assert row["sha256"] == hashlib.sha256(_img(100)).hexdigest()
    assert (row["licence"], row["status"]) == ("4", "ok")


def test_placeholder_and_broken_photos_are_not_saved(world, capsys):
    files = _files("10")
    files["images/train/100.jpg"] = PLACEHOLDER
    files["images/train/101.jpg"] = _img(101)[:-40]
    world.run("--archive", world.part(0, files))
    status = world.status(0)
    assert (status["100"], status["101"], status["102"]) == ("placeholder", "broken", "ok")
    assert world.names() == ["102.jpg", "103.jpg", "104.jpg"]  # no temp files left
    assert "0 of 1 stories complete; not: ['10']" in capsys.readouterr().out


def test_real_placeholder_hash():
    assert len(ev.PLACEHOLDER_SHA256) == 64
    assert ev.PLACEHOLDER_SHA256.startswith("e29a5580")


@pytest.mark.parametrize("change", ["size", "sha1"])
def test_wrong_archive_is_refused_but_not_deleted(world, change):
    archive = world.part(0, _files("10"))
    data = bytearray(archive.read_bytes())
    data[-1] ^= 1
    archive.write_bytes(data + b"x" if change == "size" else data)
    with pytest.raises(ValueError, match="expected"):
        world.run("--archive", archive)
    assert archive.exists()
    assert not world.images.exists()
    assert not (world.state / "train_split.0.tar.gz.tsv").exists()


def test_continues_after_a_stop_and_skips_a_finished_part(world, monkeypatch, capsys):
    archive = world.part(0, _files("10"))
    real, calls = ev.save_photo, []

    def stop_at_third(*args):
        calls.append(args[1])
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(ev, "save_photo", stop_at_third)
    with pytest.raises(KeyboardInterrupt):
        world.run("--archive", archive)
    assert len(world.names()) == 2
    assert not (world.state / "train_split.0.tar.gz.tsv").exists()
    monkeypatch.setattr(ev, "save_photo", real)
    world.run("--archive", archive)
    assert len(world.names()) == 5
    world.run("--archive", archive)
    assert "already done" in capsys.readouterr().out


def test_never_overwrites_a_different_photo(world):
    world.images.mkdir(parents=True)
    (world.images / "100.png").write_bytes(b"mine")
    with pytest.raises(RuntimeError, match="never overwritten"):
        world.run("--archive", world.part(0, _files("10")))
    assert (world.images / "100.png").read_bytes() == b"mine"


def test_stops_if_the_candidates_changed(world):
    world.run("--archive", world.part(0, _files("10")))
    text = world.candidates.read_text(encoding="utf-8")
    world.candidates.write_text(text.replace("13\tbeach\treserve\t2\n", ""), encoding="utf-8")
    with pytest.raises(RuntimeError, match="photo_ids"):
        world.run("--archive", world.part(1, _files("11")))


def test_download_continues_extracts_and_deletes_its_own_file(world, curl):
    size = world.part(0, _files("10")).stat().st_size
    world.part(1, _files("11"))
    curl.chunk = size // 3
    assert world.run("--download") == 0
    assert curl.calls > 4
    assert len(world.names()) == 10
    assert list(world.part_dir.iterdir()) == []
    calls = curl.calls
    world.run("--download")
    assert curl.calls == calls  # both parts are done


def test_download_only_some_parts(world, curl):
    world.part(0, _files("10"))
    world.part(1, _files("11"))
    world.run("--download", "--parts", 1)
    assert world.names()[0] == "110.jpg"
    with pytest.raises(SystemExit):
        world.run("--download", "--parts", 7)


def test_download_refuses_a_web_page(world, curl):
    world.part(0, _files("10"))
    curl.page = b"<html>quota</html>"
    with pytest.raises(RuntimeError, match="web page") as err:
        world.run("--download")
    assert "key0" not in str(err.value)
    assert list(world.part_dir.iterdir()) == []


def test_download_gives_up_without_progress(world, curl):
    world.part(0, _files("10"))
    curl.chunk = 0
    with pytest.raises(RuntimeError, match="download failed") as err:
        world.run("--download")
    assert curl.calls == ev.MAX_FAILURES
    assert "key0" not in str(err.value)


def test_download_with_a_wrong_sha1_is_deleted(world, curl):
    archive = world.part(0, _files("10"))
    data = bytearray(archive.read_bytes())
    data[-1] ^= 1
    archive.write_bytes(data)
    with pytest.raises(ValueError, match="sha1"):
        world.run("--download")
    assert list(world.part_dir.iterdir()) == []


def test_download_needs_free_disk_space(world, curl, monkeypatch):
    world.part(0, _files("10"))
    monkeypatch.setattr(ev, "SPARE_BYTES", 10**18)
    with pytest.raises(RuntimeError, match="GB free"):
        world.run("--download")
    assert curl.calls == 0


def test_second_copy_is_refused(world):
    archive = world.part(0, _files("10"))
    with ev.lock(world.state), pytest.raises(RuntimeError, match="already running"):
        world.run("--archive", archive)


def test_finish_replaces_by_order_within_the_event_type(world, capsys):
    # 11 is in no part; reserve 12 has a placeholder, so the next one (13) is used.
    files = _files("10", "12", "13", "20")
    files["images/train/120.jpg"] = PLACEHOLDER
    world.run("--archive", world.part(0, files))
    assert world.finish(minimum=3)
    assert (world.splits / "vist_train_3.txt").read_text() == "10\n13\n20\n"
    assert "beach: 11 -> 13" in capsys.readouterr().out
    events = {r["event_type"]: r for r in ev.read_tsv(world.splits / "vist_train_3_events.tsv")}
    assert events["beach"]["our_stories"] == "2"
    assert events["beach"]["full_train_albums"] == "4"
    assert events["party"]["full_train_share"] == "0.2000"
    photos = ev.read_tsv(world.splits / "vist_train_3_photos.tsv")
    assert len(photos) == 15
    assert list(photos[0]) == ["photo_id", "album_id", "part", "date", "sha256", "licence"]
    assert (photos[0]["photo_id"], photos[0]["album_id"]) == ("100", "a10")
    assert world.finish(minimum=3)  # running it again changes nothing


def test_finish_keeps_an_empty_slot_when_a_type_has_no_reserve_left(world, capsys):
    # "party" (story 20) has no photos and no reserve: its slot stays empty, the list is shorter.
    world.run("--archive", world.part(0, _files("10", "11", "12", "13")))
    assert world.finish(minimum=2)
    assert "empty slots (no complete reserve left): {'party': 1}" in capsys.readouterr().out
    assert (world.splits / "vist_train_2.txt").read_text() == "10\n11\n"
    events = {r["event_type"]: r for r in ev.read_tsv(world.splits / "vist_train_2_events.tsv")}
    assert (events["beach"]["our_share"], events["party"]["our_stories"]) == ("1.0000", "0")


def test_finish_writes_nothing_below_the_minimum(world, capsys):
    world.run("--archive", world.part(0, _files("10", "11", "12", "13")))
    assert not world.finish(minimum=3)
    assert "only 2 stories, fewer than 3. Nothing written." in capsys.readouterr().out
    assert [p.name for p in world.splits.iterdir()] == ["vist_train_candidates.tsv"]


def test_finish_needs_all_parts(world):
    world.run("--archive", world.part(0, _files("10")))
    world.part(1, _files("11"))
    with pytest.raises(RuntimeError, match=r"not done yet: \[1\]"):
        world.run("--finish")


def test_finish_notices_a_lost_photo(world):
    world.run("--archive", world.part(0, _files("10", "11", "20")))
    (world.images / "100.jpg").unlink()
    with pytest.raises(RuntimeError, match="photo 100 is missing"):
        world.finish(minimum=3)
    assert not (world.splits / "vist_train_3.txt").exists()
