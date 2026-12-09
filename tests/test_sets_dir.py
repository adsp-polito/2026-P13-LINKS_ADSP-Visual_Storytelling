import json
from pathlib import Path

import pytest

from p13.common.config import parse_config_dict
from p13.common.subset import data_dir, load_subset_records, read_split_records, write_ids
from p13.eval.metrics import _load_refs


def _story(sid: str, split: str, images: list[str], dataset: str = "vwp") -> dict:
    return {
        "id": sid,
        "dataset": dataset,
        "split": split,
        "images": images,
        "story": f"story {sid}",
        "dis": [],
        "dii": [],
    }


def _write_set(root: Path, dataset: str, name: str, stories: list[dict]) -> Path:
    folder = root / dataset / name
    folder.mkdir(parents=True)
    with (folder / "stories.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(s) + "\n" for s in stories)
    return folder


def _cfg(tmp_path: Path, split: str, subset: str = "full", sets: bool = True):
    data = {
        "datasets": ["vwp"],
        "split": split,
        "jsonl_dir": str(tmp_path / "processed"),
        "splits_dir": str(tmp_path / "splits"),
        "subset": subset,
    }
    if sets:
        data["sets_dir"] = str(tmp_path / "sets")
    return parse_config_dict({"experiment": {"id": "E0", "name": "t"}, "data": data})


IMAGES = ["images/a.jpg", "images/b.jpg", "images/c.jpg"]


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "sets"
    train = _write_set(root, "vwp", "train", [_story("1", "train", IMAGES)])
    validation = _write_set(root, "vwp", "validation", [_story("2", "train", IMAGES)])
    test = _write_set(root, "vwp", "test", [_story("1", "val", IMAGES)])
    return {"train": train, "validation": validation, "test": test}


def test_sets_dir_pools_the_sets_of_one_source_split_and_resolves_images(tmp_path, bundle):
    records = read_split_records(_cfg(tmp_path, "train"), "vwp", "train")
    assert sorted(r.id for r in records) == ["1", "2"]
    by_id = {r.id: r for r in records}
    assert by_id["1"].images == [str(bundle["train"] / p) for p in IMAGES]
    assert by_id["2"].images == [str(bundle["validation"] / p) for p in IMAGES]


def test_sets_dir_keeps_the_source_split_apart(tmp_path, bundle):
    records = read_split_records(_cfg(tmp_path, "val"), "vwp", "val")
    assert [(r.id, r.split) for r in records] == [("1", "val")]
    assert records[0].images[0] == str(bundle["test"] / IMAGES[0])


def test_sets_dir_subset_uses_the_committed_id_list(tmp_path, bundle):
    write_ids(tmp_path / "splits" / "vwp_train_7.txt", ["2"])
    records = load_subset_records(_cfg(tmp_path, "train", "7"), "vwp")
    assert [r.id for r in records] == ["2"]


def test_sets_dir_keeps_absolute_image_paths(tmp_path):
    images = [str(tmp_path / f"{i}.jpg") for i in range(3)]
    _write_set(tmp_path / "sets", "vwp", "test", [_story("1", "val", images)])
    assert read_split_records(_cfg(tmp_path, "val"), "vwp", "val")[0].images == images


def test_sets_dir_refuses_an_id_in_two_sets(tmp_path, bundle):
    _write_set(tmp_path / "sets", "vwp", "extra", [_story("2", "train", IMAGES)])
    with pytest.raises(ValueError, match="story 2 is in both"):
        read_split_records(_cfg(tmp_path, "train"), "vwp", "train")


def test_sets_dir_refuses_a_story_of_another_dataset(tmp_path):
    _write_set(tmp_path / "sets", "vwp", "test", [_story("1", "val", IMAGES, "vist")])
    with pytest.raises(ValueError, match="holds a vist story"):
        read_split_records(_cfg(tmp_path, "val"), "vwp", "val")


def test_sets_dir_without_stories_of_the_split_fails(tmp_path, bundle):
    with pytest.raises(FileNotFoundError, match="no vwp test stories"):
        read_split_records(_cfg(tmp_path, "test"), "vwp", "test")
    with pytest.raises(FileNotFoundError, match=r"stories\.jsonl found"):
        read_split_records(_cfg(tmp_path, "test"), "aesop", "test")


def test_without_sets_dir_the_processed_jsonl_is_read(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "vwp_val.jsonl").write_text(
        json.dumps(_story("9", "val", IMAGES)) + "\n", encoding="utf-8"
    )
    cfg = _cfg(tmp_path, "val", sets=False)
    records = read_split_records(cfg, "vwp", "val")
    assert [(r.id, r.images) for r in records] == [("9", IMAGES)]


def test_data_dir_follows_sets_dir(tmp_path):
    assert data_dir(_cfg(tmp_path, "val", sets=False), "vwp") == tmp_path / "processed"
    assert data_dir(_cfg(tmp_path, "val"), "vwp") == tmp_path / "sets" / "vwp"


def test_eval_references_come_from_the_sets(tmp_path, bundle):
    refs = _load_refs(_cfg(tmp_path, "val"), {("vwp", "train"), ("vwp", "val")})
    assert sorted(refs) == [("vwp", "train", "1"), ("vwp", "train", "2"), ("vwp", "val", "1")]
    assert refs[("vwp", "val", "1")].images[0] == str(bundle["test"] / IMAGES[0])
