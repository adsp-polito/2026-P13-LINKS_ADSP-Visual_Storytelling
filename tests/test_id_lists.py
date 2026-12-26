"""Tests for the shared id-list helpers (p13.data.id_lists). Tiny files in tmp_path only."""

import pytest

from p13.common.subset import read_ids, write_ids
from p13.data.id_lists import check_committed_lists, count_lists, ensure_count_list, one_per_group

_DROPS = {"missing_image": 0, "broken_image": 0}


def test_one_per_group_picks_one_story_per_group_deterministically():
    group_of = {"1": "a", "2": "a", "3": "b"}
    first = one_per_group(set(group_of), group_of, seed=42)
    assert len(first) == 2 and {group_of[i] for i in first} == {"a", "b"}
    assert one_per_group(set(group_of), group_of, seed=42) == first


def test_check_committed_lists_checks_every_list_of_the_split(tmp_path):
    write_ids(tmp_path / "vist_val_dev2.txt", ["1", "2"])
    write_ids(tmp_path / "vist_val_7.txt", ["3"])

    check_committed_lists(tmp_path, "vist", "val", {"1", "2", "3"}, _DROPS)  # all built
    with pytest.raises(RuntimeError, match=r"vist_val_7\.txt lists 1 ids that were not built"):
        check_committed_lists(tmp_path, "vist", "val", {"1", "2"}, _DROPS)


def test_check_committed_lists_ignores_other_splits_and_datasets(tmp_path):
    write_ids(tmp_path / "vist_test_2.txt", ["9"])
    write_ids(tmp_path / "vwp_val_4.txt", ["9"])

    check_committed_lists(tmp_path, "vist", "val", {"1"}, _DROPS)  # nothing to check


def test_ensure_count_list_writes_a_list_named_by_its_size(tmp_path):
    write_ids(tmp_path / "vist_val_dev2.txt", ["1", "2"])  # a dev list is not size-named

    ensure_count_list(tmp_path, "vist", "val", ["1", "2", "3"], {"1", "2", "3"}, _DROPS)

    assert read_ids(tmp_path / "vist_val_3.txt") == ["1", "2", "3"]


def test_ensure_count_list_keeps_the_committed_list_when_the_size_changes(tmp_path):
    write_ids(tmp_path / "vist_test_2.txt", ["1", "2"])

    ensure_count_list(tmp_path, "vist", "test", ["1", "2", "3"], {"1", "2", "3"}, _DROPS)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["vist_test_2.txt"]
    assert read_ids(tmp_path / "vist_test_2.txt") == ["1", "2"]


def test_ensure_count_list_fails_if_a_committed_id_was_not_built(tmp_path):
    write_ids(tmp_path / "vist_test_2.txt", ["1", "2"])

    with pytest.raises(RuntimeError, match="not built here"):
        ensure_count_list(tmp_path, "vist", "test", ["1"], {"1"}, _DROPS)
    assert not (tmp_path / "vist_test_1.txt").exists()


def test_ensure_count_list_refuses_two_size_named_lists(tmp_path):
    write_ids(tmp_path / "vwp_val_790.txt", ["1"])
    write_ids(tmp_path / "vwp_val_791.txt", ["1"])

    with pytest.raises(RuntimeError, match="several size-named lists"):
        ensure_count_list(tmp_path, "vwp", "val", ["1"], {"1"}, _DROPS)


def test_ensure_count_list_leaves_samples_out(tmp_path):
    write_ids(tmp_path / "vwp_train_1.txt", ["1"])
    write_ids(tmp_path / "vwp_train_2.txt", ["1", "2"])

    ensure_count_list(
        tmp_path, "vwp", "train", ["1", "2"], {"1", "2"}, _DROPS, samples={"vwp_train_1.txt"}
    )

    assert sorted(p.name for p in tmp_path.iterdir()) == ["vwp_train_1.txt", "vwp_train_2.txt"]


def test_count_lists_finds_only_lists_named_by_their_size(tmp_path):
    write_ids(tmp_path / "vwp_train_dev2.txt", ["1"])
    write_ids(tmp_path / "vwp_train_5.txt", ["1"])
    write_ids(tmp_path / "vwp_val_4.txt", ["1"])

    assert [p.name for p in count_lists(tmp_path, "vwp", "train")] == ["vwp_train_5.txt"]
