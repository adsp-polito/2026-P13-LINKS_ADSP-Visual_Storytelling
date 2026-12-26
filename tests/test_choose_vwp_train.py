"""data/choose_vwp_train.py: one story per scene, every movie, on a small made-up VWP."""

from __future__ import annotations

import importlib.util
from collections import Counter

import pytest

from p13.common.subset import read_ids, write_groups, write_ids


def _module():
    spec = importlib.util.spec_from_file_location("choose_vwp", "data/choose_vwp_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cv = _module()


def _pool(sizes, stories=3):
    """(ids, story -> scene, story -> movie) with ``sizes[movie]`` scenes per movie."""
    scenes, movies = {}, {}
    n = 1
    for movie, size in sizes.items():
        for s in range(size):
            for _ in range(stories):
                scenes[str(n)], movies[str(n)] = f"{movie}_{s}", movie
                n += 1
    return list(scenes), scenes, movies


def test_one_story_per_scene_and_only_large_movies_lose_scenes():
    ids, scenes, movies = _pool({"a": 10, "b": 4, "c": 1})
    chosen = cv.choose(ids, scenes, movies, 11)
    assert len({scenes[i] for i in chosen}) == len(chosen) == 11
    assert Counter(movies[i] for i in chosen) == {"a": 6, "b": 4, "c": 1}
    assert chosen == sorted(chosen, key=int)


def test_choice_is_fixed_and_does_not_depend_on_the_input_order():
    ids, scenes, movies = _pool({"a": 10, "b": 9, "c": 8})
    first = cv.choose(ids, scenes, movies, 20)
    assert cv.choose(ids[::-1], scenes, movies, 20) == first
    assert cv.choose(ids, scenes, movies, 20, seed=1) != first


@pytest.mark.parametrize("n", [2, 16])
def test_size_must_fit_the_movies_and_scenes(n):
    ids, scenes, movies = _pool({"a": 10, "b": 4, "c": 1})
    with pytest.raises(ValueError, match="between 3 movies and 15 scenes"):
        cv.choose(ids, scenes, movies, n)


def test_main_never_overwrites_a_list(tmp_path):
    ids, scenes, movies = _pool({"a": 3, "b": 2})
    write_ids(tmp_path / "pool.txt", ids)
    write_groups(tmp_path / "vwp_train_groups.tsv", scenes)
    write_groups(tmp_path / "vwp_train_movies.tsv", movies)
    out = tmp_path / "list.txt"
    args = ["--pool", str(tmp_path / "pool.txt"), "--processed", str(tmp_path)]
    args += ["--n", "4", "--out", str(out)]
    assert cv.main(args) == 0
    first = out.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        cv.main(args)
    assert out.read_text(encoding="utf-8") == first


def test_committed_list_is_a_sample_of_the_train_list():
    ids = read_ids("data/splits/vwp_train_1000.txt")
    assert len(ids) == len(set(ids)) == 1000
    assert set(ids) <= set(read_ids("data/splits/vwp_train_5265.txt"))
    assert not set(ids) & set(read_ids("data/splits/vwp_train_dev200.txt"))
