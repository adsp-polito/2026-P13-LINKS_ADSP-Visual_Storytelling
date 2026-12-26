"""Choose the VWP training sample ``vwp_train_1000`` from ``vwp_train_5265``.  **Owner: Parsa.**

``vwp_train_5265`` has about five stories per scene. The sample has one story per scene, so no
scene is repeated, and keeps every movie. Scenes are taken in rounds: each round adds one more
scene of every movie that still has one, until ``--n`` scenes are chosen. Small movies keep all
their scenes and only the largest movies lose some. The scene order, the story of each scene and
the movies of the last round are random with a fixed seed.

    python data/choose_vwp_train.py --out data/splits/vwp_train_1000.txt

Needs ``vwp_train_groups.tsv`` (story id -> scene) and ``vwp_train_movies.tsv`` (story id ->
movie) from ``p13-prepare``.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

from p13.common.subset import read_groups, read_ids, write_ids

SEED = 42


def choose(
    ids: list[str], scenes: dict[str, str], movies: dict[str, str], n: int, seed: int = SEED
) -> list[str]:
    """``n`` story ids, one per scene, spread over all movies, in numeric order."""
    stories: dict[str, list[str]] = defaultdict(list)
    for i in sorted(ids, key=int):
        stories[scenes[i]].append(i)
    by_movie: dict[str, list[str]] = defaultdict(list)
    for scene in sorted(stories):
        found = {movies[i] for i in stories[scene]}
        if len(found) != 1:
            raise ValueError(f"scene {scene} belongs to more than one movie: {sorted(found)}")
        by_movie[found.pop()].append(scene)
    if not len(by_movie) <= n <= len(stories):
        raise ValueError(f"n={n} must be between {len(by_movie)} movies and {len(stories)} scenes")

    rng = random.Random(seed)
    for movie in sorted(by_movie):
        rng.shuffle(by_movie[movie])
    chosen: list[str] = []
    k = 0
    while len(chosen) < n:
        level = [by_movie[movie][k] for movie in sorted(by_movie) if len(by_movie[movie]) > k]
        left = n - len(chosen)
        chosen += level if len(level) <= left else rng.sample(level, left)
        k += 1
    return sorted((rng.choice(stories[scene]) for scene in sorted(chosen)), key=int)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pool", type=Path, default=Path("data/splits/vwp_train_5265.txt"))
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"{args.out} exists: this script never overwrites a list")
    scenes = read_groups(args.processed / "vwp_train_groups.tsv")
    movies = read_groups(args.processed / "vwp_train_movies.tsv")
    chosen = choose(read_ids(args.pool), scenes, movies, args.n)
    write_ids(args.out, chosen)
    n_movies = len({movies[i] for i in chosen})
    print(f"wrote {len(chosen)} stories, one per scene, from {n_movies} movies to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
