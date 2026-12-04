"""Download the first-name and place lists used by halluc_ner.

First names: the 1990 US Census lists of female (4,275) and male (1,219) first names, public
domain (US government work), fixed since 2014 and checked against their SHA-256.
https://www2.census.gov/topics/genealogy/1990surnames/

Places: GeoNames (CC BY 4.0, https://www.geonames.org/), updated daily, so the download date
and file hashes are written to ``sources.json`` next to the lists. The list holds the
continents, every country, every first-level region (US states, provinces …) and every city
with at least ``--min-population`` people (default 100,000), each by its name and its ASCII
name.

Both lists are lower-cased, one name per line, sorted.

    python data/download_names.py [--out-dir data/raw/names] [--min-population 100000]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

CENSUS = "https://www2.census.gov/topics/genealogy/1990surnames/"
FIRST_NAME_FILES = {
    "dist.female.first": "bd2f310fc4e5d5e5ea122c9d4342c9821145823118eb20db1647f305ec77b358",
    "dist.male.first": "0a5078ef6effe3b483d15b0f7f95047662126c9bfb624ecd5e5b978fc0f2470b",
}
EXPECTED_FIRST_NAMES = 5163
GEONAMES = "https://download.geonames.org/export/dump/"
CITIES_FILE = "cities15000.zip"
COUNTRIES_FILE = "countryInfo.txt"
REGIONS_FILE = "admin1CodesASCII.txt"
CONTINENTS = (
    "africa",
    "antarctica",
    "asia",
    "australia",
    "europe",
    "north america",
    "oceania",
    "south america",
)
DEFAULT_OUT_DIR = Path("data/raw/names")
DEFAULT_MIN_POPULATION = 100_000


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_census(name: str, data: bytes) -> None:
    digest = sha256(data)
    if digest != FIRST_NAME_FILES[name]:
        raise ValueError(
            f"{name} has SHA-256 {digest}, expected {FIRST_NAME_FILES[name]}: the Census "
            "Bureau changed the file, check it before updating FIRST_NAME_FILES"
        )


def census_names(data: bytes) -> set[str]:
    return {line.split()[0].lower() for line in data.decode("ascii").splitlines() if line.strip()}


def country_names(data: bytes) -> set[str]:
    rows = [
        line.split("\t")
        for line in data.decode("utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    return {row[4].lower() for row in rows}


def region_names(data: bytes) -> set[str]:
    rows = [line.split("\t") for line in data.decode("utf-8").splitlines() if line]
    return {name.lower() for row in rows for name in row[1:3]}


def city_names(data: bytes, min_population: int) -> set[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        text = z.read(CITIES_FILE.replace(".zip", ".txt")).decode("utf-8")
    rows = [line.split("\t") for line in text.splitlines() if line]
    return {name.lower() for row in rows if int(row[14]) >= min_population for name in row[1:3]}


def clean(names: set[str]) -> list[str]:
    return sorted({" ".join(n.split()) for n in names} - {""})


def write_list(names: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text("".join(n + "\n" for n in names), encoding="utf-8")
    tmp.replace(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--min-population", type=int, default=DEFAULT_MIN_POPULATION)
    args = p.parse_args(argv)

    first: set[str] = set()
    for name in FIRST_NAME_FILES:
        data = fetch(CENSUS + name)
        check_census(name, data)
        first |= census_names(data)
    first_names = clean(first)
    if len(first_names) != EXPECTED_FIRST_NAMES:
        raise ValueError(f"expected {EXPECTED_FIRST_NAMES} first names, got {len(first_names)}")

    raw = {name: fetch(GEONAMES + name) for name in (COUNTRIES_FILE, REGIONS_FILE, CITIES_FILE)}
    places = clean(
        set(CONTINENTS)
        | country_names(raw[COUNTRIES_FILE])
        | region_names(raw[REGIONS_FILE])
        | city_names(raw[CITIES_FILE], args.min_population)
    )

    write_list(first_names, args.out_dir / "first_names.txt")
    write_list(places, args.out_dir / "places.txt")
    sources = {
        "first_names": {
            "source": "1990 US Census first names (public domain)",
            "files": {CENSUS + n: h for n, h in FIRST_NAME_FILES.items()},
            "count": len(first_names),
        },
        "places": {
            "source": "GeoNames (CC BY 4.0)",
            "downloaded": datetime.date.today().isoformat(),
            "files": {GEONAMES + n: sha256(d) for n, d in raw.items()},
            "min_population": args.min_population,
            "count": len(places),
        },
    }
    (args.out_dir / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(f"wrote {len(first_names)} first names and {len(places)} places to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
