"""data/download_names.py: parsing the Census and GeoNames file layouts, offline."""

from __future__ import annotations

import importlib.util
import io
import zipfile

import pytest


def _module():
    spec = importlib.util.spec_from_file_location("dl_names", "data/download_names.py")
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    return dl


def _city(name, ascii_name, population):
    row = ["1", name, ascii_name, "", "0", "0", "P", "PPL", "US", "", "", "", "", ""]
    return "\t".join([*row, str(population), "", "", "", ""])


def test_census_names_are_lower_cased_first_columns():
    data = b"MARY           2.629  2.629      1\nJOHN           3.271  3.271      1\n\n"
    assert _module().census_names(data) == {"mary", "john"}


def test_census_files_are_checked_against_their_hash():
    with pytest.raises(ValueError, match="Census Bureau changed the file"):
        _module().check_census("dist.male.first", b"not the official file")


def test_geonames_countries_regions_and_big_cities():
    dl = _module()
    countries = b"# comment\nAD\tAND\t020\tAN\tAndorra\tAndorra la Vella\n"
    regions = b"US.NY\tNew York\tNew York\t5128638\nFR.11\t\xc3\x8ele-de-France\tIle-de-France\t1\n"
    cities = "\n".join([_city("Zürich", "Zurich", 400000), _city("Smalltown", "Smalltown", 20000)])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("cities15000.txt", cities)
    assert dl.country_names(countries) == {"andorra"}
    assert dl.region_names(regions) == {"new york", "île-de-france", "ile-de-france"}
    assert dl.city_names(buf.getvalue(), 100_000) == {"zürich", "zurich"}


def test_clean_collapses_spaces_and_sorts():
    assert _module().clean({"new  york", "paris", " "}) == ["new york", "paris"]
