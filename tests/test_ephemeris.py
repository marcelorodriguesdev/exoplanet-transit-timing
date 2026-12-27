import json
from urllib.parse import parse_qs, urlsplit

import pytest

from src import ephemeris
from src.config import load_target
from src.ephemeris import (
    build_query_url,
    ephemeris_changed,
    fetch_text,
    query_current_ephemeris,
    update_target,
)

ROW = {
    "pl_name": "Test b",
    "pl_refname": "<a href=x>Someone et al. 2030</a>",
    "pl_orbper": 1.5,
    "pl_orbpererr1": 1e-7,
    "pl_tranmid": 2459000.5,
    "pl_tranmiderr1": 1e-4,
    "pl_tsystemref": "BJD-TDB",
    "pl_trandur": 2.4,
    "pl_trandurerr1": 0.24,
    "rowupdate": "2030-01-01",
    "releasedate": "2030-01-02",
}


def query(*rows):
    return query_current_ephemeris("Test b", fetch=lambda url: json.dumps(rows))


def test_query_url_selects_the_default_row():
    text = parse_qs(urlsplit(build_query_url("Test b")).query)["query"][0]
    assert "from ps" in text
    assert "default_flag=1" in text
    assert "pl_name='Test b'" in text


def test_query_converts_units_and_reference():
    current = query(ROW)
    assert current["duration"] == pytest.approx(0.1)
    assert current["reference"] == "Someone et al. 2030"
    assert current["row_update"] == "2030-01-01"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "Expected one default row"),
        ([ROW, ROW], "Expected one default row"),
        ([{**ROW, "pl_tranmid": None}], "lacks"),
        ([{**ROW, "pl_tsystemref": "HJD"}], "not BJD-TDB"),
    ],
)
def test_query_rejects_unusable_rows(rows, message):
    with pytest.raises(RuntimeError, match=message):
        query(*rows)


def test_query_reports_archive_errors():
    with pytest.raises(RuntimeError, match="ORA-00904"):
        query_current_ephemeris("Test b", fetch=lambda url: "<x>ORA-00904</x>")


def test_fetch_text(monkeypatch, tmp_path):
    source = tmp_path / "answer.txt"
    source.write_text("ok", encoding="utf-8")
    monkeypatch.setattr(ephemeris, "urlopen", lambda url, timeout: source.open("rb"))
    assert fetch_text("https://example.org") == "ok"


def test_target_update_keeps_the_original():
    target = load_target()
    period = target["parameters"]["period"]["value"]
    current = query(ROW)
    assert ephemeris_changed(target, current)
    updated = update_target(target, current, "2030-02-01")
    assert not ephemeris_changed(updated, current)
    assert updated["parameters"]["period"]["access_date"] == "2030-02-01"
    assert target["parameters"]["period"]["value"] == period
