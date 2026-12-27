import pytest

from src import monitor
from src.monitor import find_new_sectors, light_curve_sectors, query_observations

SAMPLE_MANIFEST = {"tic_id": 12345, "sectors": [{"sector": 20}, {"sector": 43}]}
SAMPLE_ROWS = [
    {"sequence_number": 20, "t_exptime": 120.0, "dataURL": "mast:a-s_lc.fits"},
    {"sequence_number": 43, "t_exptime": 120.0, "dataURL": "mast:b-s_lc.fits"},
    {"sequence_number": 71, "t_exptime": 120.0, "dataURL": "mast:c-s_lc.fits"},
    {"sequence_number": 72, "t_exptime": 20.0, "dataURL": "mast:d-a_fast-lc.fits"},
    {"sequence_number": 73, "t_exptime": 120.0, "dataURL": "mast:e_dvt.fits"},
]


def test_light_curve_sectors_ignores_other_products():
    assert light_curve_sectors(SAMPLE_ROWS, 120) == [20, 43, 71]


def test_finds_only_new_sectors():
    assert find_new_sectors([20, 43, 71], SAMPLE_MANIFEST) == [71]


def test_nothing_new():
    assert find_new_sectors([20, 43], SAMPLE_MANIFEST) == []


def test_query_uses_the_target_and_spoc(monkeypatch):
    received = {}

    def fake_query(**criteria):
        received.update(criteria)
        return SAMPLE_ROWS

    monkeypatch.setattr(monitor.Observations, "query_criteria", fake_query)
    assert query_observations(12345) == SAMPLE_ROWS
    assert received["target_name"] == "12345"
    assert received["provenance_name"] == "SPOC"


def test_network_errors_are_not_hidden(monkeypatch):
    def broken_query(**criteria):
        raise ConnectionError("MAST is down")

    monkeypatch.setattr(monitor.Observations, "query_criteria", broken_query)
    with pytest.raises(ConnectionError, match="MAST is down"):
        query_observations(12345)
