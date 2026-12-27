import hashlib

import pytest

from src import download
from src.download import describe_file, download_sectors, find_local_files


def test_find_local_files_filters_by_target(spoc_file):
    path, _ = spoc_file
    assert find_local_files(path.parent, 12345) == {7: path}
    assert find_local_files(path.parent, 999) == {}


def test_download_reuses_local_files(spoc_file, analysis):
    path, _ = spoc_file
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    assert download_sectors(12345, [7], analysis["download"], path.parent) == [path]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_download_fails_when_mast_lacks_a_sector(spoc_file, analysis, monkeypatch):
    class EmptySearch:
        table = {"sequence_number": []}

    monkeypatch.setattr(
        download.lk, "search_lightcurve", lambda *args, **kwargs: EmptySearch()
    )
    with pytest.raises(RuntimeError, match="were requested"):
        download_sectors(12345, [7, 8], analysis["download"], spoc_file[0].parent)


def test_describe_file(spoc_file):
    path, _ = spoc_file
    summary = describe_file(path, "pdcsap_flux")
    assert summary["sector"] == 7
    assert summary["cadence_seconds"] == 120
    assert summary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
