import json
import shutil
from datetime import date

import pytest

from src.access_log import append_access
from src.config import ROOT, load_analysis, load_json, load_target, save_json
from src.config import target_values as read_values
from src.figures import oc_curves, oc_figure, save_oc_png, transit_gallery
from src.references import access_dates, render_references, set_access_date
from src.run_all import sectors_to_process
from src.site import (
    convergence_table,
    data_table,
    literature_table,
    load_site_data,
    metric_cards,
    reference_dates_table,
    result_markdown,
    sector_residual_table,
    settings_table,
    shape_table,
    skipped_table,
    software_table,
    sortable_times_table,
    timing_error_table,
)

ENTRIES = [
    {"id": "a", "title": "A", "accessed": {"date-parts": [[2020, 1, 2]]}},
    {"id": "b", "title": "B", "accessed": {"date-parts": [[2020, 1, 2]]}},
]


@pytest.fixture(scope="module")
def data():
    return load_site_data()


def test_json_round_trip(tmp_path):
    save_json(tmp_path / "new" / "x.json", {"a": "−"})
    assert load_json(tmp_path / "new" / "x.json") == {"a": "−"}


def test_every_target_value_has_source_and_date():
    target = load_target()
    assert read_values(target)["tic_id"] == 86396382
    for entry in target["parameters"].values():
        assert entry["url"].startswith("https://")
        date.fromisoformat(entry["access_date"])


def test_mcmc_profile_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("TRANSIT_MCMC_PROFILE", raising=False)
    production = load_analysis()["mcmc"]
    monkeypatch.setenv("TRANSIT_MCMC_PROFILE", "ci")
    reduced = load_analysis()["mcmc"]
    assert reduced["steps"] < production["steps"]
    assert reduced["walkers"] < production["walkers"]
    monkeypatch.setenv("TRANSIT_MCMC_PROFILE", "typo")
    with pytest.raises(ValueError, match="Unknown MCMC profile"):
        load_analysis()


def test_access_log(tmp_path):
    log = tmp_path / "log.csv"
    append_access(log, "https://a", "2030-01-01", "x, y", "verified")
    append_access(log, "https://b", "2030-01-01", "", "unverified: offline")
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "url,access_date,excerpt_used,status"
    assert lines[1] == 'https://a,2030-01-01,"x, y",verified'
    with pytest.raises(ValueError, match="Invalid access status"):
        append_access(log, "https://c", "2030-01-01", "", "maybe")


def test_set_access_date():
    updated = set_access_date(ENTRIES, {"b"}, date(2030, 5, 6))
    assert access_dates(updated) == {"A": "2020-01-02", "B": "2030-05-06"}
    assert access_dates(ENTRIES)["B"] == "2020-01-02"
    with pytest.raises(KeyError, match="Unknown references"):
        set_access_date(ENTRIES, {"z"}, date(2030, 5, 6))


@pytest.mark.skipif(shutil.which("quarto") is None, reason="Quarto not installed")
def test_reference_list_is_up_to_date(tmp_path):
    for name in ("references/references.json", "site/apa.csl"):
        (tmp_path / name).parent.mkdir()
        shutil.copy(ROOT / name, tmp_path / name)
    render_references(tmp_path)
    stored = (ROOT / "references" / "references.md").read_text(encoding="utf-8")
    assert (tmp_path / "references/references.md").read_text("utf-8") == stored


def test_sectors_to_process():
    assert sectors_to_process([43, 20], None) == [20, 43]
    assert sectors_to_process([20], {"sectors": [{"sector": 99}]}) == [20, 99]


def test_figures(data, tmp_path):
    curves = oc_curves(data["times"], data["fit"])
    assert {"linear", "quadratic", "published"} <= set(curves)
    figure = oc_figure(data["times"], data["fit"], load_target())
    assert len(figure.data[0].x) == data["fit"]["n_transits"]
    sector = int(data["times"]["sector"].iloc[0])
    gallery = transit_gallery(data["windows"], sector, 4, load_target())
    assert len(gallery.data) == 2 * (data["times"]["sector"] == sector).sum()
    save_oc_png(data["times"], data["fit"], load_target(), tmp_path / "oc.png")
    assert (tmp_path / "oc.png").stat().st_size > 10000


def test_figure_without_published_decay(data):
    fit = {**data["fit"], "published_ephemeris": None}
    assert "published" not in oc_curves(data["times"], fit)
    assert len(oc_figure(data["times"], fit, load_target()).data) == 3
    assert result_markdown(fit) == fit["conclusion"]


def test_site_tables(data):
    fit, metadata = data["fit"], data["metadata"]
    n_transits = fit["n_transits"]
    assert data["fit"]["conclusion"] in result_markdown(fit)
    assert metric_cards(fit, load_target()).count('class="metric"') == 6
    assert sortable_times_table(data["times"]).count("<tr>") == n_transits + 1
    assert len(literature_table(fit)) == len(fit["literature"]) + 1
    assert sector_residual_table(fit)["Transits"].sum() == n_transits
    assert len(timing_error_table(data)) == 4
    assert reference_dates_table()["Last access"].str.match(r"\d{4}-\d\d-\d\d").all()
    sectors = data_table(metadata["data"], data["inventory"])
    assert sectors["Transits fitted"].sum() == n_transits
    skipped = skipped_table(data["inventory"])
    assert len(skipped) + n_transits == len(data["inventory"])
    assert len(convergence_table(data["times"], data["shape"])) == 2
    assert "seed" not in settings_table(metadata["analysis"], ["oc"])["Block"].values
    assert len(shape_table(data["shape"])) == 5
    assert "batman-package" in software_table(metadata)["Package"].values


def test_no_reference_is_logged_without_a_date():
    entries = json.loads((ROOT / "references/references.json").read_text("utf-8"))
    assert len(access_dates(entries)) == len(entries)
