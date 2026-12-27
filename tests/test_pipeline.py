import json
import shutil
from datetime import date

import numpy as np
import pytest

from src import update
from src.config import ROOT, load_json
from src.oc import check_published_ephemeris, published_decay_minutes
from src.pipeline import (
    bin_windows,
    build_metadata,
    collect_windows,
    load_results,
    matching_decay,
    measure_sectors,
    write_results,
)
from src.update import (
    build_diff_report,
    log_accesses,
    merge_measurements,
    refresh_reference_dates,
    run_update,
)
from tests.conftest import VALUES, write_spoc_file

DAY = date(2030, 1, 2)
OFFSETS = np.array([0.0, 2.0, -3.0])
QUICK_MCMC = {"walkers": 16, "steps": 200, "burn_in": 100, "shape_steps": 300}


@pytest.fixture(scope="module")
def processed_project(tmp_path_factory):
    """Small repository with one processed sector and one waiting sector."""
    tmp_path = tmp_path_factory.mktemp("project")
    shutil.copytree(ROOT / "config", tmp_path / "config")
    shutil.copytree(ROOT / "references", tmp_path / "references")
    analysis = load_json(tmp_path / "config" / "analysis.json")
    analysis["mcmc_profiles"]["ci"] = QUICK_MCMC
    (tmp_path / "config" / "analysis.json").write_text(json.dumps(analysis))
    target = load_json(tmp_path / "config" / "target.json")
    for name, value in VALUES.items():
        target["parameters"][name]["value"] = value
    target["planet"] = "Test b"
    (tmp_path / "config" / "target.json").write_text(json.dumps(target))
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(21)
    injected = {}
    for sector, start in ((7, 109.45), (8, 119.35)):
        _, truth = write_spoc_file(raw, sector, 2458800.3 + start, 4.4, OFFSETS, rng)
        injected |= truth
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TRANSIT_MCMC_PROFILE", "ci")
        measured = measure_sectors([7], tmp_path, 4, reuse_shape=False)
        write_results(measured, tmp_path)
    return tmp_path, injected


@pytest.fixture
def project(processed_project, tmp_path, monkeypatch):
    """Private copy of the processed repository for one test."""
    source, injected = processed_project
    monkeypatch.setenv("TRANSIT_MCMC_PROFILE", "ci")
    root = tmp_path / "repository"
    shutil.copytree(source, root)
    return root, injected


def archive_answer(**changes):
    return {
        "period": VALUES["period"],
        "period_error": 1e-7,
        "t0": VALUES["t0"],
        "t0_error": 1e-4,
        "duration": VALUES["duration"],
        "duration_error": 1e-3,
        "reference": "Leonardi et al. 2024",
        "row_update": "2030-01-01",
        "release_date": "2030-01-01",
        "url": "https://example.org/tap",
        **changes,
    }


def fake_archives(monkeypatch, sectors, **changes):
    rows = [
        {"sequence_number": s, "t_exptime": 120.0, "dataURL": "x-s_lc.fits"}
        for s in sectors
    ]
    monkeypatch.setattr(
        update, "query_current_ephemeris", lambda planet: archive_answer(**changes)
    )
    monkeypatch.setattr(update, "query_observations", lambda tic_id: rows)
    monkeypatch.setattr(update, "render_references", lambda root: None)


def test_update_adds_a_new_sector(project, monkeypatch):
    root, injected = project
    fake_archives(monkeypatch, [7, 8])
    before = load_results(root)["times"]
    report = run_update(root, DAY, workers=4)
    after = load_results(root)["times"]
    assert report.name == "diff_2030-01-02.md"
    assert "New sectors: 8" in report.read_text(encoding="utf-8")
    assert set(after["sector"]) == {7, 8}
    old = after[after["sector"] == 7].reset_index(drop=True)
    assert np.allclose(old["time_bjd_tdb"], before["time_bjd_tdb"], atol=2e-7, rtol=0)
    pull = (after["time_bjd_tdb"] - after["epoch"].map(injected)) / after[
        "uncertainty_days"
    ]
    assert np.all(np.abs(pull) < 4)
    manifest = load_json(root / "data" / "manifest.json")
    assert [entry["sector"] for entry in manifest["sectors"]] == [7, 8]
    log = (root / "references" / "access_log.csv").read_text(encoding="utf-8")
    assert log.count("2030-01-02") == 2


def test_update_without_news_writes_no_report(project, monkeypatch):
    root, _ = project
    fake_archives(monkeypatch, [7])
    assert run_update(root, DAY, workers=1) is None
    assert not list((root / "results").glob("diff_*.md"))


def test_update_with_a_new_ephemeris(project, monkeypatch):
    root, _ = project
    fake_archives(
        monkeypatch, [7], t0=VALUES["t0"] + 1 / 1440, reference="Other et al. 2030"
    )
    before = load_results(root)["times"]["oc_minutes"]
    report = run_update(root, DAY, workers=1)
    after = load_results(root)["times"]["oc_minutes"]
    assert "changed since the previous run" in report.read_text(encoding="utf-8")
    assert (before - after).to_numpy() == pytest.approx(1.0, abs=1e-3)
    assert load_json(root / "results/oc_fit.json")["published_ephemeris"] is None


def test_measure_sectors_fails_without_transits(project, monkeypatch):
    root, _ = project
    monkeypatch.setattr("src.pipeline.collect_windows", lambda *args: ([], []))
    with pytest.raises(RuntimeError, match="No usable transit"):
        measure_sectors([7], root, 1, reuse_shape=True)


def test_collect_windows_reports_gaps(spoc_file, values, analysis):
    from src.cleaning import clean_sector

    data = clean_sector(spoc_file[0], values, analysis)
    _, full = collect_windows(data, values, analysis)
    predicted = full[2]["predicted_bjd_tdb"]
    gap = data[np.abs(data["time"] - predicted) > 0.1]
    jobs, inventory = collect_windows(gap, values, analysis)
    assert inventory[2]["status"] == "skipped"
    assert inventory[2]["reason"]
    assert len(jobs) == sum(row["status"] == "fitted" for row in inventory)


def test_merge_measurements(project):
    root, _ = project
    old = load_results(root)
    new = {**old, "files": [{"sector": 1}]}
    merged = merge_measurements(old, new)
    assert len(merged["times"]) == 2 * len(old["times"])
    assert merged["files"][0]["sector"] == 1


def test_diff_report_flags_unconverged_chains(project):
    fit = load_json(project[0] / "results" / "oc_fit.json")
    text = build_diff_report(DAY, [], fit, fit, "Note.", 3)
    assert "unconverged chains: 3" in text
    assert "New sectors: none" in text


def test_logging_and_reference_dates(project, monkeypatch):
    root, _ = project
    monkeypatch.setattr(update, "render_references", lambda path: None)
    log_accesses(root, DAY, archive_answer(), 12345, [7])
    log = (root / "references" / "access_log.csv").read_text(encoding="utf-8")
    assert "https://example.org/tap,2030-01-02" in log
    refresh_reference_dates(root, DAY)
    entries = json.loads((root / "references" / "references.json").read_text("utf-8"))
    changed = {e["id"] for e in entries if e["accessed"]["date-parts"][0][0] == 2030}
    assert changed == {"nea-ps", "mast-tess"}


def test_matching_decay():
    target = {
        "parameters": {"t0": {"reference": "A"}},
        "published_decay": {"applies_to": "A"},
    }
    assert matching_decay(target) == {"applies_to": "A"}
    target["parameters"]["t0"]["reference"] = "B"
    assert matching_decay(target) is None


def test_published_ephemeris_check(project):
    table = load_results(project[0])["times"]
    epoch = table["epoch"].to_numpy()
    decay = {"dp_de": -1e-5, "dp_de_error": 1e-8, "applies_to": "A"}
    values = {"t0_error": 1e-5, "period_error": 1e-8}
    table["oc_minutes"] = published_decay_minutes(epoch, -1e-5)
    good = check_published_ephemeris(table, values, decay, 3.0)
    assert good["consistent_with_decay"]
    assert good["chi2_with_decay"] == pytest.approx(0.0)
    table["oc_minutes"] += 10.0
    assert not check_published_ephemeris(table, values, decay, 3.0)[
        "consistent_with_decay"
    ]


def test_metadata_records_versions(project, analysis):
    metadata = build_metadata([], {}, analysis)
    assert metadata["seed"] == analysis["seed"]
    assert metadata["packages"]["emcee"]


def test_bin_windows(project):
    windows = load_results(project[0])["windows"]
    assert len(bin_windows(windows, 60.0)) < len(windows)
