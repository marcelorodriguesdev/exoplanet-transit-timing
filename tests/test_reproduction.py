"""Fast check that the stored results can be reproduced without the network."""

import numpy as np
import pytest

from src.config import ROOT, load_analysis, load_json, load_target, target_values
from src.fitting import fit_all_transits
from src.oc import add_oc_columns, analyse_oc
from src.pipeline import load_results, matching_decay

BIN_TOLERANCE_SIGMA = 1.0


@pytest.fixture(scope="module")
def stored():
    return load_results(ROOT)


def test_main_result_from_stored_times(stored):
    target, expected = load_target(), load_json(ROOT / "results" / "oc_fit.json")
    values = target_values(target)
    table = add_oc_columns(stored["times"], values["period"], values["t0"])
    literature = load_json(ROOT / "config" / "literature.json")["decay_rates"]
    fit = analyse_oc(
        table, values, load_analysis()["oc"], literature, matching_decay(target)
    )
    assert fit["conclusion"] == expected["conclusion"]
    for block, name in (
        ("linear_ephemeris", "period_days"),
        ("quadratic_ephemeris", "dp_dt_ms_per_year"),
    ):
        assert fit[block][name] == pytest.approx(expected[block][name], rel=1e-3)


def test_refit_of_a_subset_agrees(stored, analysis):
    """Refit three transits from the stored binned windows with few steps."""
    values = target_values(load_target())
    analysis["download"]["exptime_seconds"] = (
        60 * analysis["site"]["gallery_bin_minutes"]
    )
    epochs = stored["times"]["epoch"].iloc[[5, 60, 110]].tolist()
    jobs = []
    for epoch in epochs:
        window = stored["windows"].query("epoch == @epoch").reset_index(drop=True)
        jobs.append((window, epoch, values["t0"] + epoch * values["period"]))
    table, _ = fit_all_transits(
        jobs, stored["shape"]["values"], values["period"], analysis, workers=3
    )
    reference = stored["times"].set_index("epoch").loc[epochs]
    difference = table.set_index("epoch")["time_bjd_tdb"] - reference["time_bjd_tdb"]
    assert np.all(
        np.abs(difference) < BIN_TOLERANCE_SIGMA * reference["uncertainty_days"]
    )


def test_stored_results_are_sane(stored):
    times, inventory = stored["times"], stored["inventory"]
    assert len(times) == (inventory["status"] == "fitted").sum()
    assert times["epoch"].is_unique
    assert times["oc_error_minutes"].between(0.1, 3.0).all()
    assert (times["oc_minutes"].abs() < 10).all()
    # Automatic updates use the short CI profile, which is not expected to converge.
    assert times.loc[times["mcmc_profile"] == "production", "converged"].all()
