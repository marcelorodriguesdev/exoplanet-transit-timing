import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean_sector
from src.fitting import (
    bin_light_curve,
    cut_window,
    expected_timing_error,
    fit_all_transits,
    fit_mid_transit_time,
    fit_transit_shape,
    gaussian_log_likelihood,
    inclination_degrees,
    limb_darkening_from_q,
    make_model,
    predict_transits,
    run_sampler,
    transit_bounds,
    transit_flux,
    window_problem,
)
from src.pipeline import collect_windows
from tests.conftest import CADENCE_DAYS, NOISE, transit_signal


def make_window(offset_minutes, radius_ratio, rng):
    time = np.arange(-0.1875, 0.1875, CADENCE_DAYS)
    flux = transit_signal(time, [offset_minutes / 1440.0], radius_ratio)
    flux = flux * (1.0005 + 0.002 * time) + NOISE * rng.standard_normal(len(time))
    return pd.DataFrame(
        {"dt": time, "flux": flux, "flux_err": NOISE, "sector": 7, "time": time}
    )


def test_recovers_injected_times_and_depths(shape, analysis):
    """Main correctness test: injected values return within the uncertainties."""
    rng = np.random.default_rng(3)
    offsets = [0.0, 4.0, -7.5, 20.0]
    ratios = [0.118, 0.112, 0.122, 0.118]
    jobs = [
        (make_window(offset, ratio, rng), epoch, 2458900.0 + epoch)
        for epoch, (offset, ratio) in enumerate(zip(offsets, ratios, strict=True))
    ]
    table, _ = fit_all_transits(jobs, shape, 1.1, analysis, workers=4)
    truth = 2458900.0 + table["epoch"] + np.array(offsets) / 1440.0
    time_pull = (table["time_bjd_tdb"] - truth) / table["uncertainty_days"]
    ratio_pull = (table["radius_ratio"] - ratios) / table["radius_ratio_error"]
    assert np.all(np.abs(time_pull) < 3.5)
    assert np.all(np.abs(ratio_pull) < 3.5)
    assert np.mean(time_pull**2) < 4.0
    assert table["uncertainty_days"].between(5 / 86400, 90 / 86400).all()
    assert table["error_scale"].between(0.85, 1.15).all()


def test_recovers_times_through_cleaning(spoc_file, values, shape, analysis):
    path, injected = spoc_file
    data = clean_sector(path, values, analysis)
    jobs, inventory = collect_windows(data, values, analysis)
    assert len(inventory) == len(injected)
    chosen = jobs[1:4]
    table, _ = fit_all_transits(chosen, shape, values["period"], analysis, workers=3)
    truth = table["epoch"].map(injected)
    pull = (table["time_bjd_tdb"] - truth) / table["uncertainty_days"]
    assert np.all(np.abs(pull) < 3.5)


def test_fit_is_reproducible(shape, analysis):
    window = make_window(2.0, 0.118, np.random.default_rng(5))
    analysis["mcmc"] |= {"walkers": 12, "steps": 200, "burn_in": 50}
    first, _ = fit_mid_transit_time(window, 3, 0.0, shape, 1.1, analysis)
    second, _ = fit_mid_transit_time(window, 3, 0.0, shape, 1.1, analysis)
    assert first == second


def test_shape_fit_recovers_radius_ratio(values, analysis):
    rng = np.random.default_rng(8)
    windows = [make_window(0.0, 0.118, rng) for _ in range(12)]
    result = fit_transit_shape(windows, values, analysis)
    error = result["uncertainties"]["radius_ratio"]
    assert abs(result["values"]["radius_ratio"] - 0.118) < 4 * error
    assert 0 < error < 0.005


def test_model_and_flux(shape, analysis):
    time = np.linspace(-0.15, 0.15, 101)
    params, model = make_model(time, shape, 1.1, analysis["model"], CADENCE_DAYS)
    flux = transit_flux(np.array([0.0, 0.118, 1.01, 0.0, 0.0]), time, params, model)
    assert flux[0] == pytest.approx(1.01)
    assert np.argmin(flux) == pytest.approx(50, abs=1)


def test_inclination():
    assert inclination_degrees(0.0, 3.0) == pytest.approx(90.0)
    assert inclination_degrees(1.5, 3.0) == pytest.approx(60.0)


def test_limb_darkening_conversion():
    u1, u2 = limb_darkening_from_q(0.25, 0.5)
    assert (u1, u2) == pytest.approx((0.5, 0.0))


def test_gaussian_log_likelihood():
    value = gaussian_log_likelihood(np.zeros(2), np.ones(2), 0.0)
    assert value == pytest.approx(-np.log(2 * np.pi))


def test_transit_bounds_are_ordered(analysis):
    bounds = transit_bounds(analysis["priors"])
    assert np.all(bounds[:, 0] < bounds[:, 1])
    assert bounds[0, 1] == pytest.approx(60 / 1440)


def test_run_sampler_recovers_a_gaussian():
    samples, diagnostics = run_sampler(
        lambda theta: float(-0.5 * np.sum(((theta - 0.2) / 0.1) ** 2)),
        np.array([0.0, 0.0]),
        np.array([[-5.0, 5.0], [-5.0, 5.0]]),
        {"walkers": 16, "steps": 3000, "burn_in": 500},
        {"min_autocorrelation_times": 50, "acceptance_fraction": [0.15, 0.8]},
        [1, 2],
    )
    assert samples.mean(axis=0) == pytest.approx([0.2, 0.2], abs=0.02)
    assert samples.std(axis=0) == pytest.approx([0.1, 0.1], abs=0.02)
    assert diagnostics["converged"]


def test_predict_transits():
    predicted = predict_transits(np.array([10.5, 14.5]), 1.0, 0.0)
    assert [epoch for epoch, _ in predicted] == [11, 12, 13, 14]


def test_cut_window():
    data = pd.DataFrame({"time": np.arange(10.0)})
    assert cut_window(data, 5.0, 1.5)["dt"].tolist() == [-1.0, 0.0, 1.0]


def test_window_problem_reports_missing_ingress(analysis):
    window = make_window(0.0, 0.118, np.random.default_rng(1))
    settings = analysis["window"]
    good = window_problem(window, 0.125, 0.1875, CADENCE_DAYS, settings)
    gap = window[np.abs(window["dt"] + 0.0625) > 0.02]
    bad = window_problem(gap, 0.125, 0.1875, CADENCE_DAYS, settings)
    empty = window_problem(window[:20], 0.125, 0.1875, CADENCE_DAYS, settings)
    assert good is None
    assert bad.startswith("ingress coverage")
    assert empty.startswith("window coverage")


def test_bin_light_curve():
    window = pd.DataFrame(
        {"dt": [0.1, 0.2, 1.1], "flux": [1.0, 3.0, 5.0], "flux_err": [0.3, 0.4, 0.1]}
    )
    binned = bin_light_curve(window, 1.0)
    assert binned["flux"].tolist() == [2.0, 5.0]
    assert binned["flux_err"].tolist() == pytest.approx([0.25, 0.1])


def test_expected_timing_error_matches_mcmc(shape, analysis):
    window = make_window(0.0, 0.118, np.random.default_rng(12))
    result, _ = fit_mid_transit_time(window, 1, 0.0, shape, 1.1, analysis)
    expected = expected_timing_error(shape, 1.1, 0.125, NOISE, analysis)
    assert result["uncertainty_days"] == pytest.approx(expected, rel=0.2)
    doubled = expected_timing_error(shape, 1.1, 0.125, 2 * NOISE, analysis)
    assert doubled == pytest.approx(2 * expected)
