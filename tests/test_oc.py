import numpy as np
import pandas as pd
import pytest

from src.config import load_analysis
from src.oc import (
    add_oc_columns,
    analyse_oc,
    assign_epochs,
    compare_with_literature,
    compute_oc_minutes,
    conclusion_text,
    ephemeris_from_fit,
    evaluate_polynomial,
    fit_polynomial,
    residual_scatter_minutes,
)

PERIOD, T0 = 1.0914, 2457000.0
MS_PER_YEAR = 365.25 * 86400e3


def simulate(rate_ms_per_year, error_days, rng):
    """Create transit times with a known period derivative."""
    epoch = np.arange(1000, 2500, 12)
    dp_de = rate_ms_per_year / MS_PER_YEAR * PERIOD
    time = T0 + PERIOD * epoch + 0.5 * dp_de * (epoch - 1700) ** 2
    noisy = time + error_days * rng.standard_normal(len(epoch))
    return pd.DataFrame(
        {"time_bjd_tdb": noisy, "uncertainty_days": error_days, "sector": 1}
    )


def test_epochs_and_oc():
    time = T0 + PERIOD * np.array([3, 10]) + np.array([2.0, -5.0]) / 1440
    epoch = assign_epochs(time, PERIOD, T0)
    assert epoch.tolist() == [3, 10]
    oc = compute_oc_minutes(time, epoch, PERIOD, T0)
    assert oc == pytest.approx([2.0, -5.0], abs=1e-4)


def test_add_oc_columns_sorts_and_converts():
    times = pd.DataFrame(
        {
            "time_bjd_tdb": [T0 + 2 * PERIOD, T0 + PERIOD],
            "uncertainty_days": [1 / 1440, 2 / 1440],
            "sector": [2, 1],
        }
    )
    table = add_oc_columns(times, PERIOD, T0)
    assert table["epoch"].tolist() == [1, 2]
    assert table["oc_error_minutes"].tolist() == pytest.approx([2.0, 1.0])


def test_polynomial_recovers_exact_coefficients():
    epoch = np.arange(100, 200)
    values = 1.0 + 0.01 * epoch + 0.002 * epoch**2
    fit = fit_polynomial(epoch, values, np.ones(100), 2)
    assert fit["coefficients"][2] == pytest.approx(0.002)
    assert evaluate_polynomial(fit, epoch) == pytest.approx(values)


def test_polynomial_needs_enough_points():
    with pytest.raises(ValueError, match="cannot constrain"):
        fit_polynomial(np.arange(3), np.arange(3), np.ones(3), 2)


def test_recovers_injected_decay():
    settings = load_analysis()["oc"]
    table = add_oc_columns(simulate(-300.0, 3e-4, np.random.default_rng(2)), PERIOD, T0)
    fit = analyse_oc(table, {"period": PERIOD, "t0": T0}, settings, [])
    decay = fit["quadratic_ephemeris"]
    pull = (decay["dp_dt_ms_per_year"] + 300.0) / decay["dp_dt_error"]
    assert abs(pull) < 3.5
    assert fit["decay_supported_by_these_data"]


def test_does_not_claim_decay_for_constant_period():
    settings = load_analysis()["oc"]
    table = add_oc_columns(simulate(0.0, 3e-4, np.random.default_rng(4)), PERIOD, T0)
    fit = analyse_oc(table, {"period": PERIOD, "t0": T0}, settings, [])
    assert not fit["decay_supported_by_these_data"]
    assert "do not support" in fit["conclusion"]


def test_large_oc_is_flagged():
    table = add_oc_columns(simulate(0.0, 3e-4, np.random.default_rng(4)), PERIOD, T0)
    table.loc[0, "oc_minutes"] = 12.0
    fit = analyse_oc(table, {"period": PERIOD, "t0": T0}, load_analysis()["oc"], [])
    assert fit["large_oc_epochs"] == [1000]


def test_ephemeris_from_linear_fit():
    epoch = np.arange(0, 50)
    fit = fit_polynomial(epoch, 0.0144 * epoch, np.ones(50), 1)
    result = ephemeris_from_fit(fit, PERIOD, T0)
    assert result["period_days"] == pytest.approx(PERIOD + 1e-5)
    assert "dp_dt_ms_per_year" not in result


def test_compare_with_literature():
    entry = {"decay_rate_ms_per_year": -30.0, "error_ms_per_year": 3.0}
    assert compare_with_literature(-20.0, 4.0, [entry])[0][
        "difference_sigma"
    ] == pytest.approx(2.0)


def test_conclusion_text():
    settings = load_analysis()["oc"]
    assert "support a detection" in conclusion_text(True, 5.0, 20.0, settings)


def test_residual_scatter_matches_the_injected_noise():
    error_days = 3e-4
    table = add_oc_columns(
        simulate(-300.0, error_days, np.random.default_rng(6)), PERIOD, T0
    )
    fit = fit_polynomial(
        table["epoch"], table["oc_minutes"], table["oc_error_minutes"], 2
    )
    scatter = residual_scatter_minutes(table, fit)
    assert scatter == pytest.approx(error_days * 1440, rel=0.2)
