"""Compute O-C values and compare linear and quadratic ephemerides."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MINUTES_PER_DAY = 1440.0
MILLISECONDS_PER_YEAR = 365.25 * 86400.0 * 1000.0


def assign_epochs(time: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Find the transit number closest to each time.

    Parameters
    ----------
    time : numpy.ndarray
        Mid-transit times in BJD_TDB.
    period : float
        Orbital period in days.
    t0 : float
        Reference transit time in BJD_TDB.

    Returns
    -------
    numpy.ndarray
        Integer epochs.
    """
    return np.rint((np.asarray(time) - t0) / period).astype(int)


def compute_oc_minutes(
    time: np.ndarray, epoch: np.ndarray, period: float, t0: float
) -> np.ndarray:
    """Compute observed minus predicted transit times.

    Parameters
    ----------
    time : numpy.ndarray
        Measured mid-transit times in BJD_TDB.
    epoch : numpy.ndarray
        Transit numbers.
    period : float
        Orbital period in days.
    t0 : float
        Reference transit time in BJD_TDB.

    Returns
    -------
    numpy.ndarray
        O-C in minutes. Negative values mean early transits.
    """
    elapsed = np.asarray(time, dtype=float) - t0
    return (elapsed - np.asarray(epoch) * period) * MINUTES_PER_DAY


def add_oc_columns(times: pd.DataFrame, period: float, t0: float) -> pd.DataFrame:
    """Add epochs and O-C columns for a given ephemeris.

    Parameters
    ----------
    times : pandas.DataFrame
        Table with ``time_bjd_tdb`` and ``uncertainty_days``.
    period : float
        Orbital period in days.
    t0 : float
        Reference transit time in BJD_TDB.

    Returns
    -------
    pandas.DataFrame
        Copy sorted by epoch, with ``oc_minutes`` and ``oc_error_minutes``.
    """
    table = times.copy()
    table["epoch"] = assign_epochs(table["time_bjd_tdb"], period, t0)
    table["oc_minutes"] = compute_oc_minutes(
        table["time_bjd_tdb"], table["epoch"], period, t0
    )
    table["oc_error_minutes"] = table["uncertainty_days"] * MINUTES_PER_DAY
    first = [
        "epoch",
        "time_bjd_tdb",
        "uncertainty_days",
        "oc_minutes",
        "oc_error_minutes",
        "sector",
    ]
    others = [name for name in table.columns if name not in first]
    return table[first + others].sort_values("epoch").reset_index(drop=True)


def fit_polynomial(
    epoch: np.ndarray, oc_minutes: np.ndarray, error_minutes: np.ndarray, degree: int
) -> dict[str, Any]:
    """Fit a weighted polynomial to O-C against centred epoch.

    Parameters
    ----------
    epoch : numpy.ndarray
        Transit numbers.
    oc_minutes, error_minutes : numpy.ndarray
        O-C values and uncertainties in minutes.
    degree : int
        Polynomial degree: 1 for a line, 2 for a parabola.

    Returns
    -------
    dict
        Coefficients in minutes per epoch**k (constant first), formal errors,
        errors scaled by the square root of the reduced chi-square when it is
        above 1, chi-square, degrees of freedom and BIC.

    Raises
    ------
    ValueError
        If there are not more points than parameters.
    """
    epoch = np.asarray(epoch, dtype=float)
    values = np.asarray(oc_minutes, dtype=float)
    error = np.asarray(error_minutes, dtype=float)
    n_parameters = degree + 1
    dof = len(epoch) - n_parameters
    if dof <= 0:
        raise ValueError(f"{len(epoch)} transits cannot constrain degree {degree}")
    reference = int(round(np.average(epoch, weights=error**-2)))
    span = max(np.max(np.abs(epoch - reference)), 1.0)
    design = np.vander((epoch - reference) / span, n_parameters, increasing=True)
    weighted = design / error[:, None]
    covariance = np.linalg.inv(weighted.T @ weighted)
    solution = covariance @ weighted.T @ (values / error)
    chi2 = float(np.sum(((values - design @ solution) / error) ** 2))
    powers = span ** np.arange(n_parameters)
    formal = np.sqrt(np.diag(covariance)) / powers
    scale = max(1.0, float(np.sqrt(chi2 / dof)))
    return {
        "reference_epoch": reference,
        "coefficients": (solution / powers).tolist(),
        "formal_errors": formal.tolist(),
        "scaled_errors": (formal * scale).tolist(),
        "error_scale": scale,
        "chi2": chi2,
        "dof": dof,
        "reduced_chi2": chi2 / dof,
        "bic": chi2 + n_parameters * float(np.log(len(epoch))),
    }


def evaluate_polynomial(fit: dict[str, Any], epoch: np.ndarray) -> np.ndarray:
    """Evaluate a fit from `fit_polynomial`.

    Parameters
    ----------
    fit : dict
        Output of `fit_polynomial`.
    epoch : numpy.ndarray
        Transit numbers.

    Returns
    -------
    numpy.ndarray
        O-C in minutes.
    """
    centred = np.asarray(epoch, dtype=float) - fit["reference_epoch"]
    return np.polynomial.polynomial.polyval(centred, fit["coefficients"])


def residual_scatter_minutes(table: pd.DataFrame, fit: dict[str, Any]) -> float:
    """Measure the scatter of O-C around a polynomial fit.

    The value uses only the measured times, not their reported errors. It is
    an independent check of the size of those errors.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of `add_oc_columns`.
    fit : dict
        Output of `fit_polynomial`.

    Returns
    -------
    float
        Standard deviation in minutes, corrected for the fitted parameters.
    """
    residual = table["oc_minutes"] - evaluate_polynomial(fit, table["epoch"])
    return float(np.sqrt(np.sum(residual**2) / fit["dof"]))


def ephemeris_from_fit(
    fit: dict[str, Any], period: float, t0: float
) -> dict[str, float]:
    """Convert an O-C fit to a transit ephemeris.

    Parameters
    ----------
    fit : dict
        Output of `fit_polynomial`.
    period : float
        Reference period in days used to compute O-C.
    t0 : float
        Reference transit time in BJD_TDB used to compute O-C.

    Returns
    -------
    dict
        Time (BJD_TDB) and period (days) at the reference epoch. A quadratic
        fit adds the period derivative in days per epoch and in ms per year.
    """
    c, e = fit["coefficients"], fit["scaled_errors"]
    result = {
        "epoch": fit["reference_epoch"],
        "t0_bjd_tdb": t0 + fit["reference_epoch"] * period + c[0] / MINUTES_PER_DAY,
        "t0_error_days": e[0] / MINUTES_PER_DAY,
        "period_days": period + c[1] / MINUTES_PER_DAY,
        "period_error_days": e[1] / MINUTES_PER_DAY,
    }
    if len(c) > 2:
        per_epoch = 2.0 * c[2] / MINUTES_PER_DAY
        per_epoch_error = 2.0 * e[2] / MINUTES_PER_DAY
        to_ms_per_year = MILLISECONDS_PER_YEAR / result["period_days"]
        result |= {
            "dp_de_days_per_epoch": per_epoch,
            "dp_de_error": per_epoch_error,
            "dp_dt_ms_per_year": per_epoch * to_ms_per_year,
            "dp_dt_error": per_epoch_error * to_ms_per_year,
        }
    return result


def compare_with_literature(
    rate: float, error: float, entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compare a decay rate with published values.

    Parameters
    ----------
    rate, error : float
        Measured period derivative and uncertainty in ms per year.
    entries : list of dict
        Published rates in ms per year, with source and status.

    Returns
    -------
    list of dict
        Entries with the difference in units of the combined uncertainty.
    """
    compared = []
    for entry in entries:
        combined = np.hypot(error, entry["error_ms_per_year"])
        difference = (rate - entry["decay_rate_ms_per_year"]) / combined
        compared.append({**entry, "difference_sigma": float(difference)})
    return compared


def published_decay_minutes(epoch: np.ndarray, dp_de: float) -> np.ndarray:
    """Predict O-C for a published decay term.

    The reference period must be the instantaneous period at epoch zero.

    Parameters
    ----------
    epoch : numpy.ndarray
        Transit numbers.
    dp_de : float
        Period derivative in days per epoch.

    Returns
    -------
    numpy.ndarray
        O-C in minutes.
    """
    return 0.5 * dp_de * np.asarray(epoch, dtype=float) ** 2 * MINUTES_PER_DAY


def check_published_ephemeris(
    table: pd.DataFrame,
    values: dict[str, Any],
    decay: dict[str, Any],
    threshold_sigma: float,
) -> dict[str, Any]:
    """Compare the measured times with the published ephemeris, without a fit.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of `add_oc_columns`.
    values : dict
        Target values, with ``period_error`` and ``t0_error`` in days.
    decay : dict
        Published ``dp_de`` and ``dp_de_error`` in days per epoch.
    threshold_sigma : float
        Largest mean offset, in sigma, that counts as agreement.

    Returns
    -------
    dict
        Chi-square with and without the decay term, and the weighted mean
        residual in minutes with its measurement and ephemeris uncertainties.
    """
    epoch = table["epoch"].to_numpy(dtype=float)
    observed = table["oc_minutes"].to_numpy()
    error = table["oc_error_minutes"].to_numpy()
    residual = observed - published_decay_minutes(epoch, decay["dp_de"])
    weights = error**-2
    mean = float(np.average(residual, weights=weights))
    mean_epoch = float(np.average(epoch, weights=weights))
    measurement = float(np.sum(weights) ** -0.5)
    ephemeris = MINUTES_PER_DAY * float(
        np.sqrt(
            values["t0_error"] ** 2
            + (mean_epoch * values["period_error"]) ** 2
            + (0.5 * mean_epoch**2 * decay["dp_de_error"]) ** 2
        )
    )
    offset_sigma = abs(mean) / float(np.hypot(measurement, ephemeris))
    return {
        "dp_de": decay["dp_de"],
        "reference": decay["applies_to"],
        "chi2_constant_period": float(np.sum((observed / error) ** 2)),
        "chi2_with_decay": float(np.sum((residual / error) ** 2)),
        "n_transits": len(table),
        "mean_residual_minutes": mean,
        "measurement_error_minutes": measurement,
        "ephemeris_error_minutes": ephemeris,
        "offset_sigma": offset_sigma,
        "consistent_with_decay": bool(offset_sigma < threshold_sigma),
        "sector_residuals": _mean_by_sector(table["sector"], residual, weights),
    }


def _mean_by_sector(
    sectors: pd.Series, residual: np.ndarray, weights: np.ndarray
) -> list[dict[str, float]]:
    """Average residuals (minutes) in each sector, with their errors."""
    rows = []
    for sector in sorted(sectors.unique()):
        inside = (sectors == sector).to_numpy()
        rows.append(
            {
                "sector": int(sector),
                "n_transits": int(inside.sum()),
                "mean_minutes": float(
                    np.average(residual[inside], weights=weights[inside])
                ),
                "error_minutes": float(np.sum(weights[inside]) ** -0.5),
            }
        )
    return rows


def analyse_oc(
    table: pd.DataFrame,
    values: dict[str, Any],
    settings: dict[str, float],
    literature: list[dict[str, Any]],
    published_decay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit both ephemerides and state what the data support.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of `add_oc_columns`.
    values : dict
        Target values: ``period`` (days) and ``t0`` (BJD_TDB).
    settings : dict
        The ``oc`` block of the analysis configuration.
    literature : list of dict
        Published decay rates in ms per year.
    published_decay : dict or None
        Decay term that belongs to the reference ephemeris, when there is one.

    Returns
    -------
    dict
        Fits, ephemerides, significance, comparison and conclusion.
    """
    columns = (table["epoch"], table["oc_minutes"], table["oc_error_minutes"])
    linear = fit_polynomial(*columns, degree=1)
    quadratic = fit_polynomial(*columns, degree=2)
    decay = ephemeris_from_fit(quadratic, values["period"], values["t0"])
    significance = abs(decay["dp_dt_ms_per_year"]) / decay["dp_dt_error"]
    # Scale both BICs by the same factor so excess scatter does not favour
    # the model with more parameters.
    delta_chi2 = (linear["chi2"] - quadratic["chi2"]) / quadratic["error_scale"] ** 2
    delta_bic = float(delta_chi2 - np.log(len(table)))
    supported = bool(
        decay["dp_dt_ms_per_year"] < 0
        and significance >= settings["detection_sigma"]
        and delta_bic >= settings["delta_bic_threshold"]
    )
    published = (
        check_published_ephemeris(
            table, values, published_decay, settings["detection_sigma"]
        )
        if published_decay
        else None
    )
    large = table.loc[table["oc_minutes"].abs() > settings["large_oc_minutes"], "epoch"]
    return {
        "n_transits": len(table),
        "linear": linear,
        "quadratic": quadratic,
        "linear_ephemeris": ephemeris_from_fit(linear, values["period"], values["t0"]),
        "quadratic_ephemeris": decay,
        "decay_significance_sigma": float(significance),
        "delta_bic_linear_minus_quadratic": delta_bic,
        "decay_supported_by_these_data": supported,
        "conclusion": conclusion_text(supported, significance, delta_bic, settings),
        "median_oc_minutes": float(table["oc_minutes"].median()),
        "median_uncertainty_minutes": float(table["oc_error_minutes"].median()),
        "large_oc_epochs": [int(epoch) for epoch in large],
        "published_ephemeris": published,
        "literature": compare_with_literature(
            decay["dp_dt_ms_per_year"], decay["dp_dt_error"], literature
        ),
    }


def conclusion_text(
    supported: bool,
    significance: float,
    delta_bic: float,
    settings: dict[str, float],
) -> str:
    """Write the conclusion about orbital decay in one sentence.

    Parameters
    ----------
    supported : bool
        Whether both detection criteria are met.
    significance : float
        Size of the quadratic term in units of its uncertainty.
    delta_bic : float
        BIC of the line minus BIC of the parabola.
    settings : dict
        The ``oc`` block of the analysis configuration.

    Returns
    -------
    str
        Conclusion with the criteria used.
    """
    verdict = "support" if supported else "do not support, on their own,"
    return (
        f"The TESS transit times analysed here {verdict} a detection of orbital "
        f"decay: the quadratic term has a significance of {significance:.1f} sigma "
        f"and Delta BIC (line minus parabola) is {delta_bic:.1f}. The criteria are a "
        f"negative period derivative, at least {settings['detection_sigma']:g} sigma, "
        f"and Delta BIC of at least {settings['delta_bic_threshold']:g}."
    )
