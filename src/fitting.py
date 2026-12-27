"""Fit transit models and measure mid-transit times."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import batman
import emcee
import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

MINUTES_PER_DAY = 1440.0
SECONDS_PER_DAY = 86400.0
LN_2PI = float(np.log(2.0 * np.pi))
TRANSIT_PARAMETERS = (
    "time_offset",
    "radius_ratio",
    "baseline_flux",
    "baseline_slope",
    "ln_error_scale",
)
SHAPE_PARAMETERS = (
    "time_offset",
    "radius_ratio",
    "scaled_semi_major_axis",
    "impact_parameter",
    "q1",
    "q2",
    "baseline_flux",
    "ln_error_scale",
)


def make_model(
    time: np.ndarray,
    shape: dict[str, float],
    period: float,
    model_settings: dict[str, Any],
    exposure_days: float,
) -> tuple[batman.TransitParams, batman.TransitModel]:
    """Prepare a batman model for times measured from the predicted transit.

    Parameters
    ----------
    time : numpy.ndarray
        Time from the predicted mid-transit, in days.
    shape : dict
        ``radius_ratio``, ``scaled_semi_major_axis``, ``impact_parameter``,
        ``u1`` and ``u2`` (all dimensionless).
    period : float
        Orbital period in days.
    model_settings : dict
        The ``model`` block of the analysis configuration.
    exposure_days : float
        Exposure time in days, used for supersampling.

    Returns
    -------
    tuple
        The batman parameters and the initialised model.
    """
    params = batman.TransitParams()
    params.t0 = 0.0
    params.per = period
    params.rp = shape["radius_ratio"]
    params.a = shape["scaled_semi_major_axis"]
    params.inc = inclination_degrees(
        shape["impact_parameter"], shape["scaled_semi_major_axis"]
    )
    params.ecc = model_settings["eccentricity"]
    params.w = model_settings["omega_degrees"]
    params.limb_dark = model_settings["limb_darkening_law"]
    params.u = [shape["u1"], shape["u2"]]
    model = batman.TransitModel(
        params,
        np.ascontiguousarray(time, dtype=float),
        supersample_factor=model_settings["supersample_factor"],
        exp_time=exposure_days,
    )
    return params, model


def inclination_degrees(impact: float, scaled_axis: float) -> float:
    """Convert an impact parameter to an inclination for a circular orbit.

    Parameters
    ----------
    impact : float
        Impact parameter in stellar radii.
    scaled_axis : float
        Semi-major axis in stellar radii.

    Returns
    -------
    float
        Inclination in degrees.
    """
    return float(np.degrees(np.arccos(impact / scaled_axis)))


def limb_darkening_from_q(q1: float, q2: float) -> tuple[float, float]:
    """Convert the (q1, q2) sampling parameters to quadratic coefficients.

    Parameters
    ----------
    q1, q2 : float
        Sampling parameters in [0, 1]. Every pair gives a physical profile.

    Returns
    -------
    tuple of float
        Quadratic coefficients u1 and u2 (dimensionless).
    """
    root = np.sqrt(q1)
    return float(2.0 * root * q2), float(root * (1.0 - 2.0 * q2))


def gaussian_log_likelihood(
    residual: np.ndarray, error: np.ndarray, ln_scale: float
) -> float:
    """Evaluate a Gaussian log-likelihood with scaled errors.

    Parameters
    ----------
    residual : numpy.ndarray
        Data minus model (dimensionless flux).
    error : numpy.ndarray
        Reported flux uncertainty (dimensionless).
    ln_scale : float
        Natural logarithm of the factor that multiplies the uncertainties.

    Returns
    -------
    float
        Log-likelihood.
    """
    sigma = error * np.exp(ln_scale)
    return float(-0.5 * np.sum((residual / sigma) ** 2 + 2.0 * np.log(sigma) + LN_2PI))


def transit_flux(
    theta: np.ndarray,
    time: np.ndarray,
    params: batman.TransitParams,
    model: batman.TransitModel,
) -> np.ndarray:
    """Evaluate the transit model times a linear baseline.

    Parameters
    ----------
    theta : numpy.ndarray
        Values ordered as ``TRANSIT_PARAMETERS``. The time offset is in days
        and the slope is per day.
    time : numpy.ndarray
        Time from the predicted mid-transit, in days.
    params, model : batman objects
        Output of `make_model`.

    Returns
    -------
    numpy.ndarray
        Model flux (dimensionless).
    """
    params.t0, params.rp = float(theta[0]), float(theta[1])
    return model.light_curve(params) * (theta[2] + theta[3] * time)


def transit_bounds(priors: dict[str, list[float]]) -> np.ndarray:
    """Build the uniform prior limits of the single-transit fit.

    Parameters
    ----------
    priors : dict
        The ``priors`` block of the analysis configuration.

    Returns
    -------
    numpy.ndarray
        Lower and upper limits, one row per parameter. Times are in days.
    """
    return np.array(
        [
            np.array(priors["time_offset_minutes"]) / MINUTES_PER_DAY,
            priors["radius_ratio"],
            priors["baseline_flux"],
            priors["baseline_slope_per_day"],
            priors["ln_error_scale"],
        ],
        dtype=float,
    )


def run_sampler(
    log_probability: Callable[[np.ndarray], float],
    start: np.ndarray,
    bounds: np.ndarray,
    mcmc: dict[str, Any],
    convergence: dict[str, Any],
    seed: list[int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample a posterior with emcee and check convergence.

    Parameters
    ----------
    log_probability : callable
        Function of the parameter vector.
    start : numpy.ndarray
        Starting guess. It is refined by numerical optimisation.
    bounds : numpy.ndarray
        Lower and upper limits, one row per parameter.
    mcmc : dict
        ``walkers``, ``steps`` (total) and ``burn_in``.
    convergence : dict
        Convergence thresholds from the analysis configuration.
    seed : list of int
        Entropy for the random generators.

    Returns
    -------
    tuple
        Flattened posterior samples and a dictionary of diagnostics.

    Raises
    ------
    RuntimeError
        If the optimiser finds no point with finite probability.
    """

    def objective(theta: np.ndarray) -> float:
        value = log_probability(theta)
        return -value if np.isfinite(value) else 1e25

    width = bounds[:, 1] - bounds[:, 0]
    simplex = np.vstack([start, start + 0.03 * np.diag(width)])
    optimum = minimize(
        objective,
        start,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxiter": 6000, "maxfev": 6000},
    ).x
    if not np.isfinite(log_probability(optimum)):
        raise RuntimeError("The optimiser found no point with finite probability")
    rng = np.random.default_rng(seed)
    scatter = 1e-3 * width * rng.standard_normal((mcmc["walkers"], len(start)))
    margin = 1e-6 * width
    walkers = np.clip(optimum + scatter, bounds[:, 0] + margin, bounds[:, 1] - margin)
    state = emcee.State(
        walkers,
        random_state=np.random.RandomState(rng.integers(2**32)).get_state(),
    )
    sampler = emcee.EnsembleSampler(mcmc["walkers"], len(start), log_probability)
    sampler.run_mcmc(state, mcmc["steps"])
    samples = sampler.get_chain(discard=mcmc["burn_in"], flat=True)
    return samples, _diagnose(sampler, mcmc, convergence)


def _diagnose(
    sampler: emcee.EnsembleSampler, mcmc: dict[str, Any], limits: dict[str, Any]
) -> dict[str, Any]:
    """Compute the autocorrelation time and the acceptance fraction."""
    tau = sampler.get_autocorr_time(discard=mcmc["burn_in"], tol=0)
    kept = mcmc["steps"] - mcmc["burn_in"]
    acceptance = float(np.mean(sampler.acceptance_fraction))
    low, high = limits["acceptance_fraction"]
    ratio = float(kept / np.max(tau))
    long_enough = ratio >= limits["min_autocorrelation_times"]
    return {
        "max_autocorrelation_time": float(np.max(tau)),
        "chain_length_in_tau": ratio,
        "acceptance_fraction": acceptance,
        "converged": bool(long_enough and low <= acceptance <= high),
    }


def predict_transits(
    time: np.ndarray, period: float, t0: float
) -> list[tuple[int, float]]:
    """List the predicted transits between the first and last cadence.

    Parameters
    ----------
    time : numpy.ndarray
        Observation times in BJD_TDB (days).
    period : float
        Orbital period in days.
    t0 : float
        Reference transit time in BJD_TDB.

    Returns
    -------
    list of tuple
        Epoch and predicted mid-transit time in BJD_TDB.
    """
    first = int(np.ceil((np.min(time) - t0) / period))
    last = int(np.floor((np.max(time) - t0) / period))
    return [(epoch, t0 + epoch * period) for epoch in range(first, last + 1)]


def cut_window(
    sector_data: pd.DataFrame, predicted: float, half_width: float
) -> pd.DataFrame:
    """Select the cadences around a predicted transit.

    Parameters
    ----------
    sector_data : pandas.DataFrame
        Output of `src.cleaning.clean_sector`.
    predicted : float
        Predicted mid-transit time in BJD_TDB.
    half_width : float
        Half width of the window in days.

    Returns
    -------
    pandas.DataFrame
        Selected rows with an extra ``dt`` column, in days from ``predicted``.
    """
    offset = sector_data["time"].to_numpy() - predicted
    inside = np.abs(offset) <= half_width
    return sector_data.loc[inside].assign(dt=offset[inside]).reset_index(drop=True)


def window_problem(
    window: pd.DataFrame,
    duration: float,
    half_width: float,
    cadence_days: float,
    settings: dict[str, float],
) -> str | None:
    """Explain why a window cannot be fitted, if that is the case.

    Parameters
    ----------
    window : pandas.DataFrame
        Output of `cut_window`.
    duration, half_width, cadence_days : float
        Transit duration, window half width and cadence, in days.
    settings : dict
        The ``window`` block of the analysis configuration.

    Returns
    -------
    str or None
        Reason for rejection, or None when the window is usable.
    """
    coverage = len(window) * cadence_days / (2.0 * half_width)
    if coverage < settings["min_window_coverage"]:
        return f"window coverage {coverage:.2f}"
    contact_width = settings["contact_half_width_days"]
    for name, centre in (("ingress", -duration / 2), ("egress", duration / 2)):
        count = int(np.sum(np.abs(window["dt"] - centre) <= contact_width))
        coverage = count * cadence_days / (2.0 * contact_width)
        if coverage < settings["min_contact_coverage"]:
            return f"{name} coverage {coverage:.2f}"
    return None


def fit_transit_shape(
    windows: list[pd.DataFrame],
    values: dict[str, Any],
    analysis: dict[str, Any],
) -> dict[str, Any]:
    """Fit the average transit shape to the folded, binned windows.

    The scaled semi-major axis and the impact parameter have Gaussian priors
    from the published values. Limb darkening is fitted from the data.

    Parameters
    ----------
    windows : list of pandas.DataFrame
        Usable windows from `cut_window`.
    values : dict
        Target values. The period is in days.
    analysis : dict
        Analysis configuration.

    Returns
    -------
    dict
        Median shape parameters, their uncertainties and the diagnostics.
    """
    folded = bin_light_curve(
        pd.concat(windows), analysis["model"]["fold_bin_minutes"] / MINUTES_PER_DAY
    )
    time, flux = folded["dt"].to_numpy(), folded["flux"].to_numpy()
    error = folded["flux_err"].to_numpy()
    initial = {
        "radius_ratio": values["radius_ratio"],
        "scaled_semi_major_axis": values["scaled_semi_major_axis"],
        "impact_parameter": values["impact_parameter"],
        "u1": 0.0,
        "u2": 0.0,
    }
    bin_days = analysis["model"]["fold_bin_minutes"] / MINUTES_PER_DAY
    params, model = make_model(
        time, initial, values["period"], analysis["model"], bin_days
    )
    bounds = _shape_bounds(values, analysis["priors"])

    def log_probability(theta: np.ndarray) -> float:
        if np.any(theta <= bounds[:, 0]) or np.any(theta >= bounds[:, 1]):
            return -np.inf
        params.t0, params.rp, params.a = map(float, theta[:3])
        params.inc = inclination_degrees(theta[3], theta[2])
        params.u = list(limb_darkening_from_q(theta[4], theta[5]))
        residual = flux - theta[6] * model.light_curve(params)
        prior = sum(
            -0.5 * ((theta[i] - values[name]) / values[f"{name}_error"]) ** 2
            for i, name in ((2, "scaled_semi_major_axis"), (3, "impact_parameter"))
        )
        return gaussian_log_likelihood(residual, error, theta[7]) + prior

    start = np.array(
        [0.0, *list(initial.values())[:3], 0.3, 0.3, 1.0, 0.1], dtype=float
    )
    samples, diagnostics = run_sampler(
        log_probability,
        start,
        bounds,
        {**analysis["mcmc"], "steps": analysis["mcmc"]["shape_steps"]},
        analysis["convergence"],
        [analysis["seed"], 0],
    )
    return _summarise_shape(samples, diagnostics, analysis["seed"])


def _shape_bounds(values: dict[str, Any], priors: dict[str, list[float]]) -> np.ndarray:
    """Build the parameter limits of the folded fit."""
    axis = values["scaled_semi_major_axis"]
    return np.array(
        [
            np.array(priors["time_offset_minutes"]) / MINUTES_PER_DAY,
            priors["radius_ratio"],
            [0.5 * axis, 1.5 * axis],
            [0.0, 1.0],
            priors["limb_darkening_q"],
            priors["limb_darkening_q"],
            priors["baseline_flux"],
            priors["ln_error_scale"],
        ],
        dtype=float,
    )


def _summarise_shape(
    samples: np.ndarray, diagnostics: dict[str, Any], seed: int
) -> dict[str, Any]:
    """Convert folded-fit samples to medians and standard deviations."""
    root = np.sqrt(samples[:, 4])
    u1 = 2.0 * root * samples[:, 5]
    u2 = root * (1.0 - 2.0 * samples[:, 5])
    columns = {
        "radius_ratio": samples[:, 1],
        "scaled_semi_major_axis": samples[:, 2],
        "impact_parameter": samples[:, 3],
        "u1": u1,
        "u2": u2,
    }
    return {
        "values": {name: float(np.median(col)) for name, col in columns.items()},
        "uncertainties": {name: float(np.std(col)) for name, col in columns.items()},
        "diagnostics": diagnostics,
        "seed": [seed, 0],
    }


def bin_light_curve(window: pd.DataFrame, bin_days: float) -> pd.DataFrame:
    """Bin a window by time from the predicted transit.

    Parameters
    ----------
    window : pandas.DataFrame
        Data with ``dt`` in days, ``flux`` and ``flux_err``. Any other numeric
        column is averaged.
    bin_days : float
        Bin width in days.

    Returns
    -------
    pandas.DataFrame
        Mean values per bin. The uncertainty is the error on the mean.
    """
    index = np.floor(window["dt"].to_numpy() / bin_days).astype(int)
    grouped = window.groupby(index)
    binned = grouped.mean()
    variance = (window["flux_err"] ** 2).groupby(index).sum()
    binned["flux_err"] = np.sqrt(variance) / grouped.size()
    return binned.reset_index(drop=True)


def fit_mid_transit_time(
    window: pd.DataFrame,
    epoch: int,
    predicted: float,
    shape: dict[str, float],
    period: float,
    analysis: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Measure one mid-transit time.

    Parameters
    ----------
    window : pandas.DataFrame
        Output of `cut_window`.
    epoch : int
        Transit number counted from the reference epoch.
    predicted : float
        Predicted mid-transit time in BJD_TDB.
    shape : dict
        Fixed transit shape. The radius ratio is only a starting value.
    period : float
        Orbital period in days.
    analysis : dict
        Analysis configuration.

    Returns
    -------
    tuple
        Measurement (time in BJD_TDB, uncertainty in days, diagnostics) and
        the window with the best model in a ``model`` column.
    """
    time = window["dt"].to_numpy()
    flux, error = window["flux"].to_numpy(), window["flux_err"].to_numpy()
    exposure = analysis["download"]["exptime_seconds"] / SECONDS_PER_DAY
    params, model = make_model(time, shape, period, analysis["model"], exposure)
    bounds = transit_bounds(analysis["priors"])

    def log_probability(theta: np.ndarray) -> float:
        if np.any(theta <= bounds[:, 0]) or np.any(theta >= bounds[:, 1]):
            return -np.inf
        residual = flux - transit_flux(theta, time, params, model)
        return gaussian_log_likelihood(residual, error, theta[4])

    seed = [analysis["seed"], abs(epoch), int(epoch < 0)]
    start = np.array([0.0, shape["radius_ratio"], 1.0, 0.0, 0.0])
    samples, diagnostics = run_sampler(
        log_probability, start, bounds, analysis["mcmc"], analysis["convergence"], seed
    )
    low, median, high = np.percentile(samples, [15.865, 50.0, 84.135], axis=0)
    result = {
        "epoch": epoch,
        "time_bjd_tdb": predicted + median[0],
        "uncertainty_days": 0.5 * (high[0] - low[0]),
        "sector": int(window["sector"].iloc[0]),
        "radius_ratio": median[1],
        "radius_ratio_error": 0.5 * (high[1] - low[1]),
        "error_scale": float(np.exp(median[4])),
        "n_points": len(window),
        "seed": "-".join(map(str, seed)),
        "mcmc_profile": analysis["mcmc"]["profile"],
        **diagnostics,
    }
    fitted = window.assign(epoch=epoch, model=transit_flux(median, time, params, model))
    return result, fitted


def expected_timing_error(
    shape: dict[str, float],
    period: float,
    duration: float,
    flux_error: float,
    analysis: dict[str, Any],
) -> float:
    """Predict the timing error of one complete transit from the flux noise.

    This is the Fisher-matrix estimate for white noise, with the mid-transit
    time, the radius ratio and the linear baseline free. It does not use MCMC.

    Parameters
    ----------
    shape : dict
        Transit shape.
    period, duration : float
        Orbital period and transit duration in days.
    flux_error : float
        Uncertainty of one cadence (dimensionless flux).
    analysis : dict
        Analysis configuration.

    Returns
    -------
    float
        Standard deviation of the mid-transit time in days.
    """
    cadence = analysis["download"]["exptime_seconds"] / SECONDS_PER_DAY
    half_width = analysis["window"]["half_width_durations"] * duration
    time = np.arange(-half_width, half_width, cadence)
    params, model = make_model(time, shape, period, analysis["model"], cadence)
    centre = np.array([0.0, shape["radius_ratio"], 1.0, 0.0])
    steps = analysis["model"]["derivative_steps"]
    columns = []
    for index, step in enumerate(steps):
        shift = np.zeros(len(centre))
        shift[index] = step
        upper = transit_flux(centre + shift, time, params, model)
        lower = transit_flux(centre - shift, time, params, model)
        columns.append((upper - lower) / (2.0 * step))
    design = np.column_stack(columns) / flux_error
    return float(np.sqrt(np.linalg.inv(design.T @ design)[0, 0]))


def fit_all_transits(
    jobs: list[tuple[pd.DataFrame, int, float]],
    shape: dict[str, float],
    period: float,
    analysis: dict[str, Any],
    workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit many transits in parallel.

    Parameters
    ----------
    jobs : list of tuple
        Window, epoch and predicted time (BJD_TDB) of each transit.
    shape : dict
        Fixed transit shape.
    period : float
        Orbital period in days.
    analysis : dict
        Analysis configuration.
    workers : int
        Number of processes. The result does not depend on it.

    Returns
    -------
    tuple of pandas.DataFrame
        Measurements ordered by epoch, and the windows with their models.
    """
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(fit_mid_transit_time, *job, shape, period, analysis)
            for job in jobs
        ]
        output = []
        for number, future in enumerate(futures, start=1):
            output.append(future.result())
            logger.info("Fitted transit %d of %d", number, len(futures))
    table = pd.DataFrame([row for row, _ in output]).sort_values("epoch")
    return table.reset_index(drop=True), pd.concat([fit for _, fit in output])
