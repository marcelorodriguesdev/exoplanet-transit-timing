"""Clean, normalise and detrend a TESS light curve."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import lightkurve as lk
import numpy as np
import pandas as pd
from astropy.io import fits

logger = logging.getLogger(__name__)


def load_light_curve(path: Path, flux_column: str) -> lk.LightCurve:
    """Read every cadence of a SPOC file, without quality filtering.

    Parameters
    ----------
    path : Path
        SPOC light curve file.
    flux_column : str
        Flux column to use, for example ``pdcsap_flux``.

    Returns
    -------
    lightkurve.LightCurve
        Light curve with time in BTJD (days, TDB).
    """
    return lk.read(path, flux_column=flux_column, quality_bitmask="none")


def bjd_reference(path: Path) -> float:
    """Read the offset between the file time and BJD_TDB.

    Parameters
    ----------
    path : Path
        SPOC light curve file.

    Returns
    -------
    float
        Offset in days.

    Raises
    ------
    ValueError
        If the file time system is not barycentric TDB.
    """
    header = fits.getheader(path, 1)
    if header["TIMESYS"] != "TDB" or header["TIMEREF"] != "SOLARSYSTEM":
        raise ValueError(f"{Path(path).name}: time is not barycentric TDB")
    return float(header["BJDREFI"]) + float(header["BJDREFF"])


def select_good_cadences(light_curve: lk.LightCurve) -> lk.LightCurve:
    """Remove NaNs, keep only quality == 0 and normalise by the median.

    Parameters
    ----------
    light_curve : lightkurve.LightCurve
        Light curve with a ``quality`` column.

    Returns
    -------
    lightkurve.LightCurve
        Normalised light curve (dimensionless flux, median 1).

    Raises
    ------
    ValueError
        If no cadence survives.
    """
    quality = np.asarray(light_curve["quality"])
    cleaned = light_curve[quality == 0].remove_nans("flux").remove_nans("flux_err")
    if len(cleaned) == 0:
        raise ValueError("No cadence left after the quality and NaN filters")
    logger.info("Kept %d of %d cadences", len(cleaned), len(light_curve))
    return cleaned.normalize()


def mask_transits(
    light_curve: lk.LightCurve,
    period: float,
    t0: float,
    duration: float,
    duration_factor: float,
) -> np.ndarray:
    """Flag the cadences that fall inside a predicted transit.

    Parameters
    ----------
    light_curve : lightkurve.LightCurve
        Light curve to flag.
    period : float
        Orbital period in days.
    t0 : float
        Reference transit time in days, on the time scale of the light curve.
    duration : float
        Total transit duration in days.
    duration_factor : float
        Factor applied to the duration to protect ingress and egress.

    Returns
    -------
    numpy.ndarray
        Boolean array, True in transit.
    """
    mask = light_curve.create_transit_mask(
        period=period, transit_time=t0, duration=duration * duration_factor
    )
    return np.asarray(mask, dtype=bool)


def detrend(
    light_curve: lk.LightCurve, transit_mask: np.ndarray, settings: dict[str, Any]
) -> lk.LightCurve:
    """Flatten a light curve while protecting the masked transits.

    Parameters
    ----------
    light_curve : lightkurve.LightCurve
        Normalised light curve.
    transit_mask : numpy.ndarray
        True for cadences that must not influence the trend.
    settings : dict
        The ``cleaning`` block of the analysis configuration.

    Returns
    -------
    lightkurve.LightCurve
        Flattened light curve.
    """
    cadence = float(np.nanmedian(np.diff(light_curve.time.value)))
    window = int(round(settings["flatten_window_days"] / cadence))
    window += 1 - window % 2
    return light_curve.flatten(
        window_length=window,
        polyorder=settings["flatten_polyorder"],
        break_tolerance=settings["flatten_break_tolerance_cadences"],
        mask=transit_mask,
    )


def clean_sector(
    path: Path, ephemeris: dict[str, float], analysis: dict[str, Any]
) -> pd.DataFrame:
    """Run the full cleaning sequence for one sector.

    Parameters
    ----------
    path : Path
        SPOC light curve file.
    ephemeris : dict
        ``period`` and ``duration`` in days and ``t0`` in BJD_TDB.
    analysis : dict
        Analysis configuration.

    Returns
    -------
    pandas.DataFrame
        Columns ``time`` (BJD_TDB, days), ``flux``, ``flux_err``
        (dimensionless) and ``sector``.
    """
    offset = bjd_reference(path)
    raw = load_light_curve(path, analysis["download"]["flux_column"])
    normalised = select_good_cadences(raw)
    mask = mask_transits(
        normalised,
        ephemeris["period"],
        ephemeris["t0"] - offset,
        ephemeris["duration"],
        analysis["cleaning"]["mask_duration_factor"],
    )
    flat = detrend(normalised, mask, analysis["cleaning"])
    frame = pd.DataFrame(
        {
            "time": np.asarray(flat.time.value, dtype=float) + offset,
            "flux": np.asarray(flat.flux.value, dtype=float),
            "flux_err": np.asarray(flat.flux_err.value, dtype=float),
        }
    )
    frame["sector"] = int(raw.meta["SECTOR"])
    return frame.dropna().reset_index(drop=True)
