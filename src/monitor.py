"""Find SPOC light curve sectors that have not been processed yet."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from astroquery.mast import Observations

MAST_API_URL = "https://mast.stsci.edu/api/v0/invoke"
LIGHT_CURVE_SUFFIX = "_lc.fits"


def query_observations(tic_id: int) -> Iterable[Any]:
    """Query MAST for the SPOC time series of a target.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.

    Returns
    -------
    iterable
        Rows with ``sequence_number``, ``t_exptime`` (seconds) and ``dataURL``.
    """
    return Observations.query_criteria(
        target_name=str(tic_id),
        obs_collection="TESS",
        provenance_name="SPOC",
        dataproduct_type="timeseries",
    )


def light_curve_sectors(rows: Iterable[Any], exptime_seconds: float) -> list[int]:
    """Extract the sectors that have a light curve at the chosen cadence.

    Data validation products and the 20 s light curves are ignored.

    Parameters
    ----------
    rows : iterable
        Output of `query_observations`.
    exptime_seconds : float
        Exposure time in seconds.

    Returns
    -------
    list of int
        Sorted sectors.
    """
    return sorted(
        {
            int(row["sequence_number"])
            for row in rows
            if str(row["dataURL"]).endswith(LIGHT_CURVE_SUFFIX)
            and float(row["t_exptime"]) == exptime_seconds
        }
    )


def find_new_sectors(available: list[int], manifest: dict[str, Any]) -> list[int]:
    """Compare the available sectors with the processed ones.

    Parameters
    ----------
    available : list of int
        Sectors found at MAST.
    manifest : dict
        Content of ``data/manifest.json``.

    Returns
    -------
    list of int
        Sorted sectors that are not in the manifest.
    """
    processed = {entry["sector"] for entry in manifest["sectors"]}
    return sorted(set(available) - processed)
