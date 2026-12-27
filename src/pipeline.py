"""Assemble the pipeline steps and write the outputs."""

from __future__ import annotations

import logging
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from src.cleaning import clean_sector
from src.config import load_analysis, load_json, load_target, save_json, target_values
from src.download import describe_file, download_sectors
from src.figures import save_oc_png
from src.fitting import (
    MINUTES_PER_DAY,
    SECONDS_PER_DAY,
    bin_light_curve,
    cut_window,
    fit_all_transits,
    fit_transit_shape,
    predict_transits,
    window_problem,
)
from src.oc import add_oc_columns, analyse_oc

logger = logging.getLogger(__name__)

PACKAGES = (
    "lightkurve",
    "astropy",
    "astroquery",
    "numpy",
    "pandas",
    "matplotlib",
    "scipy",
    "batman-package",
    "emcee",
    "plotly",
)


def collect_windows(
    sector_data: pd.DataFrame, values: dict[str, Any], analysis: dict[str, Any]
) -> tuple[list[tuple[pd.DataFrame, int, float]], list[dict[str, Any]]]:
    """Cut a window for each predicted transit and record its status.

    Parameters
    ----------
    sector_data : pandas.DataFrame
        Clean data of one sector, with time in BJD_TDB.
    values : dict
        Target values: ``period`` and ``duration`` in days, ``t0`` in BJD_TDB.
    analysis : dict
        Analysis configuration.

    Returns
    -------
    tuple
        Usable windows with epoch and predicted time, and one inventory row per
        predicted transit.
    """
    settings = analysis["window"]
    half_width = settings["half_width_durations"] * values["duration"]
    cadence = analysis["download"]["exptime_seconds"] / SECONDS_PER_DAY
    times = sector_data["time"].to_numpy()
    jobs, inventory = [], []
    for epoch, predicted in predict_transits(times, values["period"], values["t0"]):
        window = cut_window(sector_data, predicted, half_width)
        problem = window_problem(
            window, values["duration"], half_width, cadence, settings
        )
        if problem is None:
            jobs.append((window, epoch, predicted))
        inventory.append(
            {
                "sector": int(sector_data["sector"].iloc[0]),
                "epoch": epoch,
                "predicted_bjd_tdb": predicted,
                "n_points": len(window),
                "status": "fitted" if problem is None else "skipped",
                "reason": problem or "",
            }
        )
    return jobs, inventory


def measure_sectors(
    sectors: list[int], root: Path, workers: int, reuse_shape: bool
) -> dict[str, Any]:
    """Download, clean and fit a list of sectors.

    Parameters
    ----------
    sectors : list of int
        Sectors to process.
    root : Path
        Repository root.
    workers : int
        Number of processes for the transit fits.
    reuse_shape : bool
        Use the stored transit shape instead of fitting it again.

    Returns
    -------
    dict
        ``times``, ``windows``, ``inventory`` (tables), ``shape`` and ``files``.
    """
    analysis = load_analysis(root)
    values = target_values(load_target(root))
    paths = download_sectors(
        values["tic_id"], sectors, analysis["download"], root / "data" / "raw"
    )
    jobs, inventory = [], []
    for path in paths:
        sector_jobs, rows = collect_windows(
            clean_sector(path, values, analysis), values, analysis
        )
        jobs += sector_jobs
        inventory += rows
    if not jobs:
        raise RuntimeError(f"No usable transit in sectors {sectors}")
    logger.info("Usable transits: %d of %d", len(jobs), len(inventory))
    if reuse_shape:
        shape = load_json(root / "results" / "transit_shape.json")
    else:
        shape = fit_transit_shape([job[0] for job in jobs], values, analysis)
    times, windows = fit_all_transits(
        jobs, shape["values"], values["period"], analysis, workers
    )
    return {
        "times": times,
        "windows": bin_windows(windows, analysis["site"]["gallery_bin_minutes"]),
        "inventory": pd.DataFrame(inventory),
        "shape": shape,
        "files": [
            describe_file(path, analysis["download"]["flux_column"]) for path in paths
        ],
    }


def bin_windows(windows: pd.DataFrame, bin_minutes: float) -> pd.DataFrame:
    """Bin the fitted windows to a small table for the transit gallery.

    Parameters
    ----------
    windows : pandas.DataFrame
        Windows with models from `src.fitting.fit_all_transits`.
    bin_minutes : float
        Bin width in minutes.

    Returns
    -------
    pandas.DataFrame
        Binned flux and model for each epoch. ``dt`` is in days.
    """
    parts = [
        bin_light_curve(part, bin_minutes / MINUTES_PER_DAY)
        for _, part in windows.groupby("epoch")
    ]
    columns = ["epoch", "sector", "dt", "flux", "flux_err", "model"]
    binned = pd.concat(parts, ignore_index=True)[columns]
    return binned.astype({"epoch": int, "sector": int}).round(7)


def write_results(measured: dict[str, Any], root: Path) -> dict[str, Any]:
    """Compute O-C and write every output file.

    Parameters
    ----------
    measured : dict
        Output of `measure_sectors`, possibly merged with earlier sectors.
    root : Path
        Repository root.

    Returns
    -------
    dict
        Output of `src.oc.analyse_oc`.
    """
    analysis = load_analysis(root)
    target = load_target(root)
    values = target_values(target)
    literature = load_json(root / "config" / "literature.json")["decay_rates"]
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    table = add_oc_columns(measured["times"], values["period"], values["t0"])
    fit = analyse_oc(table, values, analysis["oc"], literature, matching_decay(target))
    # BJD_TDB needs more digits than the other columns.
    precise = table.assign(time_bjd_tdb=table["time_bjd_tdb"].map("{:.7f}".format))
    precise.to_csv(results / "transit_times.csv", index=False, float_format="%.8g")
    measured["windows"].to_csv(results / "transit_windows.csv", index=False)
    measured["inventory"].to_csv(
        results / "transit_inventory.csv", index=False, float_format="%.7f"
    )
    save_json(results / "transit_shape.json", measured["shape"])
    save_json(results / "oc_fit.json", fit)
    save_oc_png(table, fit, target, results / "oc_diagram.png")
    save_json(
        results / "run_metadata.json",
        build_metadata(measured["files"], target, analysis),
    )
    save_json(
        root / "data" / "manifest.json",
        {"tic_id": values["tic_id"], "sectors": measured["files"]},
    )
    return fit


def matching_decay(target: dict[str, Any]) -> dict[str, Any] | None:
    """Return the published decay term if it belongs to the current ephemeris.

    Parameters
    ----------
    target : dict
        Content of ``config/target.json``.

    Returns
    -------
    dict or None
        Decay term in days per epoch, or None when the archive reference
        changed and the stored term no longer applies.
    """
    decay = target.get("published_decay")
    if decay and decay["applies_to"] == target["parameters"]["t0"]["reference"]:
        return decay
    logger.warning("No published decay term for the current reference ephemeris")
    return None


def load_results(root: Path) -> dict[str, Any]:
    """Read the stored measurements in the format of `measure_sectors`.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    dict
        ``times``, ``windows``, ``inventory``, ``shape`` and ``files``.
    """
    results = root / "results"
    inventory = pd.read_csv(results / "transit_inventory.csv", keep_default_na=False)
    return {
        "times": pd.read_csv(results / "transit_times.csv"),
        "windows": pd.read_csv(results / "transit_windows.csv"),
        "inventory": inventory,
        "shape": load_json(results / "transit_shape.json"),
        "files": load_json(root / "data" / "manifest.json")["sectors"],
    }


def build_metadata(
    files: list[dict[str, Any]], target: dict[str, Any], analysis: dict[str, Any]
) -> dict[str, Any]:
    """Describe the configuration, data and software of a run.

    Parameters
    ----------
    files : list of dict
        Output of `src.download.describe_file` for each file.
    target : dict
        Content of ``config/target.json``.
    analysis : dict
        Analysis configuration with the selected MCMC profile.

    Returns
    -------
    dict
        Provenance record, including the random seed.
    """
    return {
        "run_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "seed": analysis["seed"],
        "analysis": analysis,
        "target": target,
        "data": files,
    }
