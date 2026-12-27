"""Process new sectors and report what changed: ``python -m src.update``."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.access_log import append_access
from src.config import ROOT, load_analysis, load_json, load_target, save_json
from src.ephemeris import ephemeris_changed, query_current_ephemeris, update_target
from src.monitor import (
    MAST_API_URL,
    find_new_sectors,
    light_curve_sectors,
    query_observations,
)
from src.pipeline import load_results, measure_sectors, write_results
from src.references import render_references, set_access_date

logger = logging.getLogger(__name__)

ACCESSED_REFERENCES = {"nea-ps", "mast-tess"}


def merge_measurements(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Add newly measured sectors to the stored measurements.

    Parameters
    ----------
    old, new : dict
        Measurements in the format of `src.pipeline.measure_sectors`.

    Returns
    -------
    dict
        Combined measurements. The stored transit shape is kept.
    """
    merged = {
        name: pd.concat([old[name], new[name]], ignore_index=True)
        for name in ("times", "windows", "inventory")
    }
    files = sorted(old["files"] + new["files"], key=lambda entry: entry["sector"])
    return {**merged, "shape": old["shape"], "files": files}


def build_diff_report(
    day: date,
    new_sectors: list[int],
    before: dict[str, Any],
    after: dict[str, Any],
    ephemeris_note: str,
    unconverged: int,
) -> str:
    """Write the Markdown comparison between two runs.

    Parameters
    ----------
    day : datetime.date
        Date of the update.
    new_sectors : list of int
        Sectors added by this run.
    before, after : dict
        Outputs of `src.oc.analyse_oc` for the previous and the new run.
    ephemeris_note : str
        Sentence about the reference ephemeris.
    unconverged : int
        Number of transits in the table whose chains did not converge.

    Returns
    -------
    str
        Report text.
    """
    rows = [("Transits", f"{before['n_transits']}", f"{after['n_transits']}")]
    for label, block, name, error, form in (
        ("Mean period (d)", "linear_ephemeris", "period_days", "period_error_days", 9),
        (
            "dP/dt (ms/yr)",
            "quadratic_ephemeris",
            "dp_dt_ms_per_year",
            "dp_dt_error",
            1,
        ),
    ):
        cells = [
            f"{run[block][name]:.{form}f} ± {run[block][error]:.{form}f}"
            for run in (before, after)
        ]
        rows.append((label, *cells))
    for label, name in (
        ("Decay significance (sigma)", "decay_significance_sigma"),
        ("Delta BIC (line minus parabola)", "delta_bic_linear_minus_quadratic"),
        ("Median O−C (min)", "median_oc_minutes"),
    ):
        rows.append((label, f"{before[name]:.2f}", f"{after[name]:.2f}"))
    body = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    sectors = ", ".join(map(str, new_sectors)) or "none"
    return (
        f"# Update {day.isoformat()}\n\n"
        f"- New sectors: {sectors}\n"
        f"- {ephemeris_note}\n"
        f"- Transits with unconverged chains: {unconverged}. If this is not zero, "
        "run `python -m src.run_all` with the production profile before merging.\n\n"
        f"| Quantity | Previous | New |\n|---|---|---|\n{body}\n\n"
        f"{after['conclusion']}\n"
    )


def log_accesses(
    root: Path, day: date, current: dict[str, Any], tic_id: int, available: list[int]
) -> None:
    """Record the archive and MAST queries of this run.

    Parameters
    ----------
    root : Path
        Repository root.
    day : datetime.date
        Access date.
    current : dict
        Output of `src.ephemeris.query_current_ephemeris`.
    tic_id : int
        TESS Input Catalog identifier.
    available : list of int
        Sectors found at MAST.
    """
    log = root / "references" / "access_log.csv"
    excerpt = (
        f"Period {current['period']} d; T0 {current['t0']} BJD_TDB; "
        f"reference {current['reference']}; row update {current['row_update']}"
    )
    append_access(log, current["url"], day.isoformat(), excerpt, "verified")
    append_access(
        log,
        MAST_API_URL,
        day.isoformat(),
        f"SPOC light curve sectors for TIC {tic_id}: {available}",
        "verified",
    )


def refresh_reference_dates(root: Path, day: date) -> None:
    """Update the access dates of the archives and render the list again.

    Parameters
    ----------
    root : Path
        Repository root.
    day : datetime.date
        Access date.
    """
    path = root / "references" / "references.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    save_json(path, set_access_date(entries, ACCESSED_REFERENCES, day))
    render_references(root)


def run_update(root: Path, day: date, workers: int) -> Path | None:
    """Check both archives and process anything new.

    Parameters
    ----------
    root : Path
        Repository root.
    day : datetime.date
        Date of the update.
    workers : int
        Number of processes for the transit fits.

    Returns
    -------
    Path or None
        Report file, or None when nothing changed.
    """
    target = load_target(root)
    analysis = load_analysis(root)
    tic_id = target["parameters"]["tic_id"]["value"]
    current = query_current_ephemeris(target["planet"])
    available = light_curve_sectors(
        query_observations(tic_id), analysis["download"]["exptime_seconds"]
    )
    log_accesses(root, day, current, tic_id, available)
    refresh_reference_dates(root, day)
    new = find_new_sectors(available, load_json(root / "data" / "manifest.json"))
    changed = ephemeris_changed(target, current)
    if not new and not changed:
        logger.info("Nothing new: sectors %s, ephemeris unchanged", available)
        return None
    before = load_json(root / "results" / "oc_fit.json")
    measured = load_results(root)
    if changed:
        save_json(
            root / "config" / "target.json",
            update_target(target, current, day.isoformat()),
        )
    if new:
        logger.info("New sectors: %s", new)
        fresh = measure_sectors(new, root, workers, reuse_shape=True)
        measured = merge_measurements(measured, fresh)
    after = write_results(measured, root)
    note = f"Reference ephemeris: {current['reference']}, " + (
        "changed since the previous run. O−C values use the new ephemeris."
        if changed
        else "unchanged."
    )
    unconverged = int((~measured["times"]["converged"].astype(bool)).sum())
    report = root / "results" / f"diff_{day.isoformat()}.md"
    report.write_text(
        build_diff_report(day, new, before, after, note, unconverged),
        encoding="utf-8",
    )
    return report


def main() -> None:
    """Run the update for today's date (UTC)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    report = run_update(ROOT, datetime.now(UTC).date(), os.cpu_count() or 1)
    logger.info("Report: %s", report)


if __name__ == "__main__":
    main()
