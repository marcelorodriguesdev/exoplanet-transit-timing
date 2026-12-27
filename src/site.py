"""Format stored results for the Quarto pages and the notebook."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ROOT, load_analysis, load_json, load_target, target_values
from src.fitting import MINUTES_PER_DAY, SECONDS_PER_DAY, expected_timing_error
from src.oc import residual_scatter_minutes
from src.references import access_dates

SORT_SCRIPT = """
<script>
document.querySelectorAll("table.sortable").forEach(function (table) {
  table.querySelectorAll("th button").forEach(function (button, column) {
    button.addEventListener("click", function () {
      const header = button.parentElement;
      const up = header.getAttribute("aria-sort") !== "ascending";
      table.querySelectorAll("th").forEach(h => h.removeAttribute("aria-sort"));
      header.setAttribute("aria-sort", up ? "ascending" : "descending");
      const value = row => Number(row.cells[column].textContent);
      const rows = Array.from(table.tBodies[0].rows);
      rows.sort((a, b) => (up ? 1 : -1) * (value(a) - value(b)));
      rows.forEach(row => table.tBodies[0].appendChild(row));
    });
  });
});
</script>
"""
TIME_COLUMNS = {
    "epoch": ("Epoch", "{:d}"),
    "time_bjd_tdb": ("Mid-transit (BJD_TDB)", "{:.5f}"),
    "uncertainty_days": ("Uncertainty (d)", "{:.5f}"),
    "oc_minutes": ("O−C (min)", "{:.2f}"),
    "oc_error_minutes": ("O−C error (min)", "{:.2f}"),
    "sector": ("Sector", "{:d}"),
}


def load_site_data(root: Path = ROOT) -> dict[str, Any]:
    """Read every stored result needed by the pages.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    dict
        Tables ``times``, ``windows``, ``inventory`` and ``access_log``, and the
        dictionaries ``fit``, ``shape`` and ``metadata``.
    """
    results = root / "results"
    return {
        "times": pd.read_csv(results / "transit_times.csv"),
        "windows": pd.read_csv(results / "transit_windows.csv"),
        "inventory": pd.read_csv(
            results / "transit_inventory.csv", keep_default_na=False
        ),
        "access_log": pd.read_csv(root / "references" / "access_log.csv"),
        "fit": load_json(results / "oc_fit.json"),
        "shape": load_json(results / "transit_shape.json"),
        "metadata": load_json(results / "run_metadata.json"),
    }


def result_markdown(fit: dict[str, Any]) -> str:
    """Describe the main result in Markdown.

    Parameters
    ----------
    fit : dict
        Output of `src.oc.analyse_oc`.

    Returns
    -------
    str
        One or two paragraphs.
    """
    text = [fit["conclusion"]]
    published = fit["published_ephemeris"]
    if published:
        verdict = "agree" if published["consistent_with_decay"] else "do not agree"
        text.append(
            f"The same times {verdict} with the decaying ephemeris published by "
            f"{published['reference']}, with no parameter fitted here: the mean "
            f"residual is {published['mean_residual_minutes']:.2f} ± "
            f"{published['measurement_error_minutes']:.2f} (measurement) ± "
            f"{published['ephemeris_error_minutes']:.2f} (ephemeris) min, and "
            f"chi-square is {published['chi2_with_decay']:.0f} for "
            f"{published['n_transits']} transits. Without the published decay term, "
            f"chi-square is {published['chi2_constant_period']:.0f}."
        )
    return "\n\n".join(text)


def metric_cards(fit: dict[str, Any], target: dict[str, Any]) -> str:
    """Build the HTML cards with the key numbers.

    Parameters
    ----------
    fit : dict
        Output of `src.oc.analyse_oc`.
    target : dict
        Content of ``config/target.json``.

    Returns
    -------
    str
        HTML fragment.
    """
    values = target_values(target)
    line, decay = fit["linear_ephemeris"], fit["quadratic_ephemeris"]
    cards = [
        ("Published T0", f"{values['t0']:.6f}", "BJD_TDB"),
        ("Published P", f"{values['period']:.9f}", "days, at T0"),
        (
            "Mean P in TESS data",
            f"{line['period_days']:.8f}",
            f"± {line['period_error_days']:.8f} days",
        ),
        (
            "dP/dt, TESS only",
            f"{decay['dp_dt_ms_per_year']:.1f}",
            f"± {decay['dp_dt_error']:.1f} ms per year",
        ),
        ("Transits fitted", f"{fit['n_transits']}", "SPOC 120 s data"),
        (
            "Typical timing error",
            f"{fit['median_uncertainty_minutes'] * 60:.0f} s",
            "median per transit",
        ),
    ]
    body = "".join(
        f'<div class="metric"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(value)}</div>'
        f'<div class="metric-note">{escape(note)}</div></div>'
        for label, value, note in cards
    )
    return f'<div class="metrics">{body}</div>'


def sortable_times_table(times: pd.DataFrame) -> str:
    """Build a sortable HTML table of transit times.

    Parameters
    ----------
    times : pandas.DataFrame
        Transit times in BJD_TDB, with O-C in minutes.

    Returns
    -------
    str
        HTML table and the script that sorts it.
    """
    head = "".join(
        f'<th scope="col"><button type="button">{escape(label)}</button></th>'
        for label, _ in TIME_COLUMNS.values()
    )
    body = "".join(
        "<tr>"
        + "".join(
            f"<td>{form.format(row[name])}</td>"
            for name, (_, form) in TIME_COLUMNS.items()
        )
        + "</tr>"
        for row in times.to_dict("records")
    )
    return (
        '<div class="table-scroll"><table class="sortable">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        f"{SORT_SCRIPT}"
    )


def literature_table(fit: dict[str, Any]) -> pd.DataFrame:
    """List the published decay rates next to this measurement.

    Parameters
    ----------
    fit : dict
        Output of `src.oc.analyse_oc`.

    Returns
    -------
    pandas.DataFrame
        Rates in ms per year and differences in sigma.
    """
    decay = fit["quadratic_ephemeris"]
    rows = [
        {
            "Source": "This work, TESS only",
            "dP/dt (ms/yr)": f"{decay['dp_dt_ms_per_year']:.1f} ± "
            f"{decay['dp_dt_error']:.1f}",
            "Difference (sigma)": "",
            "Status": "",
        }
    ]
    for entry in fit["literature"]:
        rows.append(
            {
                "Source": entry["label"],
                "dP/dt (ms/yr)": f"{entry['decay_rate_ms_per_year']:.2f} ± "
                f"{entry['error_ms_per_year']:.2f}",
                "Difference (sigma)": f"{abs(entry['difference_sigma']):.1f}",
                "Status": f"{entry['status']} ({entry['where']}, "
                f"{entry['access_date']})",
            }
        )
    return pd.DataFrame(rows)


def timing_error_table(data: dict[str, Any], root: Path = ROOT) -> pd.DataFrame:
    """Compare the reported timing error with two independent estimates.

    Parameters
    ----------
    data : dict
        Output of `load_site_data`.
    root : Path
        Repository root.

    Returns
    -------
    pandas.DataFrame
        Timing errors in seconds.
    """
    analysis = load_analysis(root)
    values = target_values(load_target(root))
    seconds = data["times"]["oc_error_minutes"] * 60.0
    scatter = residual_scatter_minutes(data["times"], data["fit"]["quadratic"])
    bin_days = analysis["site"]["gallery_bin_minutes"] / MINUTES_PER_DAY
    cadence_days = analysis["download"]["exptime_seconds"] / SECONDS_PER_DAY
    # The stored windows are binned, so undo the averaging of the flux error.
    flux_error = data["windows"]["flux_err"].median() * (bin_days / cadence_days) ** 0.5
    predicted = expected_timing_error(
        data["shape"]["values"],
        values["period"],
        values["duration"],
        flux_error,
        analysis,
    )
    return pd.DataFrame(
        [
            {
                "Estimate": "MCMC posterior, median of all transits",
                "Timing error (s)": f"{seconds.median():.0f}",
            },
            {
                "Estimate": "MCMC posterior, smallest to largest",
                "Timing error (s)": f"{seconds.min():.0f} to {seconds.max():.0f}",
            },
            {
                "Estimate": "Scatter of the times around the parabola",
                "Timing error (s)": f"{scatter * 60.0:.0f}",
            },
            {
                "Estimate": "Prediction from the flux noise, without MCMC",
                "Timing error (s)": f"{predicted * SECONDS_PER_DAY:.0f}",
            },
        ]
    )


def reference_dates_table(root: Path = ROOT) -> pd.DataFrame:
    """List each reference with its last access date.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    pandas.DataFrame
        Title and date in YYYY-MM-DD format.
    """
    dates = access_dates(load_json(root / "references" / "references.json"))
    return pd.DataFrame(sorted(dates.items()), columns=["Source", "Last access"])


def sector_residual_table(fit: dict[str, Any]) -> pd.DataFrame:
    """List the mean residual of each sector from the published decay.

    Parameters
    ----------
    fit : dict
        Output of `src.oc.analyse_oc`.

    Returns
    -------
    pandas.DataFrame
        Residuals in minutes. Empty when no published decay term applies.
    """
    published = fit["published_ephemeris"]
    return pd.DataFrame(
        [
            {
                "Sector": row["sector"],
                "Transits": row["n_transits"],
                "Mean residual (min)": f"{row['mean_minutes']:+.2f} ± "
                f"{row['error_minutes']:.2f}",
            }
            for row in (published["sector_residuals"] if published else [])
        ]
    )


def data_table(files: list[dict[str, Any]], inventory: pd.DataFrame) -> pd.DataFrame:
    """Summarise the light curves by sector.

    Parameters
    ----------
    files : list of dict
        Output of `src.download.describe_file` for each sector.
    inventory : pandas.DataFrame
        One row per predicted transit, with its status.

    Returns
    -------
    pandas.DataFrame
        Cadence in seconds, points, versions and transit counts per sector.
    """
    expected = inventory.groupby("sector").size()
    fitted = inventory[inventory["status"] == "fitted"].groupby("sector").size()
    return pd.DataFrame(
        [
            {
                "Sector": entry["sector"],
                "Cadence (s)": entry["cadence_seconds"],
                "Points": entry["n_points"],
                "Flux column": entry["flux_column"].upper(),
                "Data release": entry["data_release"],
                "SPOC version": entry["pipeline_version"],
                "Transits expected": int(expected[entry["sector"]]),
                "Transits fitted": int(fitted.get(entry["sector"], 0)),
            }
            for entry in files
        ]
    )


def skipped_table(inventory: pd.DataFrame) -> pd.DataFrame:
    """List the predicted transits that were not fitted.

    Parameters
    ----------
    inventory : pandas.DataFrame
        One row per predicted transit, with its status.

    Returns
    -------
    pandas.DataFrame
        Sector, epoch and reason.
    """
    skipped = inventory[inventory["status"] == "skipped"]
    table = skipped[["sector", "epoch", "reason"]]
    return table.set_axis(["Sector", "Epoch", "Reason"], axis=1)


def convergence_table(times: pd.DataFrame, shape: dict[str, Any]) -> pd.DataFrame:
    """Summarise the convergence diagnostics.

    Parameters
    ----------
    times : pandas.DataFrame
        Transit times with diagnostics.
    shape : dict
        Folded transit shape with diagnostics.

    Returns
    -------
    pandas.DataFrame
        Worst values over the transits, and the values of the shape fit.
    """
    folded = shape["diagnostics"]
    converged = int(times["converged"].sum())
    return pd.DataFrame(
        [
            {
                "Fit": "Individual transits",
                "Converged": f"{converged} of {len(times)}",
                "Shortest chain (autocorrelation times)": (
                    f"{times['chain_length_in_tau'].min():.1f}"
                ),
                "Acceptance fraction": f"{times['acceptance_fraction'].min():.2f} to "
                f"{times['acceptance_fraction'].max():.2f}",
            },
            {
                "Fit": "Folded transit shape",
                "Converged": "1 of 1" if folded["converged"] else "0 of 1",
                "Shortest chain (autocorrelation times)": (
                    f"{folded['chain_length_in_tau']:.1f}"
                ),
                "Acceptance fraction": f"{folded['acceptance_fraction']:.2f}",
            },
        ]
    )


def settings_table(analysis: dict[str, Any], blocks: list[str]) -> pd.DataFrame:
    """List configuration values so that the text never repeats them by hand.

    Parameters
    ----------
    analysis : dict
        Analysis configuration.
    blocks : list of str
        Names of the configuration blocks to show.

    Returns
    -------
    pandas.DataFrame
        Block, setting and value.
    """
    return pd.DataFrame(
        [
            {"Block": block, "Setting": name, "Value": str(value)}
            for block in blocks
            for name, value in analysis[block].items()
        ]
    )


def shape_table(shape: dict[str, Any]) -> pd.DataFrame:
    """List the fitted transit shape.

    Parameters
    ----------
    shape : dict
        Output of `src.fitting.fit_transit_shape`.

    Returns
    -------
    pandas.DataFrame
        Dimensionless parameters with uncertainties.
    """
    return pd.DataFrame(
        [
            {
                "Parameter": name.replace("_", " "),
                "Median": f"{value:.4f}",
                "Uncertainty": f"{shape['uncertainties'][name]:.4f}",
            }
            for name, value in shape["values"].items()
        ]
    )


def software_table(metadata: dict[str, Any]) -> pd.DataFrame:
    """List the software versions used in the stored run.

    Parameters
    ----------
    metadata : dict
        Content of ``results/run_metadata.json``.

    Returns
    -------
    pandas.DataFrame
        Package and version.
    """
    versions = {"python": metadata["python"], **metadata["packages"]}
    return pd.DataFrame(versions.items(), columns=["Package", "Version"])
