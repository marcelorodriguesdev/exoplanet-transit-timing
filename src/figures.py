"""Build the figures and tables shown on the site and in the README."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.oc import evaluate_polynomial, published_decay_minutes

POINT, LINE, PARABOLA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
HOURS_PER_DAY = 24.0
CURVE_POINTS = 200
CURVE_STYLES = (
    ("linear", "Line fit (constant period)", LINE, "dash"),
    ("quadratic", "Parabola fit (changing period)", PARABOLA, "solid"),
    ("published", "Published decay, not fitted", INK, "dot"),
)
MATPLOTLIB_DASHES = {"dash": "--", "solid": "-", "dot": ":"}


def oc_curves(table: pd.DataFrame, fit: dict[str, Any]) -> pd.DataFrame:
    """Sample the linear and quadratic O-C fits.

    Parameters
    ----------
    table : pandas.DataFrame
        Transit times with an ``epoch`` column.
    fit : dict
        Output of `src.oc.analyse_oc`.

    Returns
    -------
    pandas.DataFrame
        Epoch and the curves in minutes. The ``published`` column exists only
        when a published decay term applies.
    """
    epoch = np.linspace(table["epoch"].min(), table["epoch"].max(), CURVE_POINTS)
    curves = pd.DataFrame(
        {
            "epoch": epoch,
            "linear": evaluate_polynomial(fit["linear"], epoch),
            "quadratic": evaluate_polynomial(fit["quadratic"], epoch),
        }
    )
    if fit["published_ephemeris"]:
        curves["published"] = published_decay_minutes(
            epoch, fit["published_ephemeris"]["dp_de"]
        )
    return curves


def _style(figure: go.Figure, height: int) -> go.Figure:
    """Apply the shared look to a Plotly figure."""
    figure.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": INK, "family": "system-ui, sans-serif"},
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=MUTED)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=MUTED)
    return figure


def oc_figure(table: pd.DataFrame, fit: dict[str, Any]) -> go.Figure:
    """Draw the interactive O-C diagram.

    Parameters
    ----------
    table : pandas.DataFrame
        Transit times with O-C and uncertainty in minutes.
    fit : dict
        Output of `src.oc.analyse_oc`.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with zoom and hover.
    """
    figure = go.Figure()
    figure.add_scatter(
        x=table["epoch"],
        y=table["oc_minutes"],
        error_y={"array": table["oc_error_minutes"], "thickness": 1, "width": 0},
        mode="markers",
        name="TESS transits",
        marker={"color": POINT, "size": 8, "line": {"color": SURFACE, "width": 1}},
        customdata=table[["sector", "time_bjd_tdb", "oc_error_minutes"]],
        hovertemplate=(
            "Epoch %{x}<br>O−C %{y:.2f} ± %{customdata[2]:.2f} min"
            "<br>BJD_TDB %{customdata[1]:.5f}"
            "<br>Sector %{customdata[0]}<extra></extra>"
        ),
    )
    curves = oc_curves(table, fit)
    for name, label, colour, dash in CURVE_STYLES:
        if name not in curves:
            continue
        figure.add_scatter(
            x=curves["epoch"],
            y=curves[name],
            mode="lines",
            name=label,
            line={"color": colour, "width": 2, "dash": dash},
            hovertemplate="%{y:.2f} min<extra>" + label + "</extra>",
        )
    figure.update_xaxes(title="Epoch (transits since the published T0)")
    figure.update_yaxes(title="O−C (minutes)")
    figure.update_layout(legend={"orientation": "h", "y": 1.1})
    return _style(figure, 480)


def transit_gallery(windows: pd.DataFrame, sector: int, columns: int) -> go.Figure:
    """Draw one subplot per transit for one sector.

    Parameters
    ----------
    windows : pandas.DataFrame
        Binned windows with ``epoch``, ``dt`` (days), ``flux``, ``flux_err``
        and ``model``.
    sector : int
        TESS sector.
    columns : int
        Number of subplot columns.

    Returns
    -------
    plotly.graph_objects.Figure
        Grid with data and model.
    """
    selected = windows[windows["sector"] == sector]
    epochs = sorted(selected["epoch"].unique())
    rows = math.ceil(len(epochs) / columns)
    figure = make_subplots(
        rows=rows,
        cols=columns,
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=[f"Epoch {epoch}" for epoch in epochs],
        horizontal_spacing=0.02,
        vertical_spacing=0.25 / rows,
    )
    for index, epoch in enumerate(epochs):
        part = selected[selected["epoch"] == epoch]
        place = {"row": index // columns + 1, "col": index % columns + 1}
        hours = part["dt"] * HOURS_PER_DAY
        figure.add_scatter(
            x=hours,
            y=part["flux"],
            error_y={"array": part["flux_err"], "thickness": 1, "width": 0},
            mode="markers",
            marker={"color": POINT, "size": 4},
            name="TESS, binned",
            showlegend=index == 0,
            hovertemplate="%{x:.2f} h<br>flux %{y:.4f}<extra></extra>",
            **place,
        )
        figure.add_scatter(
            x=hours,
            y=part["model"],
            mode="lines",
            line={"color": LINE, "width": 2},
            name="Model",
            showlegend=index == 0,
            hovertemplate="model %{y:.4f}<extra></extra>",
            **place,
        )
    figure.update_xaxes(title="Hours from prediction", row=rows)
    figure.update_yaxes(title="Flux", col=1)
    figure.update_layout(legend={"orientation": "h", "y": 1 + 0.25 / rows})
    return _style(figure, 170 * rows + 120)


def save_oc_png(table: pd.DataFrame, fit: dict[str, Any], path: Path) -> None:
    """Save the static O-C diagram for the README.

    Parameters
    ----------
    table : pandas.DataFrame
        Transit times with O-C and uncertainty in minutes.
    fit : dict
        Output of `src.oc.analyse_oc`.
    path : Path
        PNG file to write.
    """
    figure, axis = plt.subplots(figsize=(9, 4.8), dpi=150)
    axis.errorbar(
        table["epoch"],
        table["oc_minutes"],
        yerr=table["oc_error_minutes"],
        fmt="o",
        color=POINT,
        markersize=4,
        elinewidth=0.8,
        label="TESS transits",
    )
    curves = oc_curves(table, fit)
    for name, label, colour, dash in CURVE_STYLES:
        if name in curves:
            style = MATPLOTLIB_DASHES[dash]
            axis.plot(
                curves["epoch"],
                curves[name],
                style,
                color=colour,
                label=label,
                zorder=3,
            )
    axis.set_xlabel("Epoch (transits since the published T0)")
    axis.set_ylabel("O−C (minutes)")
    axis.set_title("WASP-12 b transit times against the published ephemeris")
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A fixed Software field keeps the file identical between runs.
    figure.savefig(path, metadata={"Software": None})
    plt.close(figure)
