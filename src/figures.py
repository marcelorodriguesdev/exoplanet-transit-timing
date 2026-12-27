"""Build the figures and tables shown on the site and in the README."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.chart_style import (
    INK,
    add_static_legend,
    add_static_source,
    label_static,
    new_static_figure,
    style_plotly,
)
from src.oc import evaluate_polynomial, published_decay_minutes

POINT, LINE, PARABOLA = "#257de0", "#f47230", "#00b894"
ZERO, EDGE = "#8c8c8c", "#ffffff"
HOURS_PER_DAY = 24.0
PPM = 1e6
CURVE_POINTS = 200
OC_TITLE = "Transit Timing (O−C) vs Epoch"
OC_LABELS = ("Epoch [transits since published T0]", "O−C [minutes]")
OC_LEGEND = "WASP-12 b: measured times and models"
ZERO_LABEL = "Published period, no decay (O−C = 0)"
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


def source_lines(target: dict[str, Any]) -> tuple[str, str]:
    """Describe the origin of the plotted data.

    Parameters
    ----------
    target : dict
        Target configuration.

    Returns
    -------
    tuple of str
        Light curve source, and ephemeris source with its access date.
    """
    table = target["archive_table"]
    return (
        "Data: TESS light curves (SPOC, 120 s), MAST.",
        f"Ephemeris: {table['default_parameter_set']}, "
        f"accessed {table['access_date']}.",
    )


def oc_figure(
    table: pd.DataFrame, fit: dict[str, Any], target: dict[str, Any]
) -> go.Figure:
    """Draw the interactive O-C diagram.

    Parameters
    ----------
    table : pandas.DataFrame
        Transit times with O-C and uncertainty in minutes.
    fit : dict
        Output of `src.oc.analyse_oc`.
    target : dict
        Target configuration.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with zoom and hover.
    """
    figure = go.Figure()
    figure.add_hline(
        y=0,
        line={"color": ZERO, "width": 1.5},
        layer="below",
        name=ZERO_LABEL,
        showlegend=True,
    )
    figure.add_scatter(
        x=table["epoch"],
        y=table["oc_minutes"],
        error_y={"array": table["oc_error_minutes"], "thickness": 1, "width": 0},
        mode="markers",
        name=f"TESS transits ({len(table)})",
        marker={"color": POINT, "size": 8, "line": {"color": EDGE, "width": 1}},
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
    figure.update_xaxes(title={"text": OC_LABELS[0], "font": {"size": 13}})
    figure.update_yaxes(title=OC_LABELS[1])
    style_plotly(figure, 580, _wrapped_source(target))
    return _finish(figure, OC_TITLE, OC_LEGEND)


def _wrapped_source(target: dict[str, Any]) -> str:
    """Break the source text into lines that fit a narrow screen."""
    return "<br>".join(source_lines(target)).replace(", accessed", ",<br>accessed")


def _finish(figure: go.Figure, title: str, legend: str) -> go.Figure:
    """Write the chart title above the legend and place the source text.

    The title is part of the legend, so the two cannot overlap when the legend
    wraps on a narrow screen. The empty first line is for the Plotly buttons.
    """
    text = f"<br><b>{title}</b><br>{legend}"
    # `style_plotly` adds the source text last. Keep it below the axis title.
    figure.layout.annotations[-1].update(yanchor="top", yshift=-55, align="right")
    return figure.update_layout(
        margin={"b": 115},
        legend={"title": {"text": text, "side": "top", "font": {"size": 14}}},
    )


def transit_gallery(
    windows: pd.DataFrame, sector: int, columns: int, target: dict[str, Any]
) -> go.Figure:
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
    target : dict
        Target configuration.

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
        x_title="Time from predicted mid-transit [hours]",
    )
    for index, epoch in enumerate(epochs):
        part = selected[selected["epoch"] == epoch]
        place = {"row": index // columns + 1, "col": index % columns + 1}
        hours = part["dt"] * HOURS_PER_DAY
        figure.add_scatter(
            x=hours,
            y=(part["flux"] - 1.0) * PPM,
            error_y={"array": part["flux_err"] * PPM, "thickness": 1, "width": 0},
            mode="markers",
            marker={"color": POINT, "size": 4},
            name="TESS, averaged in bins",
            showlegend=index == 0,
            hovertemplate="%{x:.2f} h<br>flux %{y:,.0f} ppm<extra></extra>",
            **place,
        )
        figure.add_scatter(
            x=hours,
            y=(part["model"] - 1.0) * PPM,
            mode="lines",
            line={"color": LINE, "width": 2},
            name="Fitted transit model",
            showlegend=index == 0,
            hovertemplate="model %{y:,.0f} ppm<extra></extra>",
            **place,
        )
    figure.update_yaxes(tickformat=",d")
    figure.update_yaxes(title={"text": "Rel. flux [ppm]", "font": {"size": 12}}, col=1)
    # The last row can be incomplete, so label the lowest panel of each column.
    for index in range(max(len(epochs) - columns, 0), len(epochs)):
        place = {"row": index // columns + 1, "col": index % columns + 1}
        figure.update_xaxes(showticklabels=True, **place)
    margins = 235
    height = 170 * rows + margins
    style_plotly(figure, height, _wrapped_source(target))
    # Leave room for the panel titles between the frames and the legend.
    figure.update_layout(margin={"l": 85}, legend={"y": 1 + 30 / (height - margins)})
    title = f"Relative Flux vs Time, Sector {sector}"
    return _finish(figure, title, f"WASP-12 b: {len(epochs)} fitted transits")


def save_oc_png(
    table: pd.DataFrame, fit: dict[str, Any], target: dict[str, Any], path: Path
) -> None:
    """Save the static O-C diagram for the README.

    Parameters
    ----------
    table : pandas.DataFrame
        Transit times with O-C and uncertainty in minutes.
    fit : dict
        Output of `src.oc.analyse_oc`.
    target : dict
        Target configuration.
    path : Path
        PNG file to write.
    """
    figure, axes = new_static_figure(9, 6)
    axes.axhline(0, color=ZERO, linewidth=1.2, label=ZERO_LABEL, zorder=1)
    axes.errorbar(
        table["epoch"],
        table["oc_minutes"],
        yerr=table["oc_error_minutes"],
        fmt="o",
        color=POINT,
        markersize=6,
        markeredgecolor=EDGE,
        markeredgewidth=0.6,
        elinewidth=0.8,
        label=f"TESS transits ({len(table)})",
    )
    curves = oc_curves(table, fit)
    for name, label, colour, dash in CURVE_STYLES:
        if name in curves:
            style = MATPLOTLIB_DASHES[dash]
            axes.plot(
                curves["epoch"],
                curves[name],
                style,
                color=colour,
                linewidth=2,
                label=label,
                zorder=3,
            )
    label_static(axes, OC_TITLE, *OC_LABELS)
    add_static_legend(axes, OC_LEGEND, 2)
    add_static_source(figure, " ".join(source_lines(target)))
    path.parent.mkdir(parents=True, exist_ok=True)
    # A fixed Software field keeps the file identical between runs.
    figure.savefig(path, metadata={"Software": None})
