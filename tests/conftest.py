"""Synthetic light curves with known transit times. No network access."""

import socket

import batman
import numpy as np
import pytest
from astropy.io import fits

from src.config import load_analysis

BJD_OFFSET = 2457000
CADENCE_DAYS = 120.0 / 86400.0
VALUES = {
    "tic_id": 12345,
    "period": 1.1,
    "t0": 2458800.3,
    "duration": 0.125,
    "radius_ratio": 0.118,
    "scaled_semi_major_axis": 3.04,
    "scaled_semi_major_axis_error": 0.034,
    "impact_parameter": 0.35,
    "impact_parameter_error": 0.034,
}
SHAPE = {
    "radius_ratio": 0.118,
    "scaled_semi_major_axis": 3.04,
    "impact_parameter": 0.35,
    "u1": 0.25,
    "u2": 0.2,
}
NOISE = 0.0015


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("Tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def values():
    return dict(VALUES)


@pytest.fixture
def shape():
    return dict(SHAPE)


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.setenv("TRANSIT_MCMC_PROFILE", "ci")
    return load_analysis()


def transit_signal(time, mid_times, radius_ratio=SHAPE["radius_ratio"]):
    """Multiply independent batman transits, one per injected mid-time."""
    flux = np.ones_like(time)
    for mid_time in mid_times:
        near = np.abs(time - mid_time) < 0.2
        if not near.any():
            continue
        params = batman.TransitParams()
        params.t0, params.per, params.rp = 0.0, VALUES["period"], radius_ratio
        params.a, params.ecc, params.w = SHAPE["scaled_semi_major_axis"], 0.0, 90.0
        cos_i = SHAPE["impact_parameter"] / SHAPE["scaled_semi_major_axis"]
        params.inc = np.degrees(np.arccos(cos_i))
        params.limb_dark, params.u = "quadratic", [SHAPE["u1"], SHAPE["u2"]]
        model = batman.TransitModel(
            params, time[near] - mid_time, supersample_factor=5, exp_time=CADENCE_DAYS
        )
        flux[near] *= model.light_curve(params)
    return flux


def write_spoc_file(folder, sector, start, days, offsets_minutes, rng):
    """Write a SPOC-like file and return its path and the injected mid-times."""
    time = np.arange(start, start + days, CADENCE_DAYS)
    first = int(np.ceil((time[0] - VALUES["t0"]) / VALUES["period"]))
    last = int(np.floor((time[-1] - VALUES["t0"]) / VALUES["period"]))
    epochs = np.arange(first, last + 1)
    offsets = np.resize(offsets_minutes, len(epochs))
    injected = VALUES["t0"] + epochs * VALUES["period"] + offsets / 1440.0
    trend = 1.0 + 0.01 * np.sin(2 * np.pi * (time - start) / 9.0)
    flux = 1500.0 * trend * transit_signal(time, injected)
    flux += 1500.0 * NOISE * rng.standard_normal(len(time))
    quality = np.zeros(len(time), dtype=np.int32)
    flux[100:110] = np.nan
    quality[200:220] = 128
    flux[200:220] *= 3.0
    error = np.full(len(time), 1500.0 * NOISE, dtype=np.float32)
    columns = [
        fits.Column("TIME", "D", array=time - BJD_OFFSET, unit="BJD - 2457000, days"),
        fits.Column("TIMECORR", "E", array=np.zeros(len(time)), unit="d"),
        fits.Column("CADENCENO", "J", array=np.arange(len(time))),
        fits.Column("SAP_FLUX", "E", array=flux, unit="e-/s"),
        fits.Column("SAP_FLUX_ERR", "E", array=error, unit="e-/s"),
        fits.Column("PDCSAP_FLUX", "E", array=flux, unit="e-/s"),
        fits.Column("PDCSAP_FLUX_ERR", "E", array=error, unit="e-/s"),
        fits.Column("QUALITY", "J", array=quality),
    ]
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    table.header.update(
        {
            "BJDREFI": BJD_OFFSET,
            "BJDREFF": 0.0,
            "TIMESYS": "TDB",
            "TIMEREF": "SOLARSYSTEM",
            "TIMEUNIT": "d",
            "TIMEDEL": CADENCE_DAYS,
            "CROWDSAP": 1.0,
            "EXPOSURE": days,
        }
    )
    primary = fits.PrimaryHDU()
    primary.header.update(
        {
            "TELESCOP": "TESS",
            "ORIGIN": "NASA/Ames",
            "CREATOR": "synthetic LightCurveExporterPipelineModule",
            "PROCVER": "synthetic",
            "DATE": "2000-01-01",
            "DATA_REL": 0,
            "OBJECT": f"TIC {VALUES['tic_id']}",
            "TICID": VALUES["tic_id"],
            "SECTOR": sector,
            "CAMERA": 1,
            "CCD": 1,
        }
    )
    path = folder / f"tess-s{sector:04d}-synthetic-s_lc.fits"
    fits.HDUList([primary, table]).writeto(path)
    return path, dict(zip(epochs.tolist(), injected.tolist(), strict=True))


@pytest.fixture
def spoc_file(tmp_path):
    rng = np.random.default_rng(11)
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    offsets = np.array([0.0, 3.0, -4.0, 1.5, 6.0, -2.0])
    return write_spoc_file(raw, 7, VALUES["t0"] + 109.45, 6.6, offsets, rng)
