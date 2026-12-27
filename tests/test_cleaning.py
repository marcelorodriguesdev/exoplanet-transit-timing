import numpy as np
import pytest
from astropy.io import fits

from src.cleaning import (
    bjd_reference,
    clean_sector,
    detrend,
    load_light_curve,
    mask_transits,
    select_good_cadences,
)


def test_load_light_curve_keeps_every_cadence(spoc_file):
    path, _ = spoc_file
    assert len(load_light_curve(path, "pdcsap_flux")) == len(fits.getdata(path, 1))


def test_bjd_reference(spoc_file):
    assert bjd_reference(spoc_file[0]) == 2457000.0


def test_bjd_reference_rejects_other_time_systems(spoc_file):
    path, _ = spoc_file
    fits.setval(path, "TIMESYS", value="UTC", ext=1)
    with pytest.raises(ValueError, match="not barycentric TDB"):
        bjd_reference(path)


def test_select_good_cadences(spoc_file):
    raw = load_light_curve(spoc_file[0], "pdcsap_flux")
    good = select_good_cadences(raw)
    assert len(good) == len(raw) - 30
    assert float(np.nanmedian(good.flux.value)) == pytest.approx(1.0)
    assert np.all(np.asarray(good["quality"]) == 0)


def test_select_good_cadences_fails_when_empty(spoc_file):
    raw = load_light_curve(spoc_file[0], "pdcsap_flux")
    raw["quality"] = np.ones(len(raw), dtype=int)
    with pytest.raises(ValueError, match="No cadence left"):
        select_good_cadences(raw)


def test_mask_covers_injected_transits(spoc_file, values):
    path, injected = spoc_file
    curve = select_good_cadences(load_light_curve(path, "pdcsap_flux"))
    t0 = values["t0"] - 2457000.0
    mask = mask_transits(curve, values["period"], t0, values["duration"], 1.2)
    for mid_time in injected.values():
        near = np.abs(curve.time.value + 2457000.0 - mid_time) < 0.05
        assert mask[near].all()
    assert 0.08 < mask.mean() < 0.2


def test_detrend_removes_trend_and_keeps_depth(spoc_file, values, analysis):
    path, _ = spoc_file
    curve = select_good_cadences(load_light_curve(path, "pdcsap_flux"))
    t0 = values["t0"] - 2457000.0
    mask = mask_transits(curve, values["period"], t0, values["duration"], 1.2)
    flat = detrend(curve, mask, analysis["cleaning"]).flux.value
    assert float(np.nanstd(flat[~mask])) == pytest.approx(0.0015, rel=0.1)
    assert float(np.nanpercentile(flat[mask], 10)) == pytest.approx(0.985, abs=0.003)


def test_clean_sector_returns_bjd(spoc_file, values, analysis):
    data = clean_sector(spoc_file[0], values, analysis)
    assert list(data.columns) == ["time", "flux", "flux_err", "sector"]
    assert data["time"].min() > 2458000
    assert not data.isna().any().any()
