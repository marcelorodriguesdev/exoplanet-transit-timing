"""Download SPOC light curves from MAST and describe the local files."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import lightkurve as lk
from astropy.io import fits

logger = logging.getLogger(__name__)


def download_sectors(
    tic_id: int, sectors: list[int], settings: dict[str, Any], raw_dir: Path
) -> list[Path]:
    """Download one SPOC light curve per sector, reusing files already present.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    sectors : list of int
        Sectors to download.
    settings : dict
        The ``download`` block of the analysis configuration. The exposure time
        is in seconds.
    raw_dir : Path
        Destination folder. Existing files are never modified.

    Returns
    -------
    list of Path
        Light curve files, ordered by sector.

    Raises
    ------
    RuntimeError
        If MAST does not return exactly one product for a requested sector.
    """
    local = find_local_files(raw_dir, tic_id)
    missing = [sector for sector in sectors if sector not in local]
    if missing:
        logger.info("Searching MAST for TIC %s, sectors %s", tic_id, missing)
        search = lk.search_lightcurve(
            f"TIC {tic_id}",
            mission=settings["mission"],
            author=settings["author"],
            exptime=settings["exptime_seconds"],
            sector=missing,
        )
        found = sorted(int(value) for value in search.table["sequence_number"])
        if found != sorted(missing):
            raise RuntimeError(
                f"MAST returned sectors {found}, but {sorted(missing)} were requested"
            )
        search.download_all(quality_bitmask="none", download_dir=str(raw_dir))
        local = find_local_files(raw_dir, tic_id)
    still_missing = [sector for sector in sectors if sector not in local]
    if still_missing:
        raise RuntimeError(f"No local file after download: sectors {still_missing}")
    return [local[sector] for sector in sorted(sectors)]


def find_local_files(raw_dir: Path, tic_id: int) -> dict[int, Path]:
    """Map sectors to the 120 s light curve files already in a folder.

    Parameters
    ----------
    raw_dir : Path
        Folder to search recursively.
    tic_id : int
        TESS Input Catalog identifier.

    Returns
    -------
    dict
        Sector number to file path.
    """
    files = {}
    for path in sorted(Path(raw_dir).rglob("*-s_lc.fits")):
        header = fits.getheader(path, 0)
        if int(header["TICID"]) == tic_id:
            files[int(header["SECTOR"])] = path
    return files


def describe_file(path: Path, flux_column: str) -> dict[str, Any]:
    """Summarise a light curve file for the provenance record.

    Parameters
    ----------
    path : Path
        SPOC light curve file.
    flux_column : str
        Flux column used in the analysis.

    Returns
    -------
    dict
        Sector, cadence in seconds, number of points, versions and checksum.
    """
    path = Path(path)
    with fits.open(path) as hdus:
        primary, table = hdus[0].header, hdus[1].header
        n_points = len(hdus[1].data)
    return {
        "sector": int(primary["SECTOR"]),
        "file": path.name,
        "cadence_seconds": round(table["TIMEDEL"] * 86400),
        "n_points": n_points,
        "flux_column": flux_column,
        "data_release": int(primary["DATA_REL"]),
        "pipeline_version": str(primary["PROCVER"]),
        "file_date": str(primary["DATE"]),
        "crowdsap": float(table["CROWDSAP"]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
