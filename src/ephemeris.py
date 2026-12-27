"""Query the current ephemeris from the NASA Exoplanet Archive through TAP.

The table ``ps`` and its columns are described at
https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html and in
``TAP_SCHEMA.columns``.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from html import unescape
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TIMEOUT_SECONDS = 120
HOURS_PER_DAY = 24.0
COLUMNS = (
    "pl_name",
    "pl_refname",
    "pl_orbper",
    "pl_orbpererr1",
    "pl_tranmid",
    "pl_tranmiderr1",
    "pl_tsystemref",
    "pl_trandur",
    "pl_trandurerr1",
    "rowupdate",
    "releasedate",
)


def build_query_url(planet: str) -> str:
    """Build the TAP request for the default parameter set of a planet.

    Parameters
    ----------
    planet : str
        Planet name as used by the archive, for example ``WASP-12 b``.

    Returns
    -------
    str
        Address of a synchronous TAP query with JSON output.
    """
    name = planet.replace("'", "''")
    query = (
        f"select {','.join(COLUMNS)} from ps where default_flag=1 and pl_name='{name}'"
    )
    return f"{TAP_URL}?{urlencode({'query': query, 'format': 'json'})}"


def fetch_text(url: str) -> str:
    """Read a text resource.

    Parameters
    ----------
    url : str
        HTTPS address.

    Returns
    -------
    str
        Response body.
    """
    with urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        return response.read().decode("utf-8")


def query_current_ephemeris(
    planet: str, fetch: Callable[[str], str] = fetch_text
) -> dict[str, Any]:
    """Read the default ephemeris of a planet.

    Parameters
    ----------
    planet : str
        Planet name as used by the archive.
    fetch : callable
        Function that returns the body of an address. Tests replace it.

    Returns
    -------
    dict
        ``period``, ``period_error``, ``duration``, ``duration_error`` and
        ``t0_error`` in days, ``t0`` in BJD_TDB, the reference, the version
        stamp of the table row and the address used.

    Raises
    ------
    RuntimeError
        If the archive does not return exactly one complete row in BJD_TDB.
    """
    url = build_query_url(planet)
    body = fetch(url)
    try:
        rows = json.loads(body)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"The archive did not return JSON: {body[:300]}") from error
    if len(rows) != 1:
        raise RuntimeError(f"Expected one default row for {planet}, got {len(rows)}")
    row = rows[0]
    missing = [name for name in COLUMNS if row.get(name) is None]
    if missing:
        raise RuntimeError(f"The default row for {planet} lacks {missing}")
    if row["pl_tsystemref"] != "BJD-TDB":
        raise RuntimeError(f"T0 is in {row['pl_tsystemref']}, not BJD-TDB")
    return {
        "period": row["pl_orbper"],
        "period_error": row["pl_orbpererr1"],
        "t0": row["pl_tranmid"],
        "t0_error": row["pl_tranmiderr1"],
        "duration": row["pl_trandur"] / HOURS_PER_DAY,
        "duration_error": row["pl_trandurerr1"] / HOURS_PER_DAY,
        "reference": unescape(re.sub(r"<[^>]*>", "", row["pl_refname"])).strip(),
        "row_update": row["rowupdate"],
        "release_date": row["releasedate"],
        "url": url,
    }


def ephemeris_changed(target: dict[str, Any], current: dict[str, Any]) -> bool:
    """Check whether the archive values differ from the stored ones.

    Parameters
    ----------
    target : dict
        Content of ``config/target.json``.
    current : dict
        Output of `query_current_ephemeris`.

    Returns
    -------
    bool
        True when the period, T0 or duration changed.
    """
    stored = target["parameters"]
    return any(
        stored[name]["value"] != current[name] for name in ("period", "t0", "duration")
    )


def update_target(
    target: dict[str, Any], current: dict[str, Any], access_date: str
) -> dict[str, Any]:
    """Return a copy of the target with the current ephemeris.

    Parameters
    ----------
    target : dict
        Content of ``config/target.json``.
    current : dict
        Output of `query_current_ephemeris`.
    access_date : str
        Date in YYYY-MM-DD format.

    Returns
    -------
    dict
        Updated target. Shape parameters are unchanged.
    """
    updated = copy.deepcopy(target)
    for name in (
        "period",
        "period_error",
        "t0",
        "t0_error",
        "duration",
        "duration_error",
    ):
        entry = updated["parameters"][name]
        if entry["value"] != current[name]:
            entry.pop("note", None)
        entry |= {
            "value": current[name],
            "reference": current["reference"],
            "row_update": current["row_update"],
            "url": current["url"],
            "access_date": access_date,
        }
    updated["archive_table"] |= {
        "default_parameter_set": current["reference"],
        "row_update": current["row_update"],
        "release_date": current["release_date"],
        "access_date": access_date,
    }
    return updated
