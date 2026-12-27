"""Maintain the reference list in APA 7 format.

``references/references.json`` (CSL-JSON) is the only file to edit by hand.
``references/references.md`` is generated from it.
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

from src.config import ROOT

logger = logging.getLogger(__name__)


def set_access_date(
    entries: list[dict[str, Any]], identifiers: set[str], access_date: date
) -> list[dict[str, Any]]:
    """Return a copy of the references with new access dates.

    Parameters
    ----------
    entries : list of dict
        CSL-JSON references.
    identifiers : set of str
        Identifiers of the references that were accessed again.
    access_date : datetime.date
        Access date.

    Returns
    -------
    list of dict
        Updated references.

    Raises
    ------
    KeyError
        If an identifier is unknown.
    """
    unknown = identifiers - {entry["id"] for entry in entries}
    if unknown:
        raise KeyError(f"Unknown references: {sorted(unknown)}")
    parts = [[access_date.year, access_date.month, access_date.day]]
    return [
        {**entry, "accessed": {"date-parts": parts}}
        if entry["id"] in identifiers
        else entry
        for entry in entries
    ]


def access_dates(entries: list[dict[str, Any]]) -> dict[str, str]:
    """List the access date of each reference.

    Parameters
    ----------
    entries : list of dict
        CSL-JSON references.

    Returns
    -------
    dict
        Title to date in YYYY-MM-DD format.
    """
    return {
        entry["title"]: date(*entry["accessed"]["date-parts"][0]).isoformat()
        for entry in entries
    }


def render_references(root: Path = ROOT) -> None:
    """Write ``references/references.md`` with the APA 7 CSL style.

    Parameters
    ----------
    root : Path
        Repository root. Quarto must be on the PATH.
    """
    source = root / "references" / "references.json"
    entries = json.loads(source.read_text(encoding="utf-8"))
    command = [
        "quarto",
        "pandoc",
        "--citeproc",
        "--bibliography",
        str(source),
        "--csl",
        str(root / "site" / "apa.csl"),
        "--from=markdown",
        "--to=commonmark",
        "--wrap=none",
    ]
    body = subprocess.run(
        command,
        input="---\nnocite: '@*'\n---\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines = [
        line for line in body.splitlines() if not line.startswith(("<div", "</div"))
    ]
    listing = "\n\n".join(line for line in lines if line.strip())
    rows = "\n".join(
        f"| {title} | {day} |" for title, day in sorted(access_dates(entries).items())
    )
    text = (
        "# References\n\n"
        "APA 7th edition. Generated from `references.json` by "
        "`python -m src.references`.\n\n"
        f"{listing}\n\n## Access dates\n\n"
        f"| Source | Last access |\n|---|---|\n{rows}\n"
    )
    (root / "references" / "references.md").write_text(text, encoding="utf-8")
    logger.info("Wrote %d references", len(entries))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    render_references()
