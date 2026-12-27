"""Record every access to an external source."""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = ("url", "access_date", "excerpt_used", "status")


def append_access(
    log_path: Path, url: str, access_date: str, excerpt: str, status: str
) -> None:
    """Append one row to the access log.

    Parameters
    ----------
    log_path : Path
        CSV file. It is created with a header when missing.
    url : str
        Address that was accessed.
    access_date : str
        Date in YYYY-MM-DD format.
    excerpt : str
        Short description of the content that was used.
    status : str
        ``verified``, or ``unverified`` followed by the reason.

    Raises
    ------
    ValueError
        If the status does not start with one of the two allowed words.
    """
    if not status.startswith(("verified", "unverified")):
        raise ValueError(f"Invalid access status: {status!r}")
    log_path = Path(log_path)
    is_new = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if is_new:
            writer.writerow(FIELDS)
        writer.writerow([url, access_date, excerpt, status])
