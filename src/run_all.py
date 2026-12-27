"""Run the full analysis from raw data: ``python -m src.run_all``."""

from __future__ import annotations

import argparse
import logging
import os

from src.config import ROOT, load_analysis, load_json
from src.pipeline import measure_sectors, write_results

logger = logging.getLogger(__name__)


def sectors_to_process(initial: list[int], manifest: dict | None) -> list[int]:
    """Combine the configured sectors with those added by later updates.

    Parameters
    ----------
    initial : list of int
        Sectors listed in the analysis configuration.
    manifest : dict or None
        Content of ``data/manifest.json``, when it exists.

    Returns
    -------
    list of int
        Sorted sectors.
    """
    known = [entry["sector"] for entry in manifest["sectors"]] if manifest else []
    return sorted(set(initial) | set(known))


def main() -> None:
    """Parse the command line and run every step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    arguments = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    manifest_path = ROOT / "data" / "manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else None
    sectors = sectors_to_process(
        load_analysis()["download"]["initial_sectors"], manifest
    )
    measured = measure_sectors(sectors, ROOT, arguments.workers, reuse_shape=False)
    fit = write_results(measured, ROOT)
    logger.info(fit["conclusion"])


if __name__ == "__main__":
    main()
