"""Load configuration files and project paths."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MCMC_PROFILE_VARIABLE = "TRANSIT_MCMC_PROFILE"
DEFAULT_MCMC_PROFILE = "production"


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file.

    Parameters
    ----------
    path : Path
        File to read.

    Returns
    -------
    dict
        Parsed content.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, content: dict[str, Any]) -> None:
    """Write a JSON file with stable formatting.

    Parameters
    ----------
    path : Path
        File to write. Parent folders are created.
    content : dict
        JSON-serialisable content.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def load_target(root: Path = ROOT) -> dict[str, Any]:
    """Load the target description, including sources and access dates.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    dict
        Content of ``config/target.json``.
    """
    return load_json(root / "config" / "target.json")


def target_values(target: dict[str, Any]) -> dict[str, Any]:
    """Extract plain values from the documented target parameters.

    Parameters
    ----------
    target : dict
        Content of ``config/target.json``.

    Returns
    -------
    dict
        Parameter name to value. Units are those given in the file: days for
        ``period`` and ``duration``, BJD_TDB for ``t0``, degrees for angles.
    """
    return {name: entry["value"] for name, entry in target["parameters"].items()}


def load_analysis(root: Path = ROOT) -> dict[str, Any]:
    """Load analysis constants and select the MCMC profile.

    The environment variable ``TRANSIT_MCMC_PROFILE`` selects the profile. The
    configuration file itself is never changed.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    dict
        Analysis constants, with the selected profile in the ``mcmc`` key.

    Raises
    ------
    ValueError
        If the requested profile does not exist.
    """
    analysis = load_json(root / "config" / "analysis.json")
    profile = os.environ.get(MCMC_PROFILE_VARIABLE, DEFAULT_MCMC_PROFILE)
    profiles = analysis["mcmc_profiles"]
    if profile not in profiles:
        raise ValueError(
            f"Unknown MCMC profile {profile!r} in {MCMC_PROFILE_VARIABLE}. "
            f"Available profiles: {sorted(profiles)}"
        )
    analysis["mcmc"] = {"profile": profile, **profiles[profile]}
    return analysis
