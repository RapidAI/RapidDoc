"""Default cache root shared by weights, calibration and compiled models."""

from pathlib import Path


def cache_root() -> Path:
    return Path.home() / ".cache" / "rapid_doc"
