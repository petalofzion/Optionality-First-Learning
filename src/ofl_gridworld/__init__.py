"""Optionality-First Learning gridworld suite."""

from importlib import metadata

def get_version() -> str:
    """Return the installed package version."""
    try:
        return metadata.version("ofl-gridworld")
    except metadata.PackageNotFoundError:  # pragma: no cover
        return "0.0.0"

__all__ = ["get_version"]
