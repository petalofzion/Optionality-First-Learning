#!/usr/bin/env python
"""Convenience launcher for the OFL smoke test."""

from pathlib import Path

from ofl_gridworld.cli.smoke import main as smoke_main


def run() -> None:
    smoke_main(
        config_path=Path("configs/ofl_xs.yaml"),
        steps=5000,
        variant="ofl",
    )


if __name__ == "__main__":
    run()
