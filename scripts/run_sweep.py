"""Run hyperparameter sweeps over learning-rate and entropy-coefficient pairs."""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional

import typer

DEFAULT_LRS = [1e-3, 3e-4]
DEFAULT_ENTS = [0.0, 0.01]

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _list_from_option(values: Iterable[float] | None, defaults: List[float]) -> List[float]:
    if not values:
        return defaults
    return list(dict.fromkeys(float(v) for v in values))


@app.command()
def main(
    config_path: Path = typer.Option(Path("configs/ofl_fair_xs.yaml"), help="Base config."),
    output_root: Path = typer.Option(Path("logs/ofl_fair_sweep"), help="Root directory for sweep runs."),
    learning_rates: Optional[List[float]] = typer.Option(None, help="Learning rate values to sweep."),
    ent_coefs: Optional[List[float]] = typer.Option(None, help="Entropy coefficient values to sweep."),
    variants: Optional[List[str]] = typer.Option(None, help="Optional subset of variants to train."),
    dry_run: bool = typer.Option(False, help="Print commands without executing."),
) -> None:
    """Execute train_ofl.py across an LR × entropy grid."""

    lrs = _list_from_option(learning_rates, DEFAULT_LRS)
    ents = _list_from_option(ent_coefs, DEFAULT_ENTS)
    combos = list(itertools.product(lrs, ents))

    output_root.mkdir(parents=True, exist_ok=True)

    for lr, ent in combos:
        sweep_dir = output_root / f"lr{lr:g}_ent{ent:g}"
        sweep_dir.mkdir(parents=True, exist_ok=True)

        base_cmd = [
            "python3",
            "train_ofl.py",
            "--config-path",
            str(config_path),
            "--output-dir",
            str(sweep_dir),
            "--override-learning-rate",
            f"{lr}",
            "--override-ent-coef",
            f"{ent}",
        ]

        if variants:
            for variant in variants:
                cmd = base_cmd + ["--variant", variant]
                typer.echo(" ".join(cmd))
                if not dry_run:
                    subprocess.run(cmd, check=True)
        else:
            typer.echo(" ".join(base_cmd))
            if not dry_run:
                subprocess.run(base_cmd, check=True)


if __name__ == "__main__":  # pragma: no cover
    app()
