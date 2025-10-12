"""Run a lightweight end-to-end OFL smoke test."""

from __future__ import annotations

from pathlib import Path

import typer

from .eval import main as eval_main
from .train import main as train_main

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    config_path: Path = typer.Option(Path("configs/ofl_xs.yaml"), help="Smoke config."),
    steps: int = typer.Option(20000, help="Training timesteps for smoke."),
    variant: str = typer.Option("ofl", help="Variant to smoke-test."),
) -> None:
    """Train and evaluate a minimal OFL run."""

    output_dir = Path(f"logs/smoke/{variant}")
    train_main(config_path=config_path, total_steps=steps, output_dir=output_dir, variant=variant)
    model_path = output_dir / "seed_0" / f"ppo_{variant}.zip"
    if not model_path.exists():
        typer.echo(f"Model not found at {model_path}; skipping evaluation.")
        return
    eval_main(
        model_path=model_path,
        config_path=config_path,
        variant=variant,
        output_file=output_dir / "smoke_eval.json",
    )


if __name__ == "__main__":  # pragma: no cover
    app()
