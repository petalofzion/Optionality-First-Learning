"""Generate scatter and IQM plots from evaluation logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import typer

DEFAULT_METRIC = "success_rate"

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _load_eval_files(log_dir: Path, variant: str, phase: str) -> Dict[str, List[float]]:
    values: Dict[str, List[float]] = {}
    for seed_dir in sorted(log_dir.glob("seed_*")):
        eval_path = seed_dir / f"eval_{variant}_{phase}.json"
        if not eval_path.exists():
            fallback = seed_dir / f"eval_{variant}.json"
            if fallback.exists():
                eval_path = fallback
            else:
                continue
        data = json.loads(eval_path.read_text())
        for task, entries in data.get("tasks", {}).items():
            for entry in entries:
                metric = entry.get(DEFAULT_METRIC)
                if metric is None:
                    continue
                values.setdefault(task, []).append(float(metric))
    return values


def _plot_scatter(ax, variants: List[str], task_data: Dict[str, Dict[str, List[float]]]) -> None:
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for idx, variant in enumerate(variants):
        color = colors[idx % len(colors)]
        for task, data in task_data.get(variant, {}).items():
            xs = np.full(len(data), idx + 1)
            ax.scatter(xs, data, color=color, label=f"{variant}:{task}")
    ax.set_xticks(range(1, len(variants) + 1))
    ax.set_xticklabels(variants, rotation=45, ha="right")


def _plot_iqm(ax, aggregate: Dict[str, Dict[str, Dict[str, float]]], variants: List[str], task: str, phase: str) -> None:
    means = []
    err_low = []
    err_high = []
    for variant in variants:
        phase_data = aggregate.get(variant, {}).get("phases", {}).get(phase, {})
        task_metrics = phase_data.get(task, {})
        iqm = task_metrics.get(f"{DEFAULT_METRIC}_iqm", 0.0)
        low = task_metrics.get(f"{DEFAULT_METRIC}_iqm_ci_low", iqm)
        high = task_metrics.get(f"{DEFAULT_METRIC}_iqm_ci_high", iqm)
        means.append(iqm)
        err_low.append(iqm - low)
        err_high.append(high - iqm)
    x = np.arange(len(variants))
    ax.bar(x, means, yerr=[err_low, err_high], align="center", alpha=0.7, ecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=45, ha="right")
    ax.set_ylabel(f"IQM {DEFAULT_METRIC}")


@app.command()
def main(
    log_dir: Path = typer.Option(Path("logs/ofl_fair_xs"), help="Logs directory."),
    aggregate_path: Path = typer.Option(Path("reports/generated/ofl_fair_xs_results.json"), help="Aggregated metrics JSON."),
    output_dir: Path = typer.Option(Path("reports/plots"), help="Directory to save plots."),
    metric: str = typer.Option(DEFAULT_METRIC, help="Metric to visualise."),
    phase: str = typer.Option("pretrain", help="Phase to plot (pretrain or finetune)."),
    task: Optional[str] = typer.Option(None, help="Specific task to plot IQM for (default first task)."),
) -> None:
    """Create scatter plots per variant and IQM bar charts from evaluation JSON."""

    global DEFAULT_METRIC
    DEFAULT_METRIC = metric

    output_dir.mkdir(parents=True, exist_ok=True)

    agg_data = json.loads(aggregate_path.read_text())
    variants = list(agg_data.get("variants", {}).keys())
    if not variants:
        typer.echo("No variants found in aggregate file.")
        raise typer.Exit(1)

    # Scatter plot: per variant/per task values across seeds
    task_data: Dict[str, Dict[str, List[float]]] = {}
    for variant in variants:
        task_data[variant] = _load_eval_files(log_dir, variant, phase)

    fig, ax = plt.subplots(figsize=(12, 6))
    _plot_scatter(ax, variants, task_data)
    ax.set_title(f"{metric} scatter ({phase})")
    ax.set_ylabel(metric)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize="small")
    fig.tight_layout()
    scatter_path = output_dir / f"scatter_{metric}_{phase}.png"
    fig.savefig(scatter_path, dpi=200)
    plt.close(fig)

    # IQM plot: choose task
    sample_variant = variants[0]
    tasks_avail = list(agg_data["variants"][sample_variant]["phases"][phase].keys())
    if not tasks_avail:
        typer.echo("No tasks found for IQM plot.")
        raise typer.Exit(1)
    target_task = task or tasks_avail[0]

    fig, ax = plt.subplots(figsize=(12, 6))
    aggregate_variants = {v: agg_data["variants"][v] for v in variants}
    _plot_iqm(ax, aggregate_variants, variants, target_task, phase)
    ax.set_title(f"IQM {metric} with 95% CI ({phase} / {target_task})")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    iqm_path = output_dir / f"iqm_{metric}_{phase}_{target_task}.png"
    fig.savefig(iqm_path, dpi=200)
    plt.close(fig)

    typer.echo(f"Saved scatter to {scatter_path}")
    typer.echo(f"Saved IQM bar to {iqm_path}")


if __name__ == "__main__":  # pragma: no cover
    app()
