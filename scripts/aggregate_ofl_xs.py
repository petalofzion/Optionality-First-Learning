"""Aggregate OFL-xs experiment results with bootstrap confidence intervals."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Tuple

import typer
import numpy as np

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _bootstrap_ci(samples: List[float], reps: int = 2000, alpha: float = 0.05) -> Tuple[float, float]:
    """Return percentile bootstrap CI for the sample mean."""

    if not samples:
        return 0.0, 0.0
    if len(samples) == 1:
        return samples[0], samples[0]

    import random

    rng = random.Random(0xCAFEBABE)
    n = len(samples)
    means: List[float] = []
    for _ in range(reps):
        draw = [samples[rng.randrange(n)] for _ in range(n)]
        means.append(mean(draw))
    means.sort()
    low_idx = max(0, int((alpha / 2) * reps))
    high_idx = min(reps - 1, int((1 - alpha / 2) * reps))
    return means[low_idx], means[high_idx]


def _iqm(values: List[float]) -> float:
    if not values:
        return 0.0
    arr = np.sort(np.asarray(values))
    n = arr.size
    if n < 4:
        return float(np.mean(arr))
    trim = max(1, int(0.25 * n))
    return float(np.mean(arr[trim : n - trim]))


def _bootstrap_iqm(samples: List[float], reps: int = 2000, alpha: float = 0.05) -> Tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    if len(samples) == 1:
        val = float(samples[0])
        return val, val
    rng = np.random.default_rng(0xABCDEF)
    n = len(samples)
    iqm_vals = []
    for _ in range(reps):
        draw = rng.choice(samples, size=n, replace=True)
        iqm_vals.append(_iqm(draw.tolist()))
    iqm_array = np.sort(np.asarray(iqm_vals))
    low = iqm_array[int((alpha / 2) * reps)]
    high = iqm_array[min(reps - 1, int((1 - alpha / 2) * reps))]
    return float(low), float(high)


def _collect_metric(series: List[Dict[str, float]], metric: str) -> List[float]:
    values = []
    for entry in series:
        if metric in entry:
            values.append(float(entry[metric]))
    return values


def _aggregate_task(entries: List[Dict[str, float]], metrics: Iterable[str]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    for metric in metrics:
        series = _collect_metric(entries, metric)
        if not series:
            continue
        summary[f"{metric}_mean"] = float(mean(series))
        summary[f"{metric}_std"] = float(pstdev(series)) if len(series) > 1 else 0.0
        summary[f"{metric}_min"] = float(min(series))
        summary[f"{metric}_max"] = float(max(series))
        ci_low, ci_high = _bootstrap_ci(series)
        summary[f"{metric}_ci_low"] = float(ci_low)
        summary[f"{metric}_ci_high"] = float(ci_high)
        summary[f"{metric}_num_samples"] = len(series)
        iqm_val = _iqm(series)
        iqm_low, iqm_high = _bootstrap_iqm(series)
        summary[f"{metric}_iqm"] = float(iqm_val)
        summary[f"{metric}_iqm_ci_low"] = float(iqm_low)
        summary[f"{metric}_iqm_ci_high"] = float(iqm_high)
    return summary


def _load_eval(path: Path) -> Dict[str, List[Dict[str, float]]]:
    data = json.loads(path.read_text())
    tasks = {}
    for name, entries in data.get("tasks", {}).items():
        tasks[name] = entries
    return tasks


def _collect_variants(
    log_root: Path,
    variants: Iterable[str],
    phases: Iterable[str],
) -> Dict[str, Dict[str, Dict[str, List[Dict[str, float]]]]]:
    result: Dict[str, Dict[str, Dict[str, List[Dict[str, float]]]]] = {}
    phase_list = list(phases)
    for variant in variants:
        phase_map: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
        for phase in phase_list:
            phase_tasks: Dict[str, List[Dict[str, float]]] = {}
            for seed_dir in sorted(log_root.glob("seed_*")):
                level_dirs = [p for p in seed_dir.glob("level_*") if p.is_dir()]
                if not level_dirs:
                    level_dirs = [seed_dir]
                for level_dir in level_dirs:
                    level_name = (
                        level_dir.name.replace("level_", "", 1)
                        if level_dir is not seed_dir
                        else "base"
                    )
                    eval_path = level_dir / f"eval_{variant}_{phase}.json"
                    if not eval_path.exists() and phase == phase_list[0]:
                        legacy = level_dir / f"eval_{variant}.json"
                        if legacy.exists():
                            eval_path = legacy
                    if not eval_path.exists():
                        continue
                    eval_tasks = _load_eval(eval_path)
                    for task_name, entries in eval_tasks.items():
                        series = phase_tasks.setdefault(task_name, [])
                        for entry in entries:
                            item = dict(entry)
                            item.setdefault("constraint_level", level_name)
                            series.append(item)
            if phase_tasks:
                phase_map[phase] = phase_tasks
        result[variant] = phase_map
    return result


def _collect_intrinsic(log_root: Path, variant: str) -> Dict[str, Dict[str, float]]:
    import json as _json

    keys = (
        "delta_reach",
        "delta_affordances",
        "influence_proxy",
        "info_gain",
        "synergy_raw",
        "synergy_smoothed",
        "synergy_reward",
        "rho_raw",
        "rho_ema",
        "rho_derivative",
        "rho_click",
        "rho_cusum",
        "rho_click_count",
        "rho_click_pending",
        "top_singular",
        "top_singular_dir_reach",
        "top_singular_dir_afford",
        "top_singular_dir_di",
        "top_singular_dir_info",
        "click_direction_reach",
        "click_direction_afford",
        "click_direction_di",
        "click_direction_info",
        "di_mean",
        "di_ci_low",
        "di_ci_high",
        "di_lomo_mean_reach",
        "di_lomo_ci_low_reach",
        "di_lomo_ci_high_reach",
        "di_lomo_mean_afford",
        "di_lomo_ci_low_afford",
        "di_lomo_ci_high_afford",
        "di_lomo_mean_info",
        "di_lomo_ci_low_info",
        "di_lomo_ci_high_info",
        "phase_marker",
        "total_reward",
        "intrinsic_time",
    )

    summary: Dict[str, Dict[str, float]] = {}
    for seed_dir in sorted(log_root.glob("seed_*")):
        level_dirs = [p for p in seed_dir.glob("level_*") if p.is_dir()]
        if not level_dirs:
            level_dirs = [seed_dir]
        for level_dir in level_dirs:
            metrics_path = level_dir / f"metrics_{variant}.jsonl"
            if not metrics_path.exists():
                continue
            records = [_json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
            if not records:
                continue
            metrics_summary: Dict[str, Dict[str, float]] = {}
            for key in keys:
                values = [float(rec.get(key, 0.0)) for rec in records]
                if not values:
                    continue
                metrics_summary[key] = {
                    "mean": float(mean(values)),
                    "std": float(pstdev(values)) if len(values) > 1 else 0.0,
                    "min": float(min(values)),
                    "max": float(max(values)),
                    "last": float(values[-1]),
                    "num_points": len(values),
                }
            level_name = level_dir.name.replace("level_", "", 1) if level_dir is not seed_dir else "base"
            key_name = f"{seed_dir.name}/{level_dir.name}" if level_dir is not seed_dir else seed_dir.name
            summary[key_name] = metrics_summary
    return summary


@app.command()
def main(
    log_dir: Path = typer.Option(Path("logs/ofl_fair_xs"), help="Directory with per-seed logs."),
    output_path: Path = typer.Option(Path("reports/generated/ofl_fair_xs_results.json"), help="Where to save the aggregated report."),
    variants: List[str] = typer.Option(
        [
            "ofl",
            "iofl",
            "ofl_no_afford",
            "ofl_reach_only",
            "ofl_no_di",
            "coverage_count",
            "coverage_ose",
            "coverage_knn",
            "entropy",
            "icm",
            "rnd",
            "go_explore",
            "sparse",
        ],
        help="Variants to aggregate.",
    ),
    phases: List[str] = typer.Option(["pretrain", "finetune"], help="Phases to aggregate (match eval filenames)."),
) -> None:
    metrics = [
        "success_rate",
        "avg_reward",
        "avg_steps",
        "avg_reach",
        "avg_reachable",
        "avg_relative_delta",
        "avg_afford",
        "avg_influence",
        "avg_synergy",
        "avg_synergy_reward",
        "avg_rho_raw",
        "avg_rho_ema",
        "avg_rho_derivative",
        "avg_rho_click_rate",
        "avg_rho_click_pending",
        "avg_top_singular",
        "avg_top_singular_dir_reach",
        "avg_top_singular_dir_afford",
        "avg_top_singular_dir_di",
        "avg_top_singular_dir_info",
        "avg_click_dir_reach",
        "avg_click_dir_afford",
        "avg_click_dir_di",
        "avg_click_dir_info",
        "avg_di_mean",
        "avg_di_ci_low",
        "avg_di_ci_high",
        "avg_di_lomo_reach",
        "avg_di_lomo_afford",
        "avg_di_lomo_info",
        "avg_intrinsic_time",
    ]

    collected = _collect_variants(log_dir, variants, phases)

    report: Dict[str, object] = {
        "log_dir": str(log_dir),
        "variants": {},
        "bootstrap_replicates": 2000,
        "metrics": metrics,
        "phases": phases,
    }

    level_names = sorted({
        level_dir.name.replace("level_", "", 1)
        for seed_dir in log_dir.glob("seed_*")
        for level_dir in seed_dir.glob("level_*")
        if level_dir.is_dir()
    })
    if level_names:
        report["constraint_levels"] = level_names

    for variant, phase_entries in collected.items():
        variant_summary: Dict[str, object] = {"phases": {}}
        for phase, task_entries in phase_entries.items():
            phase_summary: Dict[str, object] = {}
            for task_name, entries in task_entries.items():
                phase_summary[task_name] = _aggregate_task(entries, metrics)
            variant_summary["phases"][phase] = phase_summary
        report["variants"][variant] = variant_summary

    intrinsic_logs: Dict[str, Dict[str, Dict[str, float]]] = {}
    for variant in variants:
        variant_intrinsic = _collect_intrinsic(log_dir, variant)
        if variant_intrinsic:
            intrinsic_logs[variant] = variant_intrinsic
    if intrinsic_logs:
        report["intrinsic_logs"] = intrinsic_logs

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
    typer.echo(f"Saved aggregated results to {output_path}")


if __name__ == "__main__":  # pragma: no cover
    app()
