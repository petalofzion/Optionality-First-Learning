"""Evaluation entry point for zero-shot tests."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

import gymnasium as gym
import typer
from omegaconf import OmegaConf
from rich.console import Console
from stable_baselines3 import PPO

from ofl_gridworld.envs import (
    MiniGridAffordanceWrapper,
    MiniGridObsWrapper,
    OptionalityLoggingWrapper,
    ReachabilityTrackingWrapper,
    register_env,
    register_minigrid_envs,
)
from ofl_gridworld.intrinsic.ofl_reward import (
    OptionalityEvalWrapper,
    OptionalityRewardComposer,
    OptionalityRewardConfig,
)

console = Console()
app = typer.Typer(add_completion=False, no_args_is_help=True)


def _load_config(config_path: Path) -> Dict[str, Any]:
    return OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)  # type: ignore[return-value]


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged


def _make_env(
    task_cfg: Dict[str, Any],
    reach_horizon: int,
    seed: int,
    *,
    intrinsic_defaults: Dict[str, Any],
    variant_cfg: Dict[str, Any],
):
    env_id = task_cfg.get("id")
    env_kwargs = task_cfg.get("kwargs", {})

    if env_id.startswith("MiniGrid"):
        register_minigrid_envs()
    else:
        register_env()

    env = gym.make(env_id, **env_kwargs)
    env.reset(seed=seed)

    if env_id.startswith("MiniGrid"):
        env = MiniGridObsWrapper(env)
        env = MiniGridAffordanceWrapper(env)

    env = ReachabilityTrackingWrapper(env, horizon=reach_horizon)
    env = OptionalityLoggingWrapper(env)

    variant_type = variant_cfg.get("type", "ofl").lower()
    if variant_type in {"ofl", "coverage_ose"}:
        merged_cfg = _merge_dict(intrinsic_defaults, variant_cfg.get("intrinsic", {}))
        composer = OptionalityRewardComposer.from_env(
            env,
            OptionalityRewardConfig(**merged_cfg),
        )
        env = OptionalityEvalWrapper(env, composer)

    env.action_space.seed(seed)
    env.reset(seed=seed)
    return env


@app.command()
def main(
    model_path: Path = typer.Argument(..., help="Path to the trained policy zip."),
    config_path: Path = typer.Option(Path("configs/ofl_fair_xs.yaml"), help="Experiment config."),
    variant: str = typer.Option("ofl", help="Variant key defined in config."),
    phase: str = typer.Option("pretrain", help="Model phase identifier (e.g. pretrain, finetune)."),
    output_file: Optional[Path] = typer.Option(None, help="Path to save JSON results."),
) -> None:
    """Evaluate a trained policy on configured zero-shot tasks."""

    variant = variant.lower()
    phase = phase.lower()
    register_env()
    register_minigrid_envs()

    model = PPO.load(model_path)
    constraint_level = None
    for parent in model_path.parents:
        name = parent.name
        if name.startswith("level_"):
            constraint_level = name.replace("level_", "", 1)
            break
    raw_cfg = _load_config(config_path)
    intrinsic_defaults = raw_cfg.get("intrinsic_defaults", raw_cfg.get("intrinsic", {}))
    variants_cfg: Dict[str, Dict[str, Any]] = raw_cfg.get("variants", {})
    if variant not in variants_cfg:
        raise typer.BadParameter(f"Variant '{variant}' not defined in config")
    variant_cfg = variants_cfg[variant]
    reach_horizon = int(intrinsic_defaults.get("reachability_horizon", 6))
    seeds = raw_cfg.get("seeds", [0])
    zero_shot_cfg = raw_cfg.get("zero_shot", {})
    tasks: List[Dict[str, Any]] = zero_shot_cfg.get("tasks", [])

    all_results: Dict[str, Any] = {
        "variant": variant,
        "model": str(model_path),
        "config": str(config_path),
        "phase": phase,
        "constraint_level": constraint_level,
        "tasks": {},
    }

    for task in tasks:
        task_name = task.get("name", task.get("id"))
        episodes = int(task.get("episodes", 5))
        task_results = []
        console.rule(f"[bold green]Task {task_name}")

        for seed in seeds:
            env = _make_env(
                task,
                reach_horizon,
                seed,
                intrinsic_defaults=intrinsic_defaults,
                variant_cfg=variant_cfg,
            )
            successes = 0
            rewards = []
            steps_list = []
            reach_sizes = []
            afford_totals = []
            influence_vals = []
            reachable_sizes = []
            relative_deltas = []
            intrinsic_times = []
            synergy_vals = []
            synergy_reward_vals = []
            rho_raw_vals = []
            rho_ema_vals = []
            rho_deriv_vals = []
            rho_click_vals = []
            top_singular_vals = []
            di_mean_vals = []
            di_ci_low_vals = []
            di_ci_high_vals = []
            di_lomo_reach_vals = []
            di_lomo_afford_vals = []
            di_lomo_info_vals = []
            rho_click_pending_vals = []
            top_dir_reach_vals = []
            top_dir_afford_vals = []
            top_dir_di_vals = []
            top_dir_info_vals = []
            click_dir_reach_vals = []
            click_dir_afford_vals = []
            click_dir_di_vals = []
            click_dir_info_vals = []

            for episode in range(episodes):
                obs, _ = env.reset()
                done = False
                total_reward = 0.0
                steps = 0
                success = False

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    steps += 1
                    done = terminated or truncated
                    if terminated:
                        success = True

                    reach = info.get("reachability", {})
                    if reach:
                        reach_sizes.append(reach.get("size", 0))
                        reachable_sizes.append(reach.get("reachable", 0))
                        relative_deltas.append(reach.get("relative_delta", 0))
                    afford = info.get("affordances", {})
                    if afford:
                        afford_totals.append(afford.get("total", 0))
                    ofl = info.get("ofl", {})
                    if ofl:
                        influence_vals.append(ofl.get("influence_proxy", 0.0))
                        synergy_vals.append(ofl.get("synergy_smoothed", 0.0))
                        synergy_reward_vals.append(ofl.get("synergy_reward", 0.0))
                        rho_raw_vals.append(ofl.get("rho_raw", 0.0))
                        rho_ema_vals.append(ofl.get("rho_ema", 0.0))
                        rho_deriv_vals.append(ofl.get("rho_derivative", 0.0))
                        rho_click_vals.append(ofl.get("rho_click", 0.0))
                        top_singular_vals.append(ofl.get("top_singular", 0.0))
                        di_mean_vals.append(ofl.get("di_mean", 0.0))
                        di_ci_low_vals.append(ofl.get("di_ci_low", 0.0))
                        di_ci_high_vals.append(ofl.get("di_ci_high", 0.0))
                        di_lomo_reach_vals.append(ofl.get("di_lomo_mean_reach", 0.0))
                        di_lomo_afford_vals.append(ofl.get("di_lomo_mean_afford", 0.0))
                        di_lomo_info_vals.append(ofl.get("di_lomo_mean_info", 0.0))
                        rho_click_pending_vals.append(ofl.get("rho_click_pending", 0.0))
                        top_dir_reach_vals.append(ofl.get("top_singular_dir_reach", 0.0))
                        top_dir_afford_vals.append(ofl.get("top_singular_dir_afford", 0.0))
                        top_dir_di_vals.append(ofl.get("top_singular_dir_di", 0.0))
                        top_dir_info_vals.append(ofl.get("top_singular_dir_info", 0.0))
                        click_dir_reach_vals.append(ofl.get("click_direction_reach", 0.0))
                        click_dir_afford_vals.append(ofl.get("click_direction_afford", 0.0))
                        click_dir_di_vals.append(ofl.get("click_direction_di", 0.0))
                        click_dir_info_vals.append(ofl.get("click_direction_info", 0.0))
                    timing = info.get("timing", {})
                    if "intrinsic" in timing:
                        intrinsic_times.append(float(timing.get("intrinsic", 0.0)))

                rewards.append(total_reward)
                steps_list.append(steps)
                if success:
                    successes += 1

            success_rate = successes / episodes if episodes else 0.0
            avg_reward = mean(rewards) if rewards else 0.0
            avg_steps = mean(steps_list) if steps_list else 0.0
            avg_reach = mean(reach_sizes) if reach_sizes else 0.0
            avg_reachable = mean(reachable_sizes) if reachable_sizes else 0.0
            avg_relative_delta = mean(relative_deltas) if relative_deltas else 0.0
            avg_afford = mean(afford_totals) if afford_totals else 0.0
            avg_influence = mean(influence_vals) if influence_vals else 0.0
            avg_synergy = mean(synergy_vals) if synergy_vals else 0.0
            avg_synergy_reward = mean(synergy_reward_vals) if synergy_reward_vals else 0.0
            avg_intrinsic_time = mean(intrinsic_times) if intrinsic_times else 0.0
            avg_rho_raw = mean(rho_raw_vals) if rho_raw_vals else 0.0
            avg_rho_ema = mean(rho_ema_vals) if rho_ema_vals else 0.0
            avg_rho_deriv = mean(rho_deriv_vals) if rho_deriv_vals else 0.0
            avg_rho_click_rate = mean(rho_click_vals) if rho_click_vals else 0.0
            avg_top_singular = mean(top_singular_vals) if top_singular_vals else 0.0
            avg_di_mean = mean(di_mean_vals) if di_mean_vals else 0.0
            avg_di_ci_low = mean(di_ci_low_vals) if di_ci_low_vals else 0.0
            avg_di_ci_high = mean(di_ci_high_vals) if di_ci_high_vals else 0.0
            avg_di_lomo_reach = mean(di_lomo_reach_vals) if di_lomo_reach_vals else 0.0
            avg_di_lomo_afford = mean(di_lomo_afford_vals) if di_lomo_afford_vals else 0.0
            avg_di_lomo_info = mean(di_lomo_info_vals) if di_lomo_info_vals else 0.0
            avg_rho_click_pending = mean(rho_click_pending_vals) if rho_click_pending_vals else 0.0
            avg_top_dir_reach = mean(top_dir_reach_vals) if top_dir_reach_vals else 0.0
            avg_top_dir_afford = mean(top_dir_afford_vals) if top_dir_afford_vals else 0.0
            avg_top_dir_di = mean(top_dir_di_vals) if top_dir_di_vals else 0.0
            avg_top_dir_info = mean(top_dir_info_vals) if top_dir_info_vals else 0.0
            avg_click_dir_reach = mean(click_dir_reach_vals) if click_dir_reach_vals else 0.0
            avg_click_dir_afford = mean(click_dir_afford_vals) if click_dir_afford_vals else 0.0
            avg_click_dir_di = mean(click_dir_di_vals) if click_dir_di_vals else 0.0
            avg_click_dir_info = mean(click_dir_info_vals) if click_dir_info_vals else 0.0

            console.log(
                f"seed={seed} lvl={constraint_level or 'base'} success_rate={success_rate:.2f} avg_reward={avg_reward:.2f} "
                f"avg_steps={avg_steps:.1f} reach={avg_reach:.1f} reachable={avg_reachable:.1f} "
                f"rel_d={avg_relative_delta:.1f} afford={avg_afford:.1f} "
                f"influence={avg_influence:.4f} synergy={avg_synergy:.4f} "
                f"rho={avg_rho_ema:.4f} top_sig={avg_top_singular:.4f} di={avg_di_mean:.4f} "
                f"itime={avg_intrinsic_time:.6f}"
            )

            task_results.append(
                {
                    "seed": seed,
                    "episodes": episodes,
                    "constraint_level": constraint_level,
                    "success_rate": success_rate,
                    "avg_reward": avg_reward,
                    "avg_steps": avg_steps,
                    "avg_reach": avg_reach,
                    "avg_reachable": avg_reachable,
                    "avg_relative_delta": avg_relative_delta,
                    "avg_afford": avg_afford,
                    "avg_influence": avg_influence,
                    "avg_synergy": avg_synergy,
                    "avg_synergy_reward": avg_synergy_reward,
                    "avg_rho_raw": avg_rho_raw,
                    "avg_rho_ema": avg_rho_ema,
                    "avg_rho_derivative": avg_rho_deriv,
                    "avg_rho_click_rate": avg_rho_click_rate,
                    "avg_top_singular": avg_top_singular,
                    "avg_di_mean": avg_di_mean,
                    "avg_di_ci_low": avg_di_ci_low,
                    "avg_di_ci_high": avg_di_ci_high,
                    "avg_di_lomo_reach": avg_di_lomo_reach,
                    "avg_di_lomo_afford": avg_di_lomo_afford,
                    "avg_di_lomo_info": avg_di_lomo_info,
                    "avg_rho_click_pending": avg_rho_click_pending,
                    "avg_top_singular_dir_reach": avg_top_dir_reach,
                    "avg_top_singular_dir_afford": avg_top_dir_afford,
                    "avg_top_singular_dir_di": avg_top_dir_di,
                    "avg_top_singular_dir_info": avg_top_dir_info,
                    "avg_click_dir_reach": avg_click_dir_reach,
                    "avg_click_dir_afford": avg_click_dir_afford,
                    "avg_click_dir_di": avg_click_dir_di,
                    "avg_click_dir_info": avg_click_dir_info,
                    "avg_intrinsic_time": avg_intrinsic_time,
                }
            )
            env.close()

        all_results["tasks"][task_name] = task_results

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(all_results, indent=2))
        console.log(f"Saved evaluation metrics to {output_file}")
    else:
        auto_path = model_path.with_name(f"eval_{variant}_{phase}.json")
        auto_path.write_text(json.dumps(all_results, indent=2))
        console.log(f"Saved evaluation metrics to {auto_path}")


if __name__ == "__main__":  # pragma: no cover
    app()
