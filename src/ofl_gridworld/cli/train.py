"""Training entry point for OFL experiments."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import gymnasium as gym
import typer
from omegaconf import OmegaConf
from rich.console import Console
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv

from ofl_gridworld.envs import (
    MiniGridAffordanceWrapper,
    MiniGridObsWrapper,
    GoExploreWrapper,
    OptionalityLoggingWrapper,
    ReachabilityTrackingWrapper,
    register_env,
    register_minigrid_envs,
)
from ofl_gridworld.intrinsic import (
    CountBasedRewardWrapper,
    EntropyBonusConfig,
    ICMConfig,
    ICMIntrinsicWrapper,
    LatentEntropyWrapper,
    LatentKNNConfig,
    LatentKNNWrapper,
    OptionalityRewardComposer,
    OptionalityRewardConfig,
    OptionalityRewardWrapper,
    RNDConfig,
    RNDIntrinsicWrapper,
)
from ofl_gridworld.utils import flatten_observation

console = Console()
app = typer.Typer(add_completion=False, no_args_is_help=True)


class PhaseScheduleCallback(BaseCallback):
    """Respond to coordination clicks with synergy/entropy scheduling."""

    def __init__(
        self,
        training_env: DummyVecEnv,
        schedule_cfg: Dict[str, Any],
        base_synergy_weight: float,
        base_ent_coef: float,
        synergy_enabled: bool,
    ) -> None:
        super().__init__()
        self._training_env = training_env
        self.base_synergy_weight = float(base_synergy_weight)
        self.base_ent_coef = float(base_ent_coef)
        self.synergy_enabled = bool(synergy_enabled and base_synergy_weight > 0.0)
        self.enabled = bool(schedule_cfg.get("enabled", True))
        self.freeze_steps = int(schedule_cfg.get("freeze_steps", 5000))
        self.entropy_boost_scale = float(schedule_cfg.get("entropy_boost_scale", 1.5))
        self.entropy_boost_steps = int(schedule_cfg.get("entropy_boost_steps", 2000))
        self.min_click_interval = int(schedule_cfg.get("min_click_interval", 3000))
        self.backoff_steps = int(schedule_cfg.get("backoff_steps", 4000))
        self.backoff_scale = float(schedule_cfg.get("backoff_scale", 0.5))
        self.freeze_until = 0
        self.backoff_until = 0
        self.entropy_restore_step = -1
        self.current_synergy_weight = self.base_synergy_weight
        self.click_counter = 0.0
        self.last_click_step = -np.inf

    def _on_training_start(self) -> None:
        if not self.enabled:
            return
        if self.synergy_enabled:
            self._set_synergy_weight(self.base_synergy_weight)
        if self.entropy_boost_scale != 1.0:
            self.model.ent_coef = self.base_ent_coef

    def _on_step(self) -> bool:
        if not self.enabled:
            return True
        infos = self.locals.get("infos", []) or []
        current_step = self.num_timesteps
        for info in infos:
            ofl = info.get("ofl") or {}
            marker = float(ofl.get("phase_marker", 0.0))
            if marker > self.click_counter:
                self._handle_click(current_step, marker)
        self._update_synergy_weight(current_step)
        if self.entropy_restore_step != -1 and current_step >= self.entropy_restore_step:
            self.model.ent_coef = self.base_ent_coef
            self.entropy_restore_step = -1
        return True

    def _handle_click(self, step: int, marker: float) -> None:
        delta = step - self.last_click_step if np.isfinite(self.last_click_step) else np.inf
        self.last_click_step = step
        self.click_counter = marker
        if self.synergy_enabled:
            self.freeze_until = max(self.freeze_until, step + self.freeze_steps)
            if delta < self.min_click_interval:
                self.backoff_until = max(self.backoff_until, step + self.backoff_steps)
            else:
                self.backoff_until = max(self.backoff_until, step)
            self._set_synergy_weight(0.0)
        if self.entropy_boost_scale > 1.0:
            self.model.ent_coef = self.base_ent_coef * self.entropy_boost_scale
            self.entropy_restore_step = step + self.entropy_boost_steps

    def _update_synergy_weight(self, step: int) -> None:
        if not self.synergy_enabled:
            return
        target = self.base_synergy_weight
        if step < self.freeze_until:
            target = 0.0
        elif self.backoff_until > step:
            target = self.base_synergy_weight * self.backoff_scale
        if abs(target - self.current_synergy_weight) > 1e-9:
            self._set_synergy_weight(target)

    def _set_synergy_weight(self, weight: float) -> None:
        self.current_synergy_weight = float(weight)
        if self._training_env is not None:
            self._training_env.env_method("set_synergy_weight", float(weight))


class IntrinsicLoggingCallback(BaseCallback):
    """Print OFL diagnostics at a fixed interval."""

    def __init__(
        self,
        log_interval: int = 2000,
        log_path: Optional[Path] = None,
        info_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.log_interval = log_interval
        self.log_path = log_path
        self.info_key = info_key

    def _on_step(self) -> bool:  # noqa: D401
        if self.log_interval <= 0:
            return True
        if self.num_timesteps % self.log_interval != 0:
            return True
        infos = self.locals.get("infos", [])
        if not infos:
            return True
        last_info = infos[-1] or {}
        metrics = {}
        if self.info_key:
            metrics = last_info.get(self.info_key, {}) or {}

        if metrics and self.info_key == "ofl":
            console.log(
                f"step={self.num_timesteps} "
                f"reach={metrics.get('delta_reach')} "
                f"afford={metrics.get('delta_affordances')} "
                f"infl={metrics.get('influence_proxy', 0.0):.4f} "
                f"ig={metrics.get('info_gain', 0.0):.4f} "
                f"total={metrics.get('total_reward', 0.0):.4f}"
            )

        if self.log_path:
            record = {"step": int(self.num_timesteps)}
            record.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            timing = last_info.get("timing", {})
            if "intrinsic" in timing:
                record["intrinsic_time"] = float(timing.get("intrinsic", 0.0))
            if len(record) > 1:
                with self.log_path.open("a") as fh:
                    fh.write(json.dumps(record) + "\n")
        return True


def _load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)  # type: ignore[return-value]


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged


def _make_env_factory(
    config: Dict[str, Any],
    variant_name: str,
    variant_cfg: Dict[str, Any],
    intrinsic_defaults: Dict[str, Any],
    coverage_defaults: Dict[str, Any],
    knn_defaults: Dict[str, Any],
    seed: int,
    phase: str,
    level_overrides: Optional[Dict[str, Any]] = None,
    constraint_level: Optional[str] = None,
) -> Callable[[], gym.Env]:

    env_spec = dict(config.get("pretrain_env", {}))
    if phase == "pretrain" and level_overrides:
        env_spec = _merge_dict(env_spec, level_overrides)
    env_id = env_spec.get("id", "MiniGrid-DoorKey-5x5-v0")
    env_kwargs = dict(env_spec.get("kwargs", {}))
    reach_horizon = int(
        variant_cfg.get(
            "reachability_horizon",
            intrinsic_defaults.get("reachability_horizon", 6),
        )
    )
    go_explore_cfg = variant_cfg.get("go_explore", {})
    use_go_explore = bool(go_explore_cfg.get("enabled", False) and phase != "eval")
    variant_type = variant_cfg.get("type", "ofl").lower()

    def _init() -> gym.Env:
        if env_id.startswith("MiniGrid"):
            register_minigrid_envs()
        else:
            register_env()

        env = gym.make(env_id, **env_kwargs)

        if use_go_explore:
            env = GoExploreWrapper(
                env,
                archive_prob=float(go_explore_cfg.get("archive_prob", 0.25)),
                frontier_visits=int(go_explore_cfg.get("frontier_visits", 2)),
                mode=str(go_explore_cfg.get("mode", "policy")),
                return_budget=int(go_explore_cfg.get("return_budget", 200)),
                epsilon=float(go_explore_cfg.get("epsilon", 0.1)),
            )

        env.reset(seed=seed)

        if env_id.startswith("MiniGrid"):
            env = MiniGridAffordanceWrapper(env)
            env = MiniGridObsWrapper(env)

        env = ReachabilityTrackingWrapper(env, horizon=reach_horizon)
        env = OptionalityLoggingWrapper(env)

        if phase == "pretrain":
            obs_sample = None
            obs_dim = None
            action_dim = None

            def ensure_obs_dims() -> None:
                nonlocal obs_sample, obs_dim, action_dim
                if obs_sample is not None:
                    return
                sample, _ = env.reset(seed=seed)
                obs_sample = sample
                obs_dim = flatten_observation(sample).shape[0]
                if isinstance(env.action_space, gym.spaces.Discrete):
                    action_dim = env.action_space.n
                else:
                    action_dim = 0

            if variant_type == "ofl":
                merged_cfg = _merge_dict(intrinsic_defaults, variant_cfg.get("intrinsic", {}))
                composer = OptionalityRewardComposer.from_env(env, OptionalityRewardConfig(**merged_cfg))
                env = OptionalityRewardWrapper(env, composer)
            elif variant_type == "coverage_count":
                cfg = _merge_dict(coverage_defaults, variant_cfg.get("coverage", {}))
                env = CountBasedRewardWrapper(env, scale=float(cfg.get("scale", 0.01)))
            elif variant_type == "coverage_ose":
                merged_cfg = _merge_dict(intrinsic_defaults, variant_cfg.get("intrinsic", {}))
                composer = OptionalityRewardComposer.from_env(env, OptionalityRewardConfig(**merged_cfg))
                env = OptionalityRewardWrapper(env, composer)
            elif variant_type == "coverage_knn":
                ensure_obs_dims()
                knn_cfg = _merge_dict(knn_defaults, variant_cfg.get("knn", {}))
                config_obj = LatentKNNConfig(obs_dim=obs_dim, **knn_cfg)
                env = LatentKNNWrapper(env, config_obj)
            elif variant_type == "rnd":
                ensure_obs_dims()
                rnd_defaults = config.get("rnd_defaults", {})
                rnd_cfg = _merge_dict(rnd_defaults, variant_cfg.get("rnd", {}))
                rnd_config = RNDConfig(obs_dim=obs_dim, **rnd_cfg)
                env = RNDIntrinsicWrapper(env, rnd_config)
            elif variant_type == "icm":
                ensure_obs_dims()
                icm_defaults = config.get("icm_defaults", {})
                icm_cfg = _merge_dict(icm_defaults, variant_cfg.get("icm", {}))
                if not action_dim:
                    raise RuntimeError("ICM requires a discrete action space.")
                icm_config = ICMConfig(obs_dim=obs_dim, action_dim=int(action_dim), **icm_cfg)
                env = ICMIntrinsicWrapper(env, icm_config)
            elif variant_type == "entropy":
                ensure_obs_dims()
                entropy_defaults = config.get("entropy_defaults", {})
                entropy_cfg = _merge_dict(entropy_defaults, variant_cfg.get("entropy", {}))
                entropy_config = EntropyBonusConfig(obs_dim=obs_dim, **entropy_cfg)
                env = LatentEntropyWrapper(env, entropy_config)
            # sparse / other variants receive no intrinsic reward in pretrain

        if constraint_level is not None:
            setattr(env, "constraint_level", constraint_level)
        env.action_space.seed(seed)
        env.reset(seed=seed)
        return env

    return _init


@app.command()
def main(
    config_path: Path = typer.Option(Path("configs/ofl_fair_xs.yaml"), help="Path to YAML config."),
    output_dir: Optional[Path] = typer.Option(None, help="Override log/output directory."),
    variant: Optional[str] = typer.Option(None, help="Only train a specific variant (uses config key)."),
    override_learning_rate: Optional[float] = typer.Option(
        None,
        help="Override PPO learning rate for this run.",
    ),
    override_ent_coef: Optional[float] = typer.Option(
        None,
        help="Override PPO entropy coefficient for this run.",
    ),
) -> None:
    """Train OFL and baseline agents with phased budgets."""

    register_env()
    register_minigrid_envs()
    raw_cfg = _load_config(config_path)

    seeds = raw_cfg.get("seeds", [0])
    phases_cfg = raw_cfg.get("phases")
    if not phases_cfg:
        steps = int(raw_cfg.get("steps", 20000))
        phases_cfg = {"pretrain": {"steps": steps}}

    variants_cfg: Dict[str, Dict[str, Any]] = raw_cfg.get("variants", {"ofl": {"type": "ofl"}})
    if variant:
        variant = variant.lower()
        if variant not in variants_cfg:
            raise typer.BadParameter(f"Variant '{variant}' not defined in config")
        variants_cfg = {variant: variants_cfg[variant]}

    intrinsic_defaults = raw_cfg.get("intrinsic_defaults", raw_cfg.get("intrinsic", {}))
    coverage_defaults = raw_cfg.get("coverage_defaults", raw_cfg.get("coverage", {}))
    knn_defaults = raw_cfg.get("knn_defaults", raw_cfg.get("knn", {}))
    schedule_defaults = raw_cfg.get("schedule_defaults", {})

    raw_levels = raw_cfg.get("constraint_levels", [])
    constraint_levels = []
    if raw_levels:
        for idx, level in enumerate(raw_levels):
            constraint_levels.append(
                {
                    "name": level.get("name", f"level{idx}"),
                    "env_overrides": level.get("env_overrides", {}),
                    "schedule": level.get("schedule", {}),
                }
            )
    else:
        constraint_levels = [{"name": "base", "env_overrides": {}, "schedule": {}}]

    logging_cfg = raw_cfg.get("logging", {})
    log_interval = int(logging_cfg.get("log_interval", 2000))
    base_output = Path(logging_cfg.get("output_dir", "logs"))
    output_root = output_dir or base_output
    output_root.mkdir(parents=True, exist_ok=True)

    algo_cfg = dict(raw_cfg.get("agent", {}))
    if override_learning_rate is not None:
        algo_cfg["learning_rate"] = float(override_learning_rate)
    if override_ent_coef is not None:
        algo_cfg["ent_coef"] = float(override_ent_coef)

    info_key_map = {
        "ofl": "ofl",
        "ofl_no_afford": "ofl",
        "ofl_reach_only": "ofl",
        "ofl_no_di": "ofl",
        "iofl": "ofl",
        "coverage_ose": "ofl",
        "coverage_count": "coverage",
        "coverage_knn": "coverage",
        "rnd": "rnd",
        "icm": "icm",
        "entropy": "entropy",
    }


    for variant_name, variant_cfg in variants_cfg.items():
        console.rule(f"[bold magenta]Variant: {variant_name}")
        for seed in seeds:
            console.rule(f"[bold blue]Seed {seed}")
            for level_cfg in constraint_levels:
                level_name = level_cfg.get("name", "base")
                env_overrides = level_cfg.get("env_overrides", {})
                schedule_cfg_combined = dict(schedule_defaults)
                schedule_cfg_combined.update(level_cfg.get("schedule", {}))
                schedule_cfg_combined.update(variant_cfg.get("schedule", {}))

                run_dir = output_root / f"seed_{seed}" / f"level_{level_name}"
                run_dir.mkdir(parents=True, exist_ok=True)

                metrics_path = run_dir / f"metrics_{variant_name}.jsonl"
                callback = IntrinsicLoggingCallback(
                    log_interval=log_interval,
                    log_path=metrics_path,
                    info_key=info_key_map.get(variant_name),
                )
                timing_path = run_dir / f"timings_{variant_name}.jsonl"

                model = None
                total_trained = 0

                for phase_name, phase_cfg in phases_cfg.items():
                    phase_steps = int(phase_cfg.get("steps", 0))
                    if phase_steps <= 0:
                        continue

                    overrides = env_overrides if phase_name == "pretrain" else None
                    variant_env_overrides = variant_cfg.get("env_overrides", {}) if phase_name == "pretrain" else {}
                    if overrides and variant_env_overrides:
                        merged_overrides = dict(overrides)
                        merged_overrides.update(variant_env_overrides)
                    elif variant_env_overrides:
                        merged_overrides = variant_env_overrides
                    else:
                        merged_overrides = overrides

                    env_factory = _make_env_factory(
                        raw_cfg,
                        variant_name,
                        variant_cfg,
                        intrinsic_defaults,
                        coverage_defaults,
                        knn_defaults,
                        seed,
                        phase_name,
                        level_overrides=merged_overrides,
                        constraint_level=level_name,
                    )
                    vec_env = DummyVecEnv([env_factory])

                    if model is None:
                        model = PPO(
                            policy=algo_cfg.get("policy", "MlpPolicy"),
                            env=vec_env,
                            learning_rate=algo_cfg.get("learning_rate", 3e-4),
                            batch_size=algo_cfg.get("batch_size", 2048),
                            ent_coef=algo_cfg.get("ent_coef", 0.01),
                            vf_coef=algo_cfg.get("vf_coef", 0.5),
                            max_grad_norm=algo_cfg.get("max_grad_norm", 0.5),
                            seed=seed,
                            verbose=0,
                        )
                    else:
                        model.set_env(vec_env)

                    callbacks_list = []
                    if phase_name == "pretrain" and callback is not None:
                        callbacks_list.append(callback)

                    base_synergy_weight = 0.0
                    if phase_name == "pretrain" and schedule_cfg_combined.get("enabled", True):
                        try:
                            weights = vec_env.env_method("get_base_synergy_weight")
                            if weights:
                                base_synergy_weight = float(weights[0])
                        except Exception:
                            base_synergy_weight = 0.0

                    if phase_name == "pretrain" and schedule_cfg_combined.get("enabled", True):
                        schedule_callback = PhaseScheduleCallback(
                            training_env=vec_env,
                            schedule_cfg=schedule_cfg_combined,
                            base_synergy_weight=base_synergy_weight,
                            base_ent_coef=algo_cfg.get("ent_coef", 0.01),
                            synergy_enabled=base_synergy_weight > 0.0,
                        )
                        callbacks_list.append(schedule_callback)

                    if not callbacks_list:
                        callback_obj = None
                    elif len(callbacks_list) == 1:
                        callback_obj = callbacks_list[0]
                    else:
                        callback_obj = CallbackList(callbacks_list)

                    start_time = time.perf_counter()
                    model.learn(
                        total_timesteps=phase_steps,
                        callback=callback_obj,
                        reset_num_timesteps=(total_trained == 0),
                    )
                    wall_clock = time.perf_counter() - start_time
                    total_trained += phase_steps

                    save_path = run_dir / f"ppo_{variant_name}_{phase_name}.zip"
                    model.save(save_path)
                    console.log(f"Saved phase model to {save_path}")
                    with timing_path.open("a") as fh:
                        record = {
                            "variant": variant_name,
                            "seed": seed,
                            "phase": phase_name,
                            "constraint_level": level_name,
                            "steps": phase_steps,
                            "wall_clock_seconds": wall_clock,
                        }
                        fh.write(json.dumps(record) + "\n")

                    vec_env.close()

                if model is None:
                    console.log("No phases executed; skipping model save.")
                    continue

                final_path = run_dir / f"ppo_{variant_name}.zip"
                model.save(final_path)
                console.log(f"Saved final model to {final_path}")


if __name__ == "__main__":  # pragma: no cover
    app()
