"""Optionality-First Learning intrinsic reward composer."""

from __future__ import annotations


from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import math
import time

from ofl_gridworld.models.fhat import FHatConfig, FHatModel
from ofl_gridworld.utils import flatten_observation
from .coordination import CoordinationConfig, CoordinationMonitor


@dataclass
class OptionalityRewardConfig:
    reachability_weight: float = 1.0
    affordance_weight: float = 1.0
    influence_weight: float = 0.5
    info_gain_weight: float = 0.2
    reachability_horizon: int = 4
    counterfactual_samples: int = 4
    seed: Optional[int] = None
    normalize_components: bool = True
    normalization_alpha: float = 0.01
    target_scale: float = 1.0
    clip_range: float = 5.0
    synergy_weight: float = 0.0
    synergy_smoothing: float = 0.1
    synergy_clip: float = 3.0
    coordination_window: int = 512
    coordination_min_samples: int = 64
    coordination_ema_beta: float = 0.98
    coordination_slope_threshold: float = 0.002
    coordination_cusum_threshold: float = 0.05
    coordination_cusum_drift: float = 0.001
    coordination_cusum_mad_coeff: float = 0.1
    coordination_rho_threshold: float = 0.1
    coordination_persistence_steps: int = 128
    coordination_bootstrap_samples: int = 1000
    coordination_bootstrap_confidence: float = 0.95
    coordination_lomo_stride: int = 50


class OptionalityRewardComposer:
    """Compose the OFL intrinsic reward from proxy signals."""

    class _RunningStat:
        """Exponential moving statistics for normalization."""

        def __init__(self, alpha: float) -> None:
            self.alpha = alpha
            self.initialized = False
            self.mean = 0.0
            self.var = 1.0

        def normalize(self, value: float, target_scale: float, clip: float) -> float:
            if not self.initialized:
                self.mean = value
                self.var = max(value * value, 1.0)
                self.initialized = True
            else:
                delta = value - self.mean
                self.mean += self.alpha * delta
                self.var = (1.0 - self.alpha) * self.var + self.alpha * delta * delta
            std = math.sqrt(max(self.var, 1e-6))
            scaled = target_scale * (value / std)
            if clip > 0.0:
                scaled = max(min(scaled, clip), -clip)
            return scaled

    def __init__(
        self,
        config: OptionalityRewardConfig,
        action_space: spaces.Discrete,
        observation_example: Dict[str, np.ndarray],
    ) -> None:
        if not isinstance(action_space, spaces.Discrete):
            raise TypeError("OFL reward currently supports Discrete action spaces only.")
        self.config = config
        self.action_space = action_space
        self.rng = np.random.default_rng(config.seed)
        obs_dim = flatten_observation(observation_example).shape[0]
        self.fhat = FHatModel(
            FHatConfig(
                obs_dim=obs_dim,
                action_dim=action_space.n,
            )
        )
        self.metrics: Dict[str, float] = {}
        self.base_synergy_weight = config.synergy_weight
        self._synergy_weight = config.synergy_weight
        self._normalizers: Dict[str, OptionalityRewardComposer._RunningStat] = {
            "delta_reach": self._RunningStat(config.normalization_alpha),
            "delta_affordances": self._RunningStat(config.normalization_alpha),
            "influence_proxy": self._RunningStat(config.normalization_alpha),
            "info_gain": self._RunningStat(config.normalization_alpha),
        }
        self._synergy_avg = 0.0
        self._synergy_initialized = False
        self._coordination = CoordinationMonitor(
            CoordinationConfig(
                window_size=config.coordination_window,
                min_samples=config.coordination_min_samples,
                ema_beta=config.coordination_ema_beta,
                slope_threshold=config.coordination_slope_threshold,
                cusum_threshold=config.coordination_cusum_threshold,
                cusum_drift=config.coordination_cusum_drift,
                cusum_mad_coeff=config.coordination_cusum_mad_coeff,
                rho_threshold=config.coordination_rho_threshold,
                persistence_steps=config.coordination_persistence_steps,
                bootstrap_samples=config.coordination_bootstrap_samples,
                bootstrap_confidence=config.coordination_bootstrap_confidence,
                lomo_stride=config.coordination_lomo_stride,
            )
        )

    @classmethod
    def from_env(
        cls,
        env,
        config: OptionalityRewardConfig,
    ) -> "OptionalityRewardComposer":
        obs, _ = env.reset()
        return cls(config=config, action_space=env.action_space, observation_example=obs)

    def compute(
        self,
        obs: Dict[str, np.ndarray],
        action: int,
        next_obs: Dict[str, np.ndarray],
        info: Dict[str, object],
    ) -> Tuple[float, Dict[str, float]]:
        obs_vec = flatten_observation(obs)
        next_vec = flatten_observation(next_obs)
        loss_before, loss_after = self.fhat.update(obs_vec, int(action), next_vec)
        info_gain = max(loss_before - loss_after, 0.0)
        influence = self._estimate_influence(obs_vec, int(action))

        reachability = info.get("reachability", {})
        delta_reach = float(reachability.get("delta", 0))

        affordances = info.get("affordances", {})
        delta_afford = float(len(affordances.get("new", [])))

        components = {
            "delta_reach": delta_reach,
            "delta_affordances": delta_afford,
            "influence_proxy": influence,
            "info_gain": info_gain,
        }

        normalized_components: Dict[str, float] = {}
        for key, value in components.items():
            if self.config.normalize_components:
                norm = self._normalizers[key].normalize(value, self.config.target_scale, self.config.clip_range)
            else:
                norm = value
            normalized_components[key] = norm

        reward = (
            self.config.reachability_weight * normalized_components["delta_reach"]
            + self.config.affordance_weight * normalized_components["delta_affordances"]
            + self.config.influence_weight * normalized_components["influence_proxy"]
            + self.config.info_gain_weight * normalized_components["info_gain"]
        )

        smoothing = float(np.clip(self.config.synergy_smoothing, 0.0, 1.0))
        reach_stat = self._normalizers["delta_reach"]
        afford_stat = self._normalizers["delta_affordances"]
        reach_std = math.sqrt(max(reach_stat.var, 1e-6))
        afford_std = math.sqrt(max(afford_stat.var, 1e-6))
        reach_zero = (delta_reach - reach_stat.mean) / reach_std
        afford_zero = (delta_afford - afford_stat.mean) / afford_std
        synergy_raw = reach_zero * afford_zero
        if not self._synergy_initialized:
            self._synergy_avg = synergy_raw
            self._synergy_initialized = True
        else:
            self._synergy_avg = (1.0 - smoothing) * self._synergy_avg + smoothing * synergy_raw
        synergy_smoothed = self._synergy_avg
        clip = max(self.config.synergy_clip, 0.0)
        synergy_clipped = float(np.clip(synergy_smoothed, -clip, clip)) if clip > 0.0 else synergy_smoothed
        if self._synergy_weight != 0.0:
            synergy_reward = self._synergy_weight * synergy_clipped
            reward += synergy_reward
        else:
            synergy_reward = 0.0

        coordination_metrics = self._coordination.update(
            [delta_reach, delta_afford, influence, info_gain]
        )

        self.metrics = {
            "delta_reach": delta_reach,
            "delta_affordances": delta_afford,
            "influence_proxy": influence,
            "info_gain": info_gain,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "intrinsic_reward": reward,
            "delta_reach_norm": normalized_components["delta_reach"],
            "delta_affordances_norm": normalized_components["delta_affordances"],
            "influence_proxy_norm": normalized_components["influence_proxy"],
            "info_gain_norm": normalized_components["info_gain"],
            "synergy_raw": synergy_raw,
            "synergy_smoothed": synergy_smoothed,
            "synergy_clipped": synergy_clipped,
            "synergy_reward": synergy_reward,
            "phase_marker": 0.0,
        }
        self.metrics.update(coordination_metrics)
        if coordination_metrics.get("rho_click", 0.0) > 0.0:
            self.metrics["phase_marker"] = coordination_metrics.get("rho_click_count", 0.0)
        return reward, self.metrics

    def set_synergy_weight(self, weight: float) -> None:
        self._synergy_weight = float(weight)

    def get_synergy_weight(self) -> float:
        return float(self._synergy_weight)

    def reset_synergy_weight(self) -> None:
        self._synergy_weight = float(self.base_synergy_weight)

    def _estimate_influence(self, obs_vec: np.ndarray, action: int) -> float:
        samples = []
        actual_pred = self.fhat.predict(obs_vec, action)
        attempts = 0
        max_attempts = max(10, self.config.counterfactual_samples * 3)
        while len(samples) < self.config.counterfactual_samples and attempts < max_attempts:
            attempts += 1
            cf_action = self._sample_counterfactual(action)
            if cf_action == action:
                continue
            cf_pred = self.fhat.predict(obs_vec, cf_action)
            diff = actual_pred - cf_pred
            samples.append(float(np.mean(diff * diff)))
        if not samples:
            return 0.0
        return float(np.mean(samples))

    def _sample_counterfactual(self, action: int) -> int:
        return int(self.rng.integers(0, self.action_space.n))


class OptionalityRewardWrapper(gym.Wrapper):
    """Combine extrinsic and OFL intrinsic rewards inside the environment."""

    def __init__(self, env: gym.Env, composer: OptionalityRewardComposer) -> None:
        super().__init__(env)
        self.composer = composer
        self._last_obs: Optional[Dict[str, np.ndarray]] = None

    def set_synergy_weight(self, weight: float) -> None:
        self.composer.set_synergy_weight(weight)

    def get_synergy_weight(self) -> float:
        return self.composer.get_synergy_weight()

    def get_base_synergy_weight(self) -> float:
        return float(self.composer.base_synergy_weight)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        if self._last_obs is None:
            raise RuntimeError("Call reset() before stepping the OptionalityRewardWrapper.")
        next_obs, extr_reward, terminated, truncated, info = self.env.step(action)
        start = time.perf_counter()
        intrinsic_reward, metrics = self.composer.compute(self._last_obs, action, next_obs, info)
        elapsed = time.perf_counter() - start
        total_reward = extr_reward + intrinsic_reward
        metrics["extrinsic_reward"] = extr_reward
        metrics["total_reward"] = total_reward
        metrics["intrinsic_time"] = elapsed
        info.setdefault("ofl", metrics)
        info.setdefault("timing", {})
        info["timing"].setdefault("intrinsic", 0.0)
        info["timing"]["intrinsic"] += elapsed
        self._last_obs = next_obs
        return next_obs, total_reward, terminated, truncated, info


class OptionalityEvalWrapper(gym.Wrapper):
    """Log OFL proxy metrics without altering environment rewards."""

    def __init__(self, env: gym.Env, composer: OptionalityRewardComposer) -> None:
        super().__init__(env)
        self.composer = composer
        self._last_obs: Optional[Dict[str, np.ndarray]] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        if self._last_obs is None:
            raise RuntimeError("Call reset() before stepping the OptionalityEvalWrapper.")
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        start = time.perf_counter()
        intrinsic_reward, metrics = self.composer.compute(self._last_obs, action, next_obs, info)
        elapsed = time.perf_counter() - start
        metrics["intrinsic_reward"] = intrinsic_reward
        metrics["intrinsic_time"] = elapsed
        info.setdefault("ofl", metrics)
        info.setdefault("timing", {})
        info["timing"].setdefault("intrinsic", 0.0)
        info["timing"]["intrinsic"] += elapsed
        self._last_obs = next_obs
        return next_obs, reward, terminated, truncated, info


__all__ = [
    "OptionalityRewardComposer",
    "OptionalityRewardConfig",
    "OptionalityRewardWrapper",
    "OptionalityEvalWrapper",
]
