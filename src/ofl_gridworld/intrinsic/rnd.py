"""Random Network Distillation intrinsic reward wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

import gymnasium as gym
import numpy as np
import time

from ofl_gridworld.models.fhat import _select_device
from ofl_gridworld.utils import flatten_observation


class _RunningStat:
    """Simple exponential moving statistics for normalization."""

    def __init__(self, alpha: float = 0.01) -> None:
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
        std = float(np.sqrt(max(self.var, 1e-6)))
        scaled = target_scale * (value / std if std > 0.0 else value)
        if clip > 0.0:
            scaled = float(np.clip(scaled, -clip, clip))
        return scaled


@dataclass
class RNDConfig:
    obs_dim: int
    hidden_dim: int = 128
    learning_rate: float = 5e-4
    target_scale: float = 1.0
    clip_range: float = 5.0
    normalization_alpha: float = 0.01
    device: Optional[str] = "cpu"


class RNDModel:
    """Random target / trainable predictor pair."""

    def __init__(self, config: RNDConfig) -> None:
        self.config = config
        self.device = _select_device(config.device)

        self.target = self._build_network().to(self.device)
        for param in self.target.parameters():
            param.requires_grad_(False)

        self.predictor = self._build_network().to(self.device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=config.learning_rate)
        self.loss_fn = nn.MSELoss()

    def _build_network(self) -> nn.Sequential:
        cfg = self.config
        return nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )

    def bonus(self, obs_vec: np.ndarray) -> float:
        tensor = torch.from_numpy(obs_vec).float().to(self.device)
        with torch.no_grad():
            target = self.target(tensor)
        pred = self.predictor(tensor)
        loss = self.loss_fn(pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().cpu().item())


class RNDIntrinsicWrapper(gym.Wrapper):
    """Adds a Random Network Distillation intrinsic reward."""

    def __init__(self, env: gym.Env, config: RNDConfig) -> None:
        super().__init__(env)
        self.model = RNDModel(config)
        self.normalizer = _RunningStat(alpha=config.normalization_alpha)
        self.target_scale = config.target_scale
        self.clip_range = config.clip_range

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info.setdefault("rnd", {"bonus": 0.0, "scaled": 0.0})
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_vec = flatten_observation(obs)
        start = time.perf_counter()
        raw_bonus = self.model.bonus(obs_vec)
        elapsed = time.perf_counter() - start
        scaled_bonus = self.normalizer.normalize(raw_bonus, self.target_scale, self.clip_range)
        total_reward = reward + scaled_bonus
        info.setdefault("rnd", {})
        info["rnd"].update({"bonus": raw_bonus, "scaled": scaled_bonus, "time": elapsed})
        info.setdefault("timing", {})
        info["timing"].setdefault("intrinsic", 0.0)
        info["timing"]["intrinsic"] += elapsed
        return obs, total_reward, terminated, truncated, info


__all__ = ["RNDConfig", "RNDIntrinsicWrapper"]
