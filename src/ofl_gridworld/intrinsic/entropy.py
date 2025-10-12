"""Latent state-entropy (RE3-style) intrinsic reward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn
import time

import gymnasium as gym

from ofl_gridworld.models.fhat import _select_device
from ofl_gridworld.utils import flatten_observation


class _RunningStat:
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
class EntropyBonusConfig:
    obs_dim: int
    latent_dim: int = 64
    encoder_hidden: int = 128
    learning_rate: float = 1e-3
    target_scale: float = 1.0
    clip_range: float = 5.0
    normalization_alpha: float = 0.01
    k: int = 5
    device: Optional[str] = "cpu"


class LatentEncoder(nn.Module):
    def __init__(self, config: EntropyBonusConfig) -> None:
        super().__init__()
        self.config = config
        self.device = _select_device(config.device)
        self.encoder = nn.Sequential(
            nn.Linear(config.obs_dim, config.encoder_hidden),
            nn.ReLU(),
            nn.Linear(config.encoder_hidden, config.latent_dim),
        ).to(self.device)

    def embed(self, obs_vec: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(obs_vec).float().to(self.device)
        return self.encoder(tensor)


class LatentEntropyWrapper(gym.Wrapper):
    """Adds latent-space kNN entropy bonus to reward."""

    def __init__(self, env: gym.Env, config: EntropyBonusConfig) -> None:
        super().__init__(env)
        self.encoder = LatentEncoder(config)
        self.normalizer = _RunningStat(alpha=config.normalization_alpha)
        self.target_scale = config.target_scale
        self.clip_range = config.clip_range
        self.k = config.k
        self.latents: list[np.ndarray] = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.latents.clear()
        info.setdefault("entropy", {"bonus": 0.0, "scaled": 0.0})
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_vec = flatten_observation(obs)
        start = time.perf_counter()
        with torch.no_grad():
            latent = self.encoder.embed(obs_vec)
        elapsed = time.perf_counter() - start
        latent_np = latent.cpu().numpy()
        self.latents.append(latent_np)
        max_size = max(512, self.k * 200)
        if len(self.latents) > max_size:
            del self.latents[: len(self.latents) - max_size]

        bonus = self._compute_bonus(latent_np)
        scaled_bonus = self.normalizer.normalize(bonus, self.target_scale, self.clip_range)
        total_reward = reward + scaled_bonus

        info.setdefault("entropy", {})
        info["entropy"].update({"bonus": bonus, "scaled": scaled_bonus, "time": elapsed})
        info.setdefault("timing", {})
        info["timing"].setdefault("intrinsic", 0.0)
        info["timing"]["intrinsic"] += elapsed
        return obs, total_reward, terminated, truncated, info

    def _compute_bonus(self, latent: np.ndarray) -> float:
        if len(self.latents) <= self.k:
            return 0.0
        dists = np.linalg.norm(np.array(self.latents[:-1]) - latent, axis=1)
        if dists.size < self.k:
            k = max(1, dists.size)
        else:
            k = self.k
        knn_dist = np.partition(dists, k - 1)[k - 1]
        return float(np.log(knn_dist + 1e-6))


__all__ = ["EntropyBonusConfig", "LatentEntropyWrapper"]
