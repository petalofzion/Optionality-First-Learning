"""Latent k-NN exploration bonus for coverage baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import gymnasium as gym

from ofl_gridworld.utils import flatten_observation


@dataclass
class LatentKNNConfig:
    obs_dim: int
    latent_dim: int = 64
    k: int = 6
    scale: float = 0.1
    eps: float = 1e-6
    seed: Optional[int] = None


class LatentKNNWrapper(gym.Wrapper):
    """Compute a simple state-entropy proxy via latent k-nearest neighbours."""

    def __init__(self, env: gym.Env, config: LatentKNNConfig) -> None:
        super().__init__(env)
        self.config = config
        rng = np.random.default_rng(config.seed)
        self.projection = rng.standard_normal((config.latent_dim, config.obs_dim)).astype(np.float32)
        self.embeddings: list[np.ndarray] = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        embedding = self._embed(obs)
        self.embeddings = [embedding]
        info.setdefault("coverage", {})
        info["coverage"]["bonus"] = float(self.config.scale)
        info["coverage"]["total_reward"] = float(self.config.scale)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        embedding = self._embed(obs)
        bonus = self._bonus(embedding)
        self.embeddings.append(embedding)
        total_reward = reward + bonus
        info.setdefault("coverage", {})
        info["coverage"]["bonus"] = float(bonus)
        info["coverage"]["total_reward"] = float(total_reward)
        return obs, total_reward, terminated, truncated, info

    def _embed(self, obs) -> np.ndarray:
        obs_vec = flatten_observation(obs)
        return (self.projection @ obs_vec).astype(np.float32)

    def _bonus(self, embedding: np.ndarray) -> float:
        if len(self.embeddings) <= self.config.k:
            return float(self.config.scale)
        embed_matrix = np.stack(self.embeddings, axis=0)
        diffs = embed_matrix - embedding
        dists = np.linalg.norm(diffs, axis=1)
        k = min(self.config.k, len(dists))
        knn = np.partition(dists, k - 1)[:k]
        mean_dist = float(np.mean(knn))
        score = self.config.scale / np.sqrt(mean_dist + self.config.eps)
        return float(score)


__all__ = ["LatentKNNWrapper", "LatentKNNConfig"]
