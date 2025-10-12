"""Count-based intrinsic reward for coverage-only baseline."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict

import gymnasium as gym

from ofl_gridworld.utils import observation_to_key


class CountBasedRewardWrapper(gym.Wrapper):
    """Adds a simple hash-count exploration bonus."""

    def __init__(self, env: gym.Env, scale: float = 0.01) -> None:
        super().__init__(env)
        self.scale = scale
        self.counts: Dict[bytes, int] = defaultdict(int)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        key = observation_to_key(obs)
        self.counts[key] += 1
        info.setdefault("coverage", {})
        info["coverage"]["count"] = self.counts[key]
        info["coverage"]["bonus"] = self._bonus(self.counts[key])
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        key = observation_to_key(obs)
        self.counts[key] += 1
        bonus = self._bonus(self.counts[key])
        total_reward = reward + bonus
        info.setdefault("coverage", {})
        info["coverage"]["count"] = self.counts[key]
        info["coverage"]["bonus"] = bonus
        info["coverage"]["total_reward"] = total_reward
        return obs, total_reward, terminated, truncated, info

    def _bonus(self, count: int) -> float:
        return self.scale / math.sqrt(max(count, 1))


__all__ = ["CountBasedRewardWrapper"]
