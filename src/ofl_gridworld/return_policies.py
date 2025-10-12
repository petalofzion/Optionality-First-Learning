"""Goal-conditioned return policy utilities for Go-Explore."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import gymnasium as gym


class GoalConditionedPolicy:
    """Tabular Q-learning controller for goal-conditioned returns."""

    def __init__(
        self,
        action_space: gym.spaces.Discrete,
        *,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1,
    ) -> None:
        if not isinstance(action_space, gym.spaces.Discrete):
            raise TypeError("GoalConditionedPolicy requires a discrete action space.")
        self.action_space = action_space
        self.n_actions = action_space.n
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_values: Dict[Tuple[bytes, bytes], np.ndarray] = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float32)
        )
        self.rng = np.random.default_rng()

    def select_action(self, state_key: bytes, goal_key: bytes) -> int:
        q = self.q_values[(state_key, goal_key)]
        if self.rng.random() < self.epsilon or not np.any(q):
            return int(self.action_space.sample())
        return int(np.argmax(q))

    def update(
        self,
        state_key: bytes,
        goal_key: bytes,
        action: int,
        reward: float,
        next_state_key: bytes,
        done: bool,
    ) -> None:
        q = self.q_values[(state_key, goal_key)]
        next_q = self.q_values[(next_state_key, goal_key)]
        target = reward
        if not done:
            target += self.gamma * float(np.max(next_q))
        q[action] = (1 - self.alpha) * q[action] + self.alpha * target


__all__ = ["GoalConditionedPolicy"]
