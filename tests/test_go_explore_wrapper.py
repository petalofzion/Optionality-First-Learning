"""Unit tests for Go-Explore wrapper return modes and goal-conditioned policy."""

from __future__ import annotations

import numpy as np
import pytest
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding

from ofl_gridworld.envs.wrappers import GoExploreWrapper
from ofl_gridworld.return_policies import GoalConditionedPolicy


class DummyLineEnv(gym.Env):
    """Deterministic 1-D environment compatible with Go-Explore wrapper."""

    metadata = {}

    def __init__(self, length: int = 3, num_actions: int = 1) -> None:
        super().__init__()
        self.length = length
        self.num_actions = num_actions
        self.action_space = spaces.Discrete(num_actions)
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(low=0, high=length - 1, shape=(1,), dtype=np.int16),
                "direction": spaces.Box(low=0, high=3, shape=(1,), dtype=np.int16),
            }
        )
        self.position = 0
        self.agent_pos = (0, 0)
        self.agent_dir = 0
        self.step_count = 0

    def _get_obs(self):
        return {
            "image": np.array([self.position], dtype=np.int16),
            "direction": np.array([self.agent_dir], dtype=np.int16),
        }

    def reset(self, *, seed: int | None = None, options=None):  # type: ignore[override]
        if seed is not None or not hasattr(self, "np_random"):
            self.np_random, _ = seeding.np_random(seed)
        self.position = 0
        self.agent_pos = (self.position, 0)
        self.agent_dir = 0
        self.step_count = 0
        return self._get_obs(), {"inventory": {}, "events": []}

    def step(self, action: int):  # type: ignore[override]
        self.step_count += 1
        if action < 0 or action >= self.action_space.n:
            raise ValueError("Invalid action index")
        # In this dummy env any valid action advances the agent forward.
        if self.position < self.length - 1:
            self.position += 1
        self.agent_pos = (self.position, 0)
        obs = self._get_obs()
        terminated = self.position == self.length - 1
        truncated = self.step_count >= self.length * 2
        reward = 1.0 if terminated else 0.0
        info = {"inventory": {}, "events": []}
        return obs, reward, terminated, truncated, info

    def gen_obs(self):
        return self._get_obs()


def _extract_archive_actions(wrapper: GoExploreWrapper):
    return [entry.get("actions") for entry in wrapper.archive.values() if "actions" in entry]


def test_go_explore_replay_returns_to_frontier():
    env = DummyLineEnv(length=3, num_actions=1)
    wrapper = GoExploreWrapper(env, archive_prob=1.0, frontier_visits=1, mode="replay")

    wrapper.reset(seed=123)
    wrapper.step(0)

    actions_lists = [alist for alist in _extract_archive_actions(wrapper) if alist]
    assert actions_lists and actions_lists[0] == [0]

    obs, info = wrapper.reset(seed=123)
    assert info["go_explore"]["mode"] == "replay"
    assert info["go_explore"]["teleported"] is False
    assert int(obs["image"][0]) == 1


def test_go_explore_policy_returns_to_goal():
    env = DummyLineEnv(length=3, num_actions=1)
    wrapper = GoExploreWrapper(
        env,
        archive_prob=1.0,
        frontier_visits=1,
        mode="policy",
        return_budget=5,
        epsilon=0.0,
    )

    wrapper.reset(seed=99)
    wrapper.step(0)

    obs, info = wrapper.reset(seed=99)
    assert info["go_explore"]["mode"] == "policy"
    assert info["go_explore"]["return_success"] is True
    assert int(obs["image"][0]) == 1


def test_goal_conditioned_policy_updates_and_greedy_action():
    action_space = spaces.Discrete(2)
    policy = GoalConditionedPolicy(action_space, alpha=0.5, gamma=0.9, epsilon=0.0)
    state = b"s"
    goal = b"g"
    next_state = b"s1"

    policy.update(state, goal, 0, reward=1.0, next_state_key=next_state, done=False)
    assert policy.q_values[(state, goal)][0] == pytest.approx(0.5)

    policy.q_values[(next_state, goal)][0] = 2.0
    policy.update(state, goal, 0, reward=0.0, next_state_key=next_state, done=False)
    assert policy.q_values[(state, goal)][0] == pytest.approx(1.15)

    greedy_policy = GoalConditionedPolicy(action_space, alpha=0.5, gamma=0.9, epsilon=0.0)
    greedy_policy.q_values[(state, goal)][0] = 1.5
    greedy_policy.update(state, goal, 0, reward=0.5, next_state_key=next_state, done=True)
    assert greedy_policy.q_values[(state, goal)][0] == pytest.approx(1.0)

    policy.q_values[(state, goal)][0] = 2.0
    policy.q_values[(state, goal)][1] = 1.0
    policy.rng = np.random.default_rng(123)
    assert policy.select_action(state, goal) == 0

