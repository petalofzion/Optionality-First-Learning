"""Quick sanity check for reachability and affordance instrumentation."""

from __future__ import annotations

import random
from typing import Tuple

import gymnasium as gym

from ofl_gridworld.envs import (
    MiniGridAffordanceWrapper,
    MiniGridObsWrapper,
    OptionalityLoggingWrapper,
    ReachabilityTrackingWrapper,
    register_minigrid_envs,
)


def run_episode(steps: int = 200, seed: int | None = None) -> Tuple[int, int]:
    register_minigrid_envs()
    env = gym.make("MiniGrid-Optionarium-v0")
    env.reset(seed=seed)
    env = MiniGridObsWrapper(env)
    env = MiniGridAffordanceWrapper(env)
    env = ReachabilityTrackingWrapper(env, horizon=6)
    env = OptionalityLoggingWrapper(env)

    obs, info = env.reset(seed=seed)
    max_reach = info.get("reachability", {}).get("size", 0)
    afford_total = info.get("affordances", {}).get("total", 0)

    for _ in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        reach = info.get("reachability", {}).get("size", 0)
        max_reach = max(max_reach, reach)
        afford_total = max(afford_total, info.get("affordances", {}).get("total", 0))
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    return max_reach, afford_total


def main() -> None:
    max_reach, afford_total = run_episode()
    print({"max_reach": max_reach, "afford_total": afford_total})
    if max_reach <= 1:
        raise SystemExit("Reachability did not expand beyond the starting tile.")
    if afford_total <= 0:
        raise SystemExit("No affordance events detected; check MiniGrid wrappers.")


if __name__ == "__main__":
    main()
