"""Wrappers that expose reachability and affordance signals."""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional, Set, Tuple

import gymnasium as gym
import numpy as np

from ofl_gridworld.utils import observation_to_key
from ofl_gridworld.return_policies import GoalConditionedPolicy


def _flatten_mapping(mapping: Dict[str, int]) -> Dict[str, int]:
    return {k: int(v) for k, v in mapping.items()}


class ReachabilityTrackingWrapper(gym.Wrapper):
    """Track reachable states with special handling for MiniGrid."""

    _NEIGHBOURS: Tuple[Tuple[int, int], ...] = (
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
    )

    def __init__(self, env: gym.Env, horizon: int = 4) -> None:
        super().__init__(env)
        self.horizon = horizon
        self._recent_delta = 0

        # Generic observation-graph bookkeeping (non-MiniGrid environments)
        self._graph: Dict[bytes, Set[bytes]] = {}
        self._known_states: Set[bytes] = set()
        self._prev_key: bytes | None = None

        # MiniGrid-specific bookkeeping
        self._minigrid_mode = self._detect_minigrid()
        self._mg_graph: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
        self._mg_known: Set[Tuple[int, int]] = set()
        self._mg_prev_pos: Optional[Tuple[int, int]] = None

    def _detect_minigrid(self) -> bool:
        base = self.env.unwrapped
        return hasattr(base, "grid") and hasattr(base, "agent_pos")

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._recent_delta = 0

        if "reachability" in info:
            self._recent_delta = int(info["reachability"].get("delta", 0))
            return obs, info

        if self._minigrid_mode:
            self._mg_graph: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
            self._mg_known: Set[Tuple[int, int]] = set()
            base_env = self.env.unwrapped
            start_pos = tuple(base_env.agent_pos)
            self._mg_prev_pos = start_pos
            self._mg_known.add(start_pos)
            info["reachability"] = {"size": 1, "delta": 0, "reachable": 1, "relative_delta": 0.0}
        else:
            self._graph.clear()
            self._known_states.clear()
            state_key = self._obs_to_key(obs)
            self._prev_key = state_key
            self._known_states.add(state_key)
            info["reachability"] = {"size": 1, "delta": 0, "reachable": 1, "relative_delta": 0.0}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if "reachability" in info:
            self._recent_delta = int(info["reachability"].get("delta", 0))
            return obs, reward, terminated, truncated, info

        if self._minigrid_mode:
            delta = self._update_minigrid_reachability()
            self._recent_delta = delta
            reach_size = len(self._mg_known)
            info["reachability"] = {
                "size": reach_size,
                "delta": delta,
                "reachable": reach_size,
                "relative_delta": float(delta) / max(reach_size, 1),
            }
            return obs, reward, terminated, truncated, info

        new_key = self._obs_to_key(obs)
        if self._prev_key is not None:
            self._graph.setdefault(self._prev_key, set()).add(new_key)
        delta = self._bfs_delta(self._prev_key or new_key)
        self._recent_delta = delta
        self._prev_key = new_key
        reach_size = len(self._known_states)
        info["reachability"] = {
            "size": reach_size,
            "delta": delta,
            "reachable": reach_size,
            "relative_delta": float(delta) / max(reach_size, 1),
        }
        return obs, reward, terminated, truncated, info

    # --- MiniGrid helpers -------------------------------------------------

    def _update_minigrid_reachability(self) -> int:
        base_env = self.env.unwrapped
        current = tuple(base_env.agent_pos)
        if getattr(self, "_mg_prev_pos", None) is None:
            self._mg_prev_pos = current
        prev = self._mg_prev_pos
        if prev is not None:
            neighbours = self._mg_graph.setdefault(prev, set())
            neighbours.add(current)
            self._mg_graph.setdefault(current, set()).add(prev)
        else:
            self._mg_graph.setdefault(current, set())
        self._mg_prev_pos = current
        return self._minigrid_bfs(current)

    def _minigrid_bfs(self, start: Tuple[int, int]) -> int:
        visited: Set[Tuple[int, int]] = {start}
        queue: Deque[tuple[Tuple[int, int], int]] = deque([(start, 0)])
        delta = 0
        while queue:
            pos, depth = queue.popleft()
            if depth >= self.horizon:
                continue
            for next_pos in self._mg_graph.get(pos, set()):
                if next_pos in visited:
                    continue
                visited.add(next_pos)
                queue.append((next_pos, depth + 1))
                if next_pos not in self._mg_known:
                    self._mg_known.add(next_pos)
                    delta += 1
        return delta

    # --- Generic observation-graph helpers -------------------------------

    def _obs_to_key(self, obs) -> bytes:
        return observation_to_key(obs)

    def _bfs_delta(self, start_key: bytes) -> int:
        if start_key not in self._graph:
            return 0
        visited: Set[bytes] = {start_key}
        queue: Deque[tuple[bytes, int]] = deque([(start_key, 0)])
        delta = 0
        while queue:
            node, depth = queue.popleft()
            if depth >= self.horizon:
                continue
            for neighbour in self._graph.get(node, set()):
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append((neighbour, depth + 1))
                    if neighbour not in self._known_states:
                        self._known_states.add(neighbour)
                        delta += 1
        return delta

    @property
    def recent_delta(self) -> int:
        return self._recent_delta


class OptionalityLoggingWrapper(gym.Wrapper):
    """Expose capability-affordance discovery events via the info dict."""

    _AFFORDANCE_EVENT_PREFIXES = ("pickup_", "collect_token:")
    _AFFORDANCE_EVENTS = {
        "activate_buddy",
        "push_block",
        "tokens_complete",
        "collect_artifact",
        "unlock_door",
    }

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._known_affordances: Set[str] = set()
        self._last_inventory: Dict[str, int] = {}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        inventory = _flatten_mapping(info.get("inventory", {}))
        self._last_inventory = inventory
        self._known_affordances.clear()
        info["affordances"] = {"new": [], "total": 0}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        new_affordances = []

        if "events" in info:
            events = info.get("events", [])
            for event in events:
                if not self._is_capability_event(event):
                    continue
                if event not in self._known_affordances:
                    self._known_affordances.add(event)
                    new_affordances.append(event)
        else:
            inventory = _flatten_mapping(info.get("inventory", {}))
            config = getattr(self.env, "config", None)
            recipes = getattr(config, "crafting_recipes", []) if config else []
            for recipe in recipes:
                output = recipe[2]
                prev = self._last_inventory.get(output, 0)
                curr = inventory.get(output, 0)
                if curr > prev and output not in self._known_affordances:
                    self._known_affordances.add(output)
                    new_affordances.append(output)
            self._last_inventory = inventory

        info["affordances"] = {
            "new": new_affordances,
            "total": len(self._known_affordances),
        }
        return obs, reward, terminated, truncated, info

    def _is_capability_event(self, event: str) -> bool:
        if event in self._AFFORDANCE_EVENTS:
            return True
        return any(event.startswith(prefix) for prefix in self._AFFORDANCE_EVENT_PREFIXES)


class GoExploreWrapper(gym.Wrapper):
    """Go-Explore style wrapper with selectable return strategies."""

    def __init__(
        self,
        env: gym.Env,
        archive_prob: float = 0.25,
        frontier_visits: int = 2,
        *,
        mode: str = "teleport",
        return_budget: int = 200,
        epsilon: float = 0.1,
    ) -> None:
        super().__init__(env)
        self.archive_prob = archive_prob
        self.frontier_visits = frontier_visits
        self.mode = mode.lower()
        if self.mode not in {"teleport", "replay", "policy"}:
            raise ValueError(f"Unsupported Go-Explore mode: {mode}")
        self.return_budget = max(1, int(return_budget))
        self.archive: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self._action_history: list[int] = []
        self._episode_seed: Optional[int] = None
        self._goal_policy: Optional[GoalConditionedPolicy] = None
        if self.mode == "policy":
            if not isinstance(env.action_space, gym.spaces.Discrete):
                raise TypeError("Goal-conditioned Go-Explore requires a discrete action space.")
            self._goal_policy = GoalConditionedPolicy(env.action_space, epsilon=epsilon)

    def reset(self, **kwargs):
        seed = kwargs.pop("seed", None)
        if seed is None:
            seed = int(self._rng().integers(2**32))
        self._episode_seed = int(seed)
        obs, info = self.env.reset(seed=seed, **kwargs)
        self._action_history = []
        self._register_state(obs, save_snapshot=True)
        if self.archive and self._rng().random() < self.archive_prob:
            obs, info = self._return_to_frontier(obs, info)
            self._register_state(obs, save_snapshot=True)
        info.setdefault("go_explore", {})
        info["go_explore"]["archive_size"] = len(self.archive)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._action_history.append(int(action))
        self._register_state(obs, save_snapshot=True)
        info.setdefault("go_explore", {})
        info["go_explore"]["archive_size"] = len(self.archive)
        return obs, reward, terminated, truncated, info

    def _return_to_frontier(self, obs, info):
        if self.mode == "teleport":
            return self._teleport_to_frontier(obs, info)
        if self.mode == "replay":
            return self._replay_to_frontier(obs, info)
        return self._policy_return_to_frontier(obs, info)

    def _teleport_to_frontier(self, obs, info):
        key, entry = self._select_frontier_entry()
        if key is None or entry is None:
            return obs, info
        base = self.env.unwrapped
        if hasattr(base, "load_state") and "state" in entry:
            base.load_state(entry["state"])
        else:
            base.agent_pos = (int(key[0]), int(key[1]))
            base.agent_dir = int(key[2])
            if hasattr(base, "carrying"):
                base.carrying = None
        obs = base.gen_obs()
        info = info or {}
        info.setdefault("go_explore", {})
        info["go_explore"].update(
            {
                "mode": "teleport",
                "teleported": True,
                "archive_size": len(self.archive),
            }
        )
        self._action_history = []
        return obs, info

    def _replay_to_frontier(self, obs, info):
        key, entry = self._select_frontier_entry()
        if entry is None:
            return obs, info
        seed = entry.get("seed", self._episode_seed)
        actions = entry.get("actions", [])
        obs, info = self.env.reset(seed=seed)
        self._episode_seed = int(seed) if seed is not None else self._episode_seed
        self._action_history = []
        for action in actions:
            obs, _, terminated, truncated, info = self.env.step(action)
            self._action_history.append(int(action))
            if terminated or truncated:
                break
        info = info or {}
        info.setdefault("go_explore", {})
        info["go_explore"].update(
            {
                "mode": "replay",
                "teleported": False,
                "replay_length": len(actions),
                "archive_size": len(self.archive),
            }
        )
        return obs, info

    def _policy_return_to_frontier(self, obs, info):
        key, entry = self._select_frontier_entry()
        if entry is None:
            return obs, info
        goal_key: Optional[bytes] = entry.get("goal_key") or entry.get("obs_key")
        if goal_key is None:
            try:
                goal_key = self._obs_to_key(obs)
            except KeyError:
                goal_key = None
        seed = entry.get("seed", self._episode_seed)
        obs, info = self.env.reset(seed=seed)
        self._episode_seed = int(seed) if seed is not None else self._episode_seed
        self._action_history = []
        policy = self._goal_policy
        assert policy is not None
        success = False
        truncated_episode = False
        for _ in range(self.return_budget):
            state_key = self._obs_to_key(obs)
            if goal_key is not None and state_key == goal_key:
                success = True
                break
            target_key = goal_key if goal_key is not None else state_key
            action = policy.select_action(state_key, target_key)
            next_obs, _, terminated, truncated, info = self.env.step(action)
            next_key = self._obs_to_key(next_obs)
            reward = 1.0 if next_key == target_key else -0.01
            policy.update(state_key, target_key, action, reward, next_key, terminated or truncated)
            self._action_history.append(int(action))
            obs = next_obs
            if terminated or truncated:
                truncated_episode = True
                break
        if not success and truncated_episode:
            obs, info = self.env.reset(seed=self._episode_seed)
            self._action_history = []
        info = info or {}
        info.setdefault("go_explore", {})
        info["go_explore"].update(
            {
                "mode": "policy",
                "return_success": success,
                "archive_size": len(self.archive),
            }
        )
        return obs, info

    def _register_state(self, obs: Any | None = None, save_snapshot: bool = False) -> None:
        base = self.env.unwrapped
        pos = tuple(base.agent_pos)
        direction = int(base.agent_dir)
        key = (pos[0], pos[1], direction)
        entry = self.archive.setdefault(key, {"visits": 0})
        entry["visits"] += 1
        if not save_snapshot:
            return
        obs_key: Optional[bytes] = None
        if obs is None and hasattr(base, "gen_obs"):
            try:
                obs = base.gen_obs()
            except Exception:  # pragma: no cover - defensive default
                obs = None
        if obs is not None:
            try:
                obs_key = self._obs_to_key(obs)
            except KeyError:
                obs_key = None
        if obs_key is not None:
            entry["obs_key"] = obs_key
        if self.mode == "teleport" and hasattr(base, "save_state"):
            try:
                entry["state"] = base.save_state()
            except Exception:  # pragma: no cover - defensive fallback
                entry.pop("state", None)
        elif self.mode == "replay":
            entry["seed"] = self._episode_seed
            entry["actions"] = list(self._action_history)
        elif self.mode == "policy":
            entry["seed"] = self._episode_seed
            if obs_key is not None:
                entry["goal_key"] = obs_key

    def _rng(self):
        base = self.env.unwrapped
        rng = getattr(base, "np_random", None)
        if rng is None:
            rng = np.random.RandomState()
            setattr(base, "np_random", rng)
        return rng

    def _select_frontier_entry(self) -> Tuple[Optional[Tuple[int, int, int]], Optional[Dict[str, Any]]]:
        if not self.archive:
            return None, None
        rng = self._rng()
        frontier = [key for key, entry in self.archive.items() if entry.get("visits", 0) <= self.frontier_visits]
        if not frontier:
            frontier = list(self.archive.keys())
        key = frontier[int(rng.integers(len(frontier)))]
        return key, self.archive.get(key)

    def _obs_to_key(self, obs) -> bytes:
        return observation_to_key(obs)


__all__ = [
    "ReachabilityTrackingWrapper",
    "OptionalityLoggingWrapper",
    "GoExploreWrapper",
]
