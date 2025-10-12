"""Wrappers to extract affordance events from MiniGrid environments."""

from __future__ import annotations

from typing import List

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from minigrid.core.world_object import Door, Key


class MiniGridAffordanceWrapper(gym.Wrapper):
    """Annotate MiniGrid infos with affordance events."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._last_carrying = None
        self._opened_doors: set[tuple[int, int]] = set()
        self._toggled_switches: set[tuple[int, int]] = set()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_carrying = getattr(self.unwrapped, "carrying", None)
        self._opened_doors.clear()
        self._toggled_switches.clear()
        info["events"] = []
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        events: List[str] = []

        base_env = self.unwrapped
        carrying = getattr(base_env, "carrying", None)
        if carrying is not None and carrying is not self._last_carrying:
            if isinstance(carrying, Key):
                events.append("pickup_key")
            else:
                events.append(f"pickup_{type(carrying).__name__.lower()}")
        if carrying is None and self._last_carrying is not None:
            dropped = self._last_carrying
            events.append(f"drop_{type(dropped).__name__.lower()}")
        self._last_carrying = carrying

        # Door opening detection
        door_pos = self._door_in_front()
        if door_pos is not None:
            cell = base_env.grid.get(*door_pos)
            if isinstance(cell, Door) and cell.is_open and door_pos not in self._opened_doors:
                events.append("open_door")
                self._opened_doors.add(door_pos)

        # Lever/switch detection (custom env must tag info)
        if "switch_toggled" in info and info["switch_toggled"]:
            events.append("toggle_switch")

        info_events = info.get("events", [])
        info_events.extend(events)
        info["events"] = info_events
        return obs, reward, terminated, truncated, info

    def _door_in_front(self):
        base_env = self.unwrapped
        agent_pos = base_env.agent_pos
        agent_dir = base_env.dir_vec
        target = (agent_pos[0] + agent_dir[0], agent_pos[1] + agent_dir[1])
        if not (0 <= target[0] < base_env.width and 0 <= target[1] < base_env.height):
            return None
        cell = base_env.grid.get(*target)
        if isinstance(cell, Door):
            return target
        return None


class MiniGridObsWrapper(gym.ObservationWrapper):
    """Flatten MiniGrid observations to a single vector."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        image_space = env.observation_space["image"]
        self._image_shape = image_space.shape
        self._direction_dim = 1
        width = getattr(env.unwrapped, "width", image_space.shape[0])
        height = getattr(env.unwrapped, "height", image_space.shape[1])
        self._map_dim = width * height * 3
        flat_dim = int(image_space.shape[0] * image_space.shape[1] * image_space.shape[2])
        total_dim = flat_dim + self._direction_dim + self._map_dim
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(total_dim,), dtype=np.float32)

    def observation(self, observation):
        image = observation["image"].astype(np.float32).reshape(-1) / 255.0
        direction = np.array([observation.get("direction", 0)], dtype=np.float32) / 3.0
        map_data = np.zeros(self._map_dim, dtype=np.float32)
        base_env = self.unwrapped
        if getattr(base_env, "map_unlocked", False):
            map_encode = base_env.grid.encode().astype(np.float32).reshape(-1)
            map_data[: map_encode.size] = map_encode / 10.0
        return np.concatenate([image, direction, map_data], dtype=np.float32)


__all__ = ["MiniGridAffordanceWrapper", "MiniGridObsWrapper"]
