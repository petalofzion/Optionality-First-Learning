"""Observation manipulation helpers."""

from __future__ import annotations

from typing import Dict

import numpy as np


def flatten_observation(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """Flatten the structured observation into a single float vector."""

    if "agent" in obs and "grid" in obs and "inventory" in obs:
        agent = obs["agent"].astype(np.float32)
        grid = obs["grid"].astype(np.float32).reshape(-1)
        inventory = obs["inventory"].astype(np.float32)
        components = [agent, grid, inventory]
        return np.concatenate(components, dtype=np.float32)

    if "image" in obs:
        image = obs["image"].astype(np.float32).reshape(-1)
        direction = np.array([obs.get("direction", 0)], dtype=np.float32)
        components = [image, direction]
        return np.concatenate(components, dtype=np.float32)

    if isinstance(obs, np.ndarray):
        return obs.astype(np.float32).reshape(-1)

    raise KeyError("Unsupported observation structure for flatten_observation.")


def observation_to_key(obs: Dict[str, np.ndarray]) -> bytes:
    """Return a hashable key for generic Gymnasium observations."""

    if "agent" in obs and "grid" in obs and "inventory" in obs:
        agent = obs["agent"].astype(np.int16).tobytes()
        grid = obs["grid"].astype(np.int16).tobytes()
        inventory = obs["inventory"].astype(np.int16).tobytes()
        return agent + grid + inventory
    if "image" in obs:
        image = obs["image"].astype(np.int16).tobytes()
        direction = np.array([obs.get("direction", 0)], dtype=np.int16).tobytes()
        return image + direction
    if isinstance(obs, np.ndarray):
        return obs.astype(np.int16).tobytes()
    raise KeyError("Unsupported observation structure for hashing.")


__all__ = ["flatten_observation", "observation_to_key"]
