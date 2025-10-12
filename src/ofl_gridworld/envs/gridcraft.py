"""Lightweight GridCraft-style environment for OFL experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register, registry


GridPosition = Tuple[int, int]
Recipe = Tuple[str, str, str]


@dataclass
class GridCraftConfig:
    """Configuration parameters for :class:`GridCraftEnv`."""

    grid_size: int = 10
    max_steps: int = 128
    partial_obs: bool = False
    crafting_recipes: Sequence[Recipe] = field(
        default_factory=lambda: (
            ("wood", "iron", "lever"),
            ("lever", "panel", "key"),
            ("key", "door", "open_door"),
        )
    )
    goal_item: Optional[str] = "open_door"


class GridCraftEnv(gym.Env):
    """A minimal crafting gridworld used for OFL smoke tests."""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    # Base tiles/items that appear on the board.
    BASE_ITEMS: Tuple[str, ...] = (
        "empty",
        "agent",
        "wood",
        "iron",
        "panel",
        "door",
        "open_door",
        "lever",
        "key",
    )

    ACTIONS = {
        0: "stay",
        1: "up",
        2: "down",
        3: "left",
        4: "right",
        5: "interact",
    }

    def __init__(
        self,
        config: Optional[GridCraftConfig] = None,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = GridCraftConfig(**config)
        self.config = config or GridCraftConfig()
        self.render_mode = render_mode
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._done = False
        self._inventory: Dict[str, int] = {}
        self._grid: np.ndarray
        self._agent_pos: GridPosition = (0, 0)
        self._recipes = self._normalise_recipes(self.config.crafting_recipes)
        self._item_to_id = {item: idx for idx, item in enumerate(self.BASE_ITEMS)}
        self._id_to_item = {idx: item for item, idx in self._item_to_id.items()}

        grid_size = self.config.grid_size
        inventory_size = len(self.BASE_ITEMS)
        self.action_space = spaces.Discrete(len(self.ACTIONS))
        self.observation_space = spaces.Dict(
            {
                "agent": spaces.Box(
                    low=0,
                    high=grid_size - 1,
                    shape=(2,),
                    dtype=np.int32,
                ),
                "inventory": spaces.Box(
                    low=0,
                    high=10,
                    shape=(inventory_size,),
                    dtype=np.int32,
                ),
                "grid": spaces.Box(
                    low=0,
                    high=len(self.BASE_ITEMS) - 1,
                    shape=(grid_size, grid_size),
                    dtype=np.int32,
                ),
            }
        )

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, object]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._done = False
        self._inventory = {item: 0 for item in self.BASE_ITEMS}
        self._inventory["empty"] = 0  # ensure key exists
        self._grid = np.zeros((self.config.grid_size, self.config.grid_size), dtype=np.int32)
        self._populate_world()
        self._agent_pos = (self.config.grid_size // 2, self.config.grid_size // 2)
        obs = self._get_observation()
        info = {"inventory": self._inventory.copy()}
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, object]]:
        if self._done:
            raise RuntimeError("Call reset() before stepping the environment again.")

        action_name = self.ACTIONS.get(int(action), "stay")
        self._step_count += 1
        extrinsic_reward = 0.0
        terminated = False
        truncated = False

        if action_name in {"up", "down", "left", "right", "stay"}:
            self._move_agent(action_name)
        elif action_name == "interact":
            extrinsic_reward += self._handle_interaction()

        if self.config.goal_item and self._inventory.get(self.config.goal_item, 0) > 0:
            extrinsic_reward += 1.0
            terminated = True

        if self._step_count >= self.config.max_steps:
            truncated = True

        self._done = terminated or truncated
        obs = self._get_observation()
        info = {
            "inventory": self._inventory.copy(),
            "step_count": self._step_count,
            "extrinsic_reward": extrinsic_reward,
        }
        return obs, extrinsic_reward, terminated, truncated, info

    def render(self) -> str:
        grid = np.copy(self._grid)
        ax, ay = self._agent_pos
        grid[ax, ay] = self._item_to_id["agent"]
        render_rows: List[str] = []
        for row in grid:
            render_rows.append(" ".join(self._id_to_item[cell][0].upper() for cell in row))
        return "\n".join(render_rows)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _populate_world(self) -> None:
        """Place deterministic resources in the grid."""
        size = self.config.grid_size
        positions = self._resource_positions(size)
        for item, coords in positions.items():
            for (x, y) in coords:
                self._grid[x, y] = self._item_to_id[item]
        door_pos = (size - 2, size - 2)
        self._grid[door_pos] = self._item_to_id["door"]

    def _resource_positions(self, size: int) -> Dict[str, Iterable[GridPosition]]:
        rng = self._rng
        wood_cells = {(1, 1), (1, size - 2), (size - 2, 1)}
        iron_cells = {(size - 3, size // 2), (size // 2, size - 3)}
        panel_cells = {(size // 2, 1), (1, size // 2)}
        # shuffle to avoid deterministic ordering when iterated
        def sample_positions(cells: Iterable[GridPosition]) -> List[GridPosition]:
            cells_list = list(cells)
            rng.shuffle(cells_list)
            return cells_list

        return {
            "wood": sample_positions(wood_cells),
            "iron": sample_positions(iron_cells),
            "panel": sample_positions(panel_cells),
        }

    def _move_agent(self, action_name: str) -> None:
        dx, dy = 0, 0
        if action_name == "up":
            dx = -1
        elif action_name == "down":
            dx = 1
        elif action_name == "left":
            dy = -1
        elif action_name == "right":
            dy = 1

        new_x = int(np.clip(self._agent_pos[0] + dx, 0, self.config.grid_size - 1))
        new_y = int(np.clip(self._agent_pos[1] + dy, 0, self.config.grid_size - 1))
        target_tile = self._id_to_item[self._grid[new_x, new_y]]
        if target_tile == "door" and self._inventory.get("open_door", 0) == 0:
            return  # blocked door without open_door access
        self._agent_pos = (new_x, new_y)

    def _handle_interaction(self) -> float:
        ax, ay = self._agent_pos
        tile_id = self._grid[ax, ay]
        tile_item = self._id_to_item[tile_id]
        reward = 0.0
        if tile_item in {"wood", "iron", "panel"}:
            self._inventory[tile_item] += 1
            self._grid[ax, ay] = self._item_to_id["empty"]
        elif tile_item == "door" and self._inventory.get("open_door", 0) > 0:
            self._grid[ax, ay] = self._item_to_id["open_door"]
            reward += 1.0

        crafted = self._try_crafting()
        if crafted:
            reward += 0.1
        return reward

    def _try_crafting(self) -> bool:
        inventory = self._inventory
        for inputs, output in self._recipes:
            if all(inventory.get(item, 0) > 0 for item in inputs):
                for item in inputs:
                    inventory[item] -= 1
                inventory[output] = inventory.get(output, 0) + 1
                return True
        return False

    def _normalise_recipes(
        self, recipes: Sequence[Recipe]
    ) -> List[Tuple[Tuple[str, ...], str]]:
        normalised: List[Tuple[Tuple[str, ...], str]] = []
        for entry in recipes:
            if len(entry) != 3:
                raise ValueError("Each recipe must have two inputs and one output.")
            a, b, c = entry
            normalised.append(((a, b), c))
        return normalised

    def _get_observation(self) -> Dict[str, np.ndarray]:
        if self.config.partial_obs:
            grid_obs = self._partial_observation_window(window_size=5)
        else:
            grid_obs = np.copy(self._grid)
        inventory_vec = np.array(
            [self._inventory.get(item, 0) for item in self.BASE_ITEMS],
            dtype=np.int32,
        )
        return {
            "agent": np.array(self._agent_pos, dtype=np.int32),
            "inventory": inventory_vec,
            "grid": grid_obs,
        }

    def _partial_observation_window(self, window_size: int) -> np.ndarray:
        radius = window_size // 2
        padded = np.pad(
            self._grid,
            pad_width=radius,
            mode="constant",
            constant_values=self._item_to_id["empty"],
        )
        ax, ay = self._agent_pos
        ax += radius
        ay += radius
        window = padded[ax - radius : ax + radius + 1, ay - radius : ay + radius + 1]
        return window


def register_env(id_name: str = "GridCraft-v0") -> None:
    """Register the environment with Gymnasium if not already registered."""

    if id_name in registry:
        return

    def _make_env(**kwargs):
        config = kwargs.pop("config", None)
        return GridCraftEnv(config=config, **kwargs)

    register(id=id_name, entry_point=_make_env)


__all__ = ["GridCraftEnv", "GridCraftConfig", "register_env"]
