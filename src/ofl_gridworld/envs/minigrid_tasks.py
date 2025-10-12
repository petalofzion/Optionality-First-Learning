"""Custom MiniGrid tasks with option-rich mechanics for OFL-xs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import (
    Door,
    Goal,
    Key,
    OBJECT_TO_IDX,
    IDX_TO_OBJECT,
    Wall,
    WorldObj,
)
from minigrid.minigrid_env import MiniGridEnv


# ---------------------------------------------------------------------------
# Helper registration -------------------------------------------------------


def _ensure_obj_type(name: str) -> None:
    """Register a custom MiniGrid object type if it does not already exist."""

    if name in OBJECT_TO_IDX:
        return
    new_idx = max(OBJECT_TO_IDX.values()) + 1
    OBJECT_TO_IDX[name] = new_idx
    IDX_TO_OBJECT[new_idx] = name


for _name in (
    "lever",
    "water",
    "gap",
    "dark",
    "boots",
    "rope",
    "lantern",
    "gloves",
    "map",
    "compass",
    "keyring",
    "buddydoor",
    "buddy",
    "token",
    "plate",
    "artifact",
    "secretdoor",
    "camp",
    "battery",
    "batterydoor",
):
    _ensure_obj_type(_name)


# ---------------------------------------------------------------------------
# Shared object definitions --------------------------------------------------


class EnvBoundObj(WorldObj):
    """World object that keeps a back-reference to its environment."""

    def bind_env(self, env: "OptionariumBase") -> None:  # pragma: no cover - trivial setter
        self.env_ref = env


class CapabilityToken(EnvBoundObj):
    """Collectable capability token such as boots or lantern."""

    def __init__(self, tool_name: str, color: str) -> None:
        super().__init__(tool_name, color)
        self.tool_name = tool_name

    def can_overlap(self):  # noqa: D401
        return True

    def can_pickup(self):  # noqa: D401
        return False


class ConditionalTerrain(EnvBoundObj):
    """Terrain that is passable only once a capability is unlocked."""

    def __init__(self, tile_type: str, color: str, required_tool: str) -> None:
        super().__init__(tile_type, color)
        self.required_tool = required_tool

    def can_overlap(self):  # noqa: D401
        env = getattr(self, "env_ref", None)
        if env is None:
            return False
        return env.has_tool(self.required_tool)


class BuddyDoor(Door, EnvBoundObj):
    """Door that opens permanently once the buddy ally is activated."""

    def __init__(self) -> None:
        super().__init__(color="grey", is_open=False, is_locked=True)

    def can_overlap(self):  # noqa: D401
        env = getattr(self, "env_ref", None)
        return bool(env and env.buddy_active)

    def toggle(self, env: "OptionariumBase", pos) -> bool:  # noqa: D401
        if env.buddy_active:
            self.is_open = True
            self.is_locked = False
        return env.buddy_active


class BatteryDoor(Door, EnvBoundObj):
    """Door that opens once the battery capability is active."""

    def __init__(self, color: str = "yellow") -> None:
        super().__init__(color=color, is_open=False, is_locked=True)

    def can_overlap(self):  # noqa: D401
        env = getattr(self, "env_ref", None)
        return bool(env and env.battery_active)

    def toggle(self, env: "OptionariumBase", pos) -> bool:  # noqa: D401
        if env.battery_active:
            self.is_open = True
            self.is_locked = False
        return env.battery_active


class BuddyStatue(EnvBoundObj):
    """Interactable statue that awakens the buddy ally."""

    def __init__(self) -> None:
        super().__init__("buddy", "green")
        self.activated = False

    def can_overlap(self):  # noqa: D401
        return True

    def toggle(self, env: "OptionariumBase", pos) -> bool:  # noqa: D401
        if self.activated:
            return False
        self.activated = True
        env.activate_buddy()
        return True


class PushBlock(EnvBoundObj):
    """Block that can be pushed only when gloves are collected."""

    def __init__(self) -> None:
        super().__init__("box", "grey")
        self.cur_pos: Tuple[int, int] | None = None

    def can_overlap(self):  # noqa: D401
        return False


class PressurePlate(EnvBoundObj):
    """Plate that activates when a block rests on it."""

    def __init__(self) -> None:
        super().__init__("plate", "yellow")
        self.active = False
        self.linked_doors: List[Door] = []

    def can_overlap(self):  # noqa: D401
        return True


class SecretDoor(Door, EnvBoundObj):
    """Door that opens when any linked pressure plate is active."""

    def __init__(self) -> None:
        super().__init__(color="purple", is_open=False, is_locked=True)

    def can_overlap(self):  # noqa: D401
        env = getattr(self, "env_ref", None)
        if env is None:
            return False
        return self.is_open


class Token(EnvBoundObj):
    """Collectable colored token used for multi-goal evaluation."""

    def __init__(self, name: str, color: str) -> None:
        super().__init__("token", color)
        self.token_name = name

    def can_overlap(self):  # noqa: D401
        return True

    def can_pickup(self):  # noqa: D401
        return False


class Artifact(EnvBoundObj):
    """Goal artifact behind puzzle gates."""

    def __init__(self) -> None:
        super().__init__("artifact", "yellow")

    def can_overlap(self):  # noqa: D401
        return True

    def can_pickup(self):  # noqa: D401
        return False


class Camp(EnvBoundObj):
    """Rest tile that restores energy when visited."""

    def __init__(self) -> None:
        super().__init__("camp", "green")

    def can_overlap(self):  # noqa: D401
        return True

    def can_pickup(self):  # noqa: D401
        return False


# ---------------------------------------------------------------------------
# Lever-gate environments (legacy baseline) ---------------------------------


@dataclass
class LeverGateConfig:
    size: int = 7
    max_steps: Optional[int] = None
    agent_start_pos: Optional[Tuple[int, int]] = None
    agent_start_dir: int = 0
    block_corridor: bool = False


class Lever(WorldObj):
    """Simple lever that unlocks a specified door when toggled."""

    def __init__(self, target_door: Door) -> None:
        super().__init__("lever", "green")
        self.target_door = target_door
        self.is_on = False

    def can_pickup(self):  # noqa: D401
        return False

    def toggle(self, env: "LeverGateBase", pos) -> bool:
        if self.is_on:
            return False
        self.is_on = True
        self.target_door.is_locked = False
        env.on_lever_toggled()
        return True

    def render(self, img):  # pragma: no cover - rendering only
        color_idx = self.color_idx
        img.fill((0, 0, 0))
        img[1:6, 1:6, color_idx] = 255
        if self.is_on:
            img[2:5, 2:5, :] = 255


class LeverGateBase(MiniGridEnv):
    """Base class with lever unlocking a door before agent can reach goal."""

    def __init__(self, cfg: LeverGateConfig | None = None) -> None:
        cfg = cfg or LeverGateConfig()
        mission_space = MissionSpace(lambda: "pull the lever, fetch the key, and open the door")
        max_steps = cfg.max_steps or 6 * cfg.size
        super().__init__(
            mission_space=mission_space,
            grid_size=cfg.size,
            max_steps=max_steps,
            see_through_walls=False,
        )
        self.agent_start_pos = cfg.agent_start_pos
        self.agent_start_dir = cfg.agent_start_dir
        self.block_corridor = cfg.block_corridor
        self.door: Door | None = None
        self._switch_toggled = False

    def _gen_grid(self, width: int, height: int) -> None:
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        mid_x = width // 2
        for y in range(1, height - 1):
            self.grid.set(mid_x, y, Wall())

        door_pos = (mid_x, height // 2)
        door = Door("yellow", is_locked=True)
        self.grid.set(*door_pos, door)
        self.door = door

        if self.block_corridor:
            self.grid.set(mid_x - 1, height // 2, Wall())

        lever_pos = (2, height // 2)
        lever = Lever(door)
        self.grid.set(*lever_pos, lever)

        key_pos = (width - 2, 2)
        self.grid.set(*key_pos, Key("yellow"))

        goal_pos = (width - 2, height - 2)
        self.grid.set(*goal_pos, Goal())

        start_pos = self.agent_start_pos or (1, height // 2)
        self.grid.set(*start_pos, None)
        self.agent_pos = start_pos
        self.agent_dir = self.agent_start_dir

        self.mission = "pull the lever, grab the key, open the door, reach the goal"

    def on_lever_toggled(self) -> None:
        self._switch_toggled = True

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["switch_toggled"] = self._switch_toggled
        if terminated and reward > 0:
            info.setdefault("events", []).append("reach_goal")
        return obs, reward, terminated, truncated, info


class LeverGateEnv(LeverGateBase):
    """Lever unlocks door; corridor open."""


class LeverGateBlockedEnv(LeverGateBase):
    """Lever unlocks door; main corridor blocked to force alternative path."""

    def __init__(self, **kwargs) -> None:
        super().__init__(LeverGateConfig(block_corridor=True, **kwargs))


# ---------------------------------------------------------------------------
# Optionarium environments ---------------------------------------------------


@dataclass
class OptionariumConfig:
    size: int = 13
    size_range: Optional[Tuple[int, int]] | None = None
    max_steps: int = 180
    energy_budget: int = 160
    goal_variant: str = "default"
    action_slip: float = 0.05
    layout_variants: Optional[Tuple[str, ...]] | None = None
    gate_density: float = 0.6
    tool_chain_depth: int = 3
    distractor_density: float = 0.15


class OptionariumBase(MiniGridEnv):
    """Option-rich environment with tools, allies, and multi-goal puzzles."""

    TOOL_COLORS: Dict[str, str] = {
        "boots": "blue",
        "rope": "red",
        "lantern": "yellow",
        "gloves": "purple",
        "map": "green",
        "compass": "grey",
        "keyring": "yellow",
        "battery": "grey",
    }

    STEP_PENALTY = 0.01
    BFS_DEPTH = 8

    def __init__(self, cfg: OptionariumConfig | None = None) -> None:
        cfg = cfg or OptionariumConfig()
        mission_space = MissionSpace(lambda: "expand options, awaken buddy, reach diverse goals")
        grid_size = cfg.size
        max_steps = cfg.max_steps
        super().__init__(
            mission_space=mission_space,
            grid_size=grid_size,
            max_steps=max_steps,
            see_through_walls=False,
        )
        self.cfg = cfg
        self.size_range = cfg.size_range
        self.layout_variants = cfg.layout_variants or ("baseline",)
        self.gate_density = max(0.0, min(1.0, cfg.gate_density))
        self.tool_chain_depth = max(1, int(cfg.tool_chain_depth))
        self.distractor_density = max(0.0, float(cfg.distractor_density))
        self.start_pos = (2, grid_size // 2)
        self.start_dir = 0
        self.energy_budget = cfg.energy_budget
        self.energy = cfg.energy_budget
        self.tools: Set[str] = set()
        self.buddy_active = False
        self.keyring_active = False
        self.map_unlocked = False
        self.compass_unlocked = False
        self.battery_active = False
        self.tokens_required: Set[str] = set()
        self.tokens_collected: Set[str] = set()
        self.tokens_complete = False
        self.plates: List[PressurePlate] = []
        self.plate_doors: List[Door] = []
        self.secret_goals: List[Tuple[int, int]] = []
        self.push_blocks: List[PushBlock] = []
        self.goal_variant = cfg.goal_variant
        self._known_positions: Set[Tuple[int, int]] = set()
        self._last_reachable: Set[Tuple[int, int]] = set()
        self._goal_achieved = False
        self.artifact_pos: Optional[Tuple[int, int]] = None
        self.token_positions: Dict[str, Tuple[int, int]] = {}
        self.action_slip = cfg.action_slip
        self.slip_prob = cfg.action_slip
        self._layout_variant = "baseline"
        self._size_rng = np.random.default_rng()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None or self._size_rng is None:
            self._size_rng = np.random.default_rng(seed)
        rng = self._size_rng
        if self.size_range:
            low, high = self.size_range
            low = int(low)
            high = int(high)
            if high < low:
                low, high = high, low
            new_size = int(rng.integers(low, high + 1))
            self.grid_size = new_size
            self.width = new_size
            self.height = new_size
            self.cfg.size = new_size
            self.start_pos = (2, new_size // 2)
            if self.cfg.max_steps:
                self.max_steps = self.cfg.max_steps
            else:
                self.max_steps = 6 * new_size
        layout_choices = self.layout_variants or ("baseline",)
        if layout_choices:
            idx = int(rng.integers(len(layout_choices)))
            self._layout_variant = layout_choices[idx]
        else:
            self._layout_variant = "baseline"
        self.action_slip = self.cfg.action_slip
        self.slip_prob = self.cfg.action_slip
        return super().reset(seed=seed, options=options)

    # ------------------------------------------------------------------
    # Utility helpers

    def has_tool(self, tool: str) -> bool:
        return tool in self.tools

    def bind_obj(self, pos: Tuple[int, int], obj: EnvBoundObj | WorldObj | None) -> None:
        x, y = pos
        if isinstance(obj, EnvBoundObj):
            obj.bind_env(self)
            if isinstance(obj, PushBlock):
                obj.cur_pos = pos
            if isinstance(obj, PressurePlate):
                self.plates.append(obj)
                obj.cur_pos = pos
            if isinstance(obj, SecretDoor):
                self.plate_doors.append(obj)
        self.grid.set(x, y, obj)

    # ------------------------------------------------------------------
    # Serialization helpers for Go-Explore-like baselines

    def save_state(self) -> Dict[str, Any]:  # pragma: no cover - exercised via wrapper
        grid_encoded = self.grid.encode().astype(np.int16)
        carrying = None
        if self.carrying is not None:
            carrying = self.carrying.encode()
        object_states: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for x in range(self.width):
            for y in range(self.height):
                obj = self.grid.get(x, y)
                if obj is None:
                    continue
                extras: Dict[str, Any] = {}
                if isinstance(obj, BuddyStatue):
                    extras["activated"] = getattr(obj, "activated", False)
                if isinstance(obj, PressurePlate):
                    extras["active"] = getattr(obj, "active", False)
                if isinstance(obj, PushBlock):
                    extras["cur_pos"] = getattr(obj, "cur_pos", (x, y))
                if extras:
                    object_states[(x, y)] = extras
        state = {
            "grid": grid_encoded,
            "agent_pos": tuple(self.agent_pos),
            "agent_dir": int(self.agent_dir),
            "step_count": int(self.step_count),
            "done": bool(self.done),
            "energy": int(self.energy),
            "tools": list(self.tools),
            "buddy_active": self.buddy_active,
            "keyring_active": self.keyring_active,
            "map_unlocked": self.map_unlocked,
            "compass_unlocked": self.compass_unlocked,
            "battery_active": self.battery_active,
            "tokens_required": list(self.tokens_required),
            "tokens_collected": list(self.tokens_collected),
            "tokens_complete": self.tokens_complete,
            "buddy_goal": self.buddy_active,
            "artifact_pos": self.artifact_pos,
            "token_positions": dict(self.token_positions),
            "known_positions": list(self._known_positions),
            "last_reachable": list(self._last_reachable),
            "goal_achieved": self._goal_achieved,
            "carrying": carrying,
            "np_random": self.np_random.bit_generator.state,
            "object_states": object_states,
        }
        return state

    def load_state(self, state: Dict[str, Any]) -> None:  # pragma: no cover - exercised via wrapper
        import numpy as _np
        from minigrid.core.world_object import WorldObj

        grid_array = state["grid"]
        if not isinstance(grid_array, _np.ndarray):
            grid_array = _np.array(grid_array, dtype=_np.int16)
        grid_array = grid_array.reshape(self.width, self.height, -1)
        grid, _ = Grid.decode(grid_array)
        self.grid = grid

        self.agent_pos = tuple(state["agent_pos"])
        self.agent_dir = int(state["agent_dir"])
        self.step_count = int(state.get("step_count", 0))
        self.done = bool(state.get("done", False))
        self.energy = int(state.get("energy", self.energy_budget))
        self.tools = set(state.get("tools", []))
        self.buddy_active = bool(state.get("buddy_active", False))
        self.keyring_active = bool(state.get("keyring_active", False))
        self.map_unlocked = bool(state.get("map_unlocked", False))
        self.compass_unlocked = bool(state.get("compass_unlocked", False))
        self.battery_active = bool(state.get("battery_active", False))
        self.tokens_required = set(state.get("tokens_required", []))
        self.tokens_collected = set(state.get("tokens_collected", []))
        self.tokens_complete = bool(state.get("tokens_complete", False))
        self.artifact_pos = state.get("artifact_pos")
        self.token_positions = dict(state.get("token_positions", {}))
        self._known_positions = set(map(tuple, state.get("known_positions", [])))
        self._last_reachable = set(map(tuple, state.get("last_reachable", [])))
        self._goal_achieved = bool(state.get("goal_achieved", False))

        carrying = state.get("carrying")
        if carrying is not None:
            self.carrying = WorldObj.decode(*carrying)
        else:
            self.carrying = None

        object_states: Dict[Tuple[int, int], Dict[str, Any]] = {
            tuple(map(int, pos)) if not isinstance(pos, tuple) else pos: extras
            for pos, extras in state.get("object_states", {}).items()
        }

        # Re-bind environment references and restore per-object attributes
        self.plates = []
        self.plate_doors = []
        self.push_blocks = []
        for x in range(self.width):
            for y in range(self.height):
                obj = self.grid.get(x, y)
                if obj is not None:
                    self.bind_obj((x, y), obj)
                    extras = object_states.get((x, y))
                    if extras:
                        for key, value in extras.items():
                            setattr(obj, key, value)

        np_state = state.get("np_random")
        if np_state is not None:
            self.np_random.bit_generator.state = np_state

    # ------------------------------------------------------------------
    # Grid construction

    def _gen_grid(self, width: int, height: int) -> None:
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        self.energy = self.energy_budget
        self.tools.clear()
        self.buddy_active = False
        self.keyring_active = False
        self.map_unlocked = False
        self.compass_unlocked = False
        self.battery_active = False
        self.tokens_required.clear()
        self.tokens_collected.clear()
        self.tokens_complete = False
        self.plates.clear()
        self.plate_doors.clear()
        self.secret_goals.clear()
        self.push_blocks.clear()
        self._known_positions = set()
        self._last_reachable = set()
        self._goal_achieved = False
        self.artifact_pos = None
        self.token_positions = {}

        corridor_base = height // 2
        corridor_options = [corridor_base]
        if height >= 6:
            for offset in (-2, -1, 1, 2):
                candidate = corridor_base + offset
                if 2 <= candidate <= height - 3:
                    corridor_options.append(candidate)
        corridor_y = int(self.np_random.choice(corridor_options))

        # Clear main corridor
        for x in range(1, width - 1):
            self.grid.set(x, corridor_y, None)

        rng = self.np_random
        used_positions: Set[Tuple[int, int]] = set()

        def jitter_position(pos: Tuple[int, int]) -> Tuple[int, int]:
            jx = int(rng.integers(-1, 2))
            jy = int(rng.integers(-1, 2))
            px = int(np.clip(pos[0] + jx, 1, width - 2))
            py = int(np.clip(pos[1] + jy, 1, height - 2))
            return px, py

        token_candidates: Dict[str, List[Tuple[int, int]]] = {
            "boots": [
                (3, corridor_y + 1),
                (2, corridor_y - 2),
                (4, corridor_y + 2),
            ],
            "gloves": [
                (5, corridor_y - 1),
                (6, corridor_y + 2),
                (4, corridor_y - 2),
            ],
            "rope": [
                (6, corridor_y),
                (7, corridor_y - 1),
                (6, corridor_y + 1),
            ],
            "lantern": [
                (8, corridor_y),
                (8, corridor_y - 2),
                (5, corridor_y + 3),
            ],
            "map": [
                (4, corridor_y + 3),
                (3, corridor_y - 3),
                (5, corridor_y + 1),
            ],
            "compass": [
                (7, corridor_y + 2),
                (8, corridor_y + 3),
                (6, corridor_y - 3),
            ],
            "keyring": [
                (9, corridor_y - 2),
                (10, corridor_y + 1),
                (8, corridor_y + 1),
            ],
            "battery": [
                (9, corridor_y + 2),
                (10, corridor_y - 1),
                (7, corridor_y - 3),
            ],
        }

        for token_name, candidates in token_candidates.items():
            positions = [
                pos
                for pos in candidates
                if 1 <= pos[0] < width - 1 and 1 <= pos[1] < height - 1 and pos not in used_positions
            ]
            if not positions:
                continue
            choice = positions[int(rng.integers(len(positions)))]
            for _ in range(3):
                jittered = jitter_position(choice)
                if jittered not in used_positions:
                    choice = jittered
                    break
            used_positions.add(choice)
            token_obj = CapabilityToken(token_name, self.TOOL_COLORS[token_name])
            self.bind_obj(choice, token_obj)
            self.token_positions[token_name] = choice

        # Conditional terrain
        water_options = [
            [(4, corridor_y), (5, corridor_y)],
            [(3, corridor_y), (4, corridor_y)],
            [(5, corridor_y), (6, corridor_y)],
            [(4, corridor_y + 1), (5, corridor_y + 1)],
        ]
        water_sets = max(1, min(len(water_options), int(round(self.gate_density * len(water_options))) or 1))
        selected_indices = np.atleast_1d(self.np_random.choice(len(water_options), size=water_sets, replace=False))
        for idx in selected_indices:
            for pos in water_options[int(idx)]:
                self.bind_obj(jitter_position(pos), ConditionalTerrain("water", "blue", "boots"))

        gap_candidates = [
            (7, corridor_y),
            (8, corridor_y),
            (6, corridor_y - 1),
            (7, corridor_y + 1),
            (8, corridor_y - 2),
        ]
        gap_count = max(1, min(len(gap_candidates), int(round(self.gate_density * len(gap_candidates))) or 1))
        gap_indices = np.atleast_1d(self.np_random.choice(len(gap_candidates), size=gap_count, replace=False))
        for idx in gap_indices:
            pos = jitter_position(gap_candidates[int(idx)])
            self.bind_obj(pos, ConditionalTerrain("gap", "red", "rope"))

        dark_candidates = [
            (9, corridor_y),
            (8, corridor_y - 1),
            (10, corridor_y + 1),
            (9, corridor_y + 2),
            (11, corridor_y),
        ]
        dark_count = max(1, min(len(dark_candidates), int(round(self.gate_density * len(dark_candidates))) or 1))
        dark_indices = np.atleast_1d(self.np_random.choice(len(dark_candidates), size=dark_count, replace=False))
        for idx in dark_indices:
            pos = jitter_position(dark_candidates[int(idx)])
            self.bind_obj(pos, ConditionalTerrain("dark", "purple", "lantern"))

        # Buddy statue and door
        buddy_pos = (9, corridor_y + 1)
        door_pos = (10, corridor_y)
        if self.tool_chain_depth >= 2:
            if 1 <= buddy_pos[1] < height - 1:
                self.bind_obj(buddy_pos, BuddyStatue())
            self.bind_obj(door_pos, BuddyDoor())
        else:
            open_door = Door("grey", is_open=True, is_locked=False)
            self.grid.set(*door_pos, open_door)
            self.buddy_active = True

        # Battery gated side chamber (optional goal/loot area)
        if self.tool_chain_depth >= 3:
            self._place_battery_side_chamber(corridor_y)

        # Default goal just beyond buddy door
        goal_pos = (width - 2, corridor_y)
        self.grid.set(*goal_pos, Goal())
        self.secret_goals = [goal_pos]

        # Extra side corridors (potential territory growth)
        side_offsets = [(-1, -2), (2, -3), (3, 3)]
        for dx, dy in side_offsets:
            bx = self.start_pos[0] + 2 + dx
            by = corridor_y + dy
            if 1 <= bx < width - 1 and 1 <= by < height - 1:
                self.grid.set(bx, by, None)

        # Rest camp tile for energy recovery
        camp_y = min(height - 2, corridor_y + 3)
        self.bind_obj((2, camp_y), Camp())

        # Construct optional long detour path that bypasses the buddy door
        self._create_detour_path(width, height, corridor_y)

        self.agent_pos = self.start_pos
        self.agent_dir = int(self.np_random.integers(4))
        self.grid.set(*self.start_pos, None)

        self._apply_goal_variant(corridor_y)
        self._place_distractors()

    # ------------------------------------------------------------------
    # Variant construction helpers

    def _apply_goal_variant(self, corridor_y: int) -> None:
        variant = self.goal_variant
        if variant == "default":
            return
        if variant == "goal_room":
            self._place_goal_room(corridor_y)
        elif variant == "artifact":
            self._place_artifact_chamber(corridor_y)
        elif variant == "tokens":
            self._place_token_objectives(corridor_y)
        elif variant == "bridge":
            self._place_bridge_puzzle(corridor_y)
        elif variant == "battery":
            self._place_battery_challenge(corridor_y)
        elif variant == "distractor":
            self._place_distractor_challenge(corridor_y)

    def _place_distractors(self, scale: float = 1.0) -> None:
        density = max(0.0, self.distractor_density * scale)
        if density <= 0.0:
            return
        total_inner = max(1, (self.width - 2) * (self.height - 2))
        target = int(max(1, density * total_inner / 30))
        colors = ["red", "blue", "green", "yellow", "purple"]
        attempts = target * 6
        placed = 0
        while placed < target and attempts > 0:
            attempts -= 1
            x = int(self.np_random.integers(1, self.width - 1))
            y = int(self.np_random.integers(1, self.height - 1))
            pos = (x, y)
            if pos == self.start_pos or pos in self.secret_goals:
                continue
            if self.grid.get(x, y) is not None:
                continue
            color = str(self.np_random.choice(colors))
            token = Token(f"decoy_{placed}", color)
            self.bind_obj(pos, token)
            placed += 1

    def _place_goal_room(self, corridor_y: int) -> None:
        width, height = self.width, self.height
        room_entry = (self.width - 4, corridor_y - 1)
        self.grid.set(*room_entry, None)
        hidden_door_pos = (self.width - 3, corridor_y - 1)
        secret_door = BuddyDoor()
        self.bind_obj(hidden_door_pos, secret_door)
        goal_room_pos = (self.width - 2, corridor_y - 1)
        self.grid.set(*goal_room_pos, Goal())
        self.secret_goals = [goal_room_pos]

    def _place_artifact_chamber(self, corridor_y: int) -> None:
        width = self.width
        block_pos = (8, corridor_y - 1)
        plate_pos = (9, corridor_y - 1)
        door_pos = (10, corridor_y - 1)
        artifact_pos = (width - 2, corridor_y - 1)

        push_block = PushBlock()
        self.bind_obj(block_pos, push_block)
        self.push_blocks.append(push_block)

        plate = PressurePlate()
        self.bind_obj(plate_pos, plate)

        secret_door = SecretDoor()
        self.bind_obj(door_pos, secret_door)
        plate.linked_doors.append(secret_door)

        artifact = Artifact()
        self.bind_obj(artifact_pos, artifact)
        self.artifact_pos = artifact_pos
        self.secret_goals = [artifact_pos]

    def _place_token_objectives(self, corridor_y: int) -> None:
        token_defs = [
            ("ruby", (5, corridor_y + 2), "red"),
            ("emerald", (7, corridor_y - 2), "green"),
            ("sapphire", (10, corridor_y + 2), "blue"),
        ]
        for name, pos, color in token_defs:
            token = Token(name, color)
            self.bind_obj(pos, token)
            self.tokens_required.add(name)
        # Goal behind buddy door remains but success requires tokens

    def _place_bridge_puzzle(self, corridor_y: int) -> None:
        width = self.width
        water_positions = [(10, corridor_y), (11, corridor_y)]
        for pos in water_positions:
            self.bind_obj(pos, ConditionalTerrain("water", "blue", "boots"))
        block_pos = (7, corridor_y - 1)
        plate_pos = (8, corridor_y - 1)
        secret_door_pos = (9, corridor_y - 1)
        goal_pos = (width - 2, corridor_y - 1)

        block = PushBlock()
        self.bind_obj(block_pos, block)
        self.push_blocks.append(block)

        plate = PressurePlate()
        self.bind_obj(plate_pos, plate)

        door = SecretDoor()
        self.bind_obj(secret_door_pos, door)
        plate.linked_doors.append(door)

        self.grid.set(*goal_pos, Goal())
        self.secret_goals = [goal_pos]

    def _place_battery_challenge(self, corridor_y: int) -> None:
        width = self.width
        # Create a locked chamber that requires the battery door to open
        door_pos = (width - 4, corridor_y + 1)
        battery_door = BatteryDoor(color="yellow")
        self.bind_obj(door_pos, battery_door)

        # Clear chamber interior
        for dx in range(0, 3):
            for dy in range(-1, 2):
                x = door_pos[0] + dx
                y = corridor_y + 1 + dy
                if 1 <= x < width - 1 and 1 <= y < self.height - 1:
                    self.grid.set(x, y, None)

        target_pos = (width - 2, corridor_y + 1)
        self.grid.set(*target_pos, Goal())
        self.secret_goals = [target_pos]

    def _place_distractor_challenge(self, corridor_y: int) -> None:
        self._place_token_objectives(corridor_y)
        self._place_distractors(scale=3.0)


    def _create_detour_path(self, width: int, height: int, corridor_y: int) -> None:
        detour_y = max(2, corridor_y - 4)

        # Horizontal detour corridor across the top of the map
        for x in range(1, width - 1):
            self.grid.set(x, detour_y, None)

        # Connect start area to detour via vertical hallway
        for y in range(min(detour_y, corridor_y), corridor_y + 1):
            self.grid.set(1, y, None)

        # Connect detour back down near the goal
        for y in range(detour_y, corridor_y + 1):
            self.grid.set(width - 3, y, None)

        # Zig-zag pockets to lengthen the path
        for x in range(2, width - 3):
            if (x + detour_y) % 2 == 0:
                up = max(1, detour_y - 1)
                down = min(height - 2, detour_y + 1)
                self.grid.set(x, up, None)
                self.grid.set(x, down, None)

        # Place a key along the detour to open the detour gate
        detour_key_pos = (2, detour_y)
        self.grid.set(*detour_key_pos, Key("yellow"))

        # Locked door guarding the detour exit near the goal
        detour_door_pos = (width - 3, corridor_y - 1)
        detour_door = Door("yellow", is_open=False, is_locked=True)
        self.grid.set(*detour_door_pos, detour_door)

        # Ensure there is a clear landing tile into the goal chamber
        self.grid.set(width - 2, corridor_y - 1, None)
        self.bind_obj((width - 3, corridor_y - 2), ConditionalTerrain("water", "blue", "boots"))

    def _place_battery_side_chamber(self, corridor_y: int) -> None:
        width, height = self.width, self.height
        chamber_entry = (max(3, width - 5), min(height - 2, corridor_y + 2))
        chamber_door_pos = (chamber_entry[0] + 1, chamber_entry[1])
        battery_door = BatteryDoor()
        self.bind_obj(chamber_door_pos, battery_door)

        for dx in range(-1, 3):
            for dy in range(-1, 2):
                x = chamber_door_pos[0] + dx
                y = chamber_door_pos[1] + dy
                if 1 <= x < width - 1 and 1 <= y < height - 1:
                    self.grid.set(x, y, None)

        cache_pos = (min(width - 2, chamber_door_pos[0] + 2), chamber_door_pos[1])
        if cache_pos not in self.token_positions.values():
            bonus_token = CapabilityToken("map", self.TOOL_COLORS["map"])
            self.bind_obj(cache_pos, bonus_token)

    # ------------------------------------------------------------------
    # Environment mechanics

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self._known_positions = {self.agent_pos}
        self._last_reachable = self._compute_reachable_set(self.agent_pos, self.tools.copy(), self.buddy_active)
        info["inventory"] = {tool: 1 for tool in self.tools}
        info["energy"] = self.energy
        info["reachability"] = {
            "size": len(self._known_positions),
            "delta": 0,
            "reachable": len(self._last_reachable),
            "relative_delta": 0,
        }
        return obs, info

    def step(self, action):
        tools_before = self.tools.copy()
        buddy_before = self.buddy_active
        pre_reach = self._compute_reachable_set(self.agent_pos, tools_before, buddy_before)

        self.step_count += 1
        reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, object] = {"events": []}

        fwd_pos = self.front_pos
        fwd_cell = self.grid.get(*fwd_pos)

        if self.action_slip > 0.0 and self.np_random.random() < self.action_slip:
            if isinstance(self.action_space, gym.spaces.Discrete):
                action = int(self.np_random.integers(self.action_space.n))

        if action == self.actions.left:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == self.actions.right:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == self.actions.forward:
            terminated = self._attempt_move_forward(fwd_pos, fwd_cell, info)
            if terminated:
                reward = self._reward()
        elif action == self.actions.pickup:
            self._handle_pickup(fwd_pos, fwd_cell, info)
        elif action == self.actions.drop:
            self._handle_drop(fwd_pos, fwd_cell)
        elif action == self.actions.toggle:
            self._handle_toggle(fwd_pos, fwd_cell, info)
        elif action == self.actions.done:
            pass
        else:
            raise ValueError(f"Unknown action: {action}")

        if self.step_count >= self.max_steps:
            truncated = True

        # Step penalty and energy drain
        reward -= self.STEP_PENALTY
        self.energy -= 1
        if self.energy <= 0 and not terminated:
            truncated = True

        # Update puzzle state (plates, doors)
        self._update_plate_state()

        # Collect tokens/artefacts when standing on them
        self._check_current_tile(info)

        # Apply hazard / rest effects based on the current tile
        hazard_reward, hazard_truncate = self._apply_hazard_effects(info)
        reward += hazard_reward
        truncated = truncated or hazard_truncate

        # Evaluate variant-specific win conditions
        reward, terminated = self._evaluate_goal_variant(reward, terminated, info)

        # Reachability bookkeeping
        post_reach = self._compute_reachable_set(self.agent_pos, self.tools.copy(), self.buddy_active)
        new_positions = post_reach - self._known_positions
        self._known_positions.update(post_reach)
        relative_delta = len(post_reach) - len(pre_reach)
        self._last_reachable = post_reach

        info["reachability"] = {
            "size": len(self._known_positions),
            "delta": len(new_positions),
            "reachable": len(post_reach),
            "relative_delta": relative_delta,
        }
        info["relative_reach"] = {
            "pre": len(pre_reach),
            "post": len(post_reach),
            "delta": relative_delta,
        }
        info["inventory"] = {tool: 1 for tool in self.tools}
        info["energy"] = self.energy
        if self.map_unlocked:
            info["map"] = self._encode_full_map()
        if self.compass_unlocked:
            info["compass"] = self._compass_hint()
        if self.tokens_required:
            info["tokens"] = {
                "required": sorted(self.tokens_required),
                "collected": sorted(self.tokens_collected),
            }

        # Strip empty events list to keep infos tidy
        if not info["events"]:
            info.pop("events")

        obs = self.gen_obs()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Action helpers

    def _attempt_move_forward(self, fwd_pos, fwd_cell, info: Dict[str, object]) -> bool:
        dir_vec = self.dir_vec
        next_pos = (fwd_pos[0] + dir_vec[0], fwd_pos[1] + dir_vec[1])
        goal_reached = False

        if isinstance(fwd_cell, PushBlock):
            if not self.has_tool("gloves"):
                return False
            dest_cell = self.grid.get(*next_pos)
            if self._cell_is_passable(next_pos, dest_cell, allow_conditional=True):
                self.grid.set(*fwd_pos, None)
                self.grid.set(*next_pos, fwd_cell)
                fwd_cell.cur_pos = next_pos
                self.agent_pos = tuple(fwd_pos)
                info.setdefault("events", []).append("push_block")
            return False

        if isinstance(fwd_cell, Door):
            if not fwd_cell.is_open:
                if isinstance(fwd_cell, BuddyDoor):
                    if not self.buddy_active:
                        return False
                    fwd_cell.is_open = True
                    fwd_cell.is_locked = False
                elif isinstance(fwd_cell, BatteryDoor):
                    if not self.battery_active:
                        return False
                    fwd_cell.is_open = True
                    fwd_cell.is_locked = False
                elif self.keyring_active or (self.carrying and isinstance(self.carrying, Key) and self.carrying.color == fwd_cell.color):
                    fwd_cell.is_open = True
                    fwd_cell.is_locked = False
                    info.setdefault("events", []).append("unlock_door")
                    if self.carrying and isinstance(self.carrying, Key) and not self.keyring_active:
                        # consume key
                        self.carrying = None
                else:
                    return False

        if self._cell_is_passable(fwd_pos, fwd_cell, allow_conditional=True):
            self.agent_pos = tuple(fwd_pos)
            if isinstance(fwd_cell, Goal):
                goal_reached = True
            if isinstance(fwd_cell, Artifact):
                goal_reached = True
        return goal_reached

    def _handle_pickup(self, fwd_pos, fwd_cell, info: Dict[str, object]) -> None:
        if isinstance(fwd_cell, CapabilityToken):
            tool = fwd_cell.tool_name
            self.add_tool(tool, info)
            self.grid.set(*fwd_pos, None)
            if tool == "map":
                self.map_unlocked = True
            elif tool == "compass":
                self.compass_unlocked = True
            elif tool == "keyring":
                self.keyring_active = True
            return
        if isinstance(fwd_cell, Token):
            self.tokens_collected.add(fwd_cell.token_name)
            info.setdefault("events", []).append(f"collect_token:{fwd_cell.token_name}")
            self.grid.set(*fwd_pos, None)
            return
        # fallback to MiniGrid behaviour for other pickup-able objects
        if fwd_cell and fwd_cell.can_pickup():
            if self.carrying is None:
                self.carrying = fwd_cell
                self.carrying.cur_pos = np.array([-1, -1])
                self.grid.set(fwd_pos[0], fwd_pos[1], None)

    def _handle_drop(self, fwd_pos, fwd_cell) -> None:
        if not fwd_cell and self.carrying:
            self.grid.set(fwd_pos[0], fwd_pos[1], self.carrying)
            self.carrying.cur_pos = fwd_pos
            self.carrying = None

    def _handle_toggle(self, fwd_pos, fwd_cell, info: Dict[str, object]) -> None:
        if isinstance(fwd_cell, BuddyStatue):
            if fwd_cell.toggle(self, fwd_pos):
                info.setdefault("events", []).append("activate_buddy")
            return
        if isinstance(fwd_cell, Door):
            fwd_cell.toggle(self, fwd_pos)
            return
        if fwd_cell:
            fwd_cell.toggle(self, fwd_pos)

    def add_tool(self, tool: str, info: Dict[str, object]) -> None:
        if tool in self.tools:
            return
        self.tools.add(tool)
        info.setdefault("events", []).append(f"pickup_{tool}")
        if tool == "map":
            self.map_unlocked = True
        elif tool == "compass":
            self.compass_unlocked = True
        elif tool == "keyring":
            self.keyring_active = True
        elif tool == "battery":
            self.battery_active = True

    def activate_buddy(self) -> None:
        if not self.buddy_active:
            self.buddy_active = True

    # ------------------------------------------------------------------
    # Puzzle state updates

    def _update_plate_state(self) -> None:
        for plate in self.plates:
            plate.active = False
        grid = self.grid
        for plate in self.plates:
            if grid.get(*plate.cur_pos) and isinstance(grid.get(*plate.cur_pos), PushBlock):
                plate.active = True
        any_active = any(plate.active for plate in self.plates)
        for door in self.plate_doors:
            door.is_open = any_active
            door.is_locked = not any_active

    def _check_current_tile(self, info: Dict[str, object]) -> None:
        cell = self.grid.get(*self.agent_pos)
        if isinstance(cell, CapabilityToken):
            self.add_tool(cell.tool_name, info)
            self.grid.set(*self.agent_pos, None)
        elif isinstance(cell, Token):
            if cell.token_name not in self.tokens_collected:
                self.tokens_collected.add(cell.token_name)
                info.setdefault("events", []).append(f"collect_token:{cell.token_name}")
                self.grid.set(*self.agent_pos, None)
        elif isinstance(cell, BuddyStatue) and not cell.activated:
            if cell.toggle(self, self.agent_pos):
                info.setdefault("events", []).append("activate_buddy")
        elif isinstance(cell, Artifact):
            info.setdefault("events", []).append("collect_artifact")
            self._goal_achieved = True

    def _evaluate_goal_variant(self, reward: float, terminated: bool, info: Dict[str, object]) -> Tuple[float, bool]:
        if terminated or self._goal_achieved:
            return reward, True

        if self.goal_variant == "tokens" and self.tokens_required:
            if self.tokens_required <= self.tokens_collected and not self.tokens_complete:
                self.tokens_complete = True
                info.setdefault("events", []).append("tokens_complete")
                reward = max(reward, self._reward())
                terminated = True
        elif self.goal_variant in {"artifact", "bridge"}:
            if self.artifact_pos and self.agent_pos == self.artifact_pos:
                reward = max(reward, self._reward())
                terminated = True
        return reward, terminated

    def _apply_hazard_effects(self, info: Dict[str, object]) -> Tuple[float, bool]:
        extra_reward = 0.0
        truncated = False
        cell = self.grid.get(*self.agent_pos)

        if isinstance(cell, ConditionalTerrain):
            required = cell.required_tool
            if required not in self.tools:
                info.setdefault("events", []).append(f"hazard_{required}")
                extra_reward -= 0.2
                self.energy -= 4
                if self.energy <= 0:
                    truncated = True

        if isinstance(cell, Camp):
            if self.energy < self.energy_budget:
                self.energy = min(self.energy_budget, self.energy + 3)
                info.setdefault("events", []).append("rest_camp")

        return extra_reward, truncated

    # ------------------------------------------------------------------
    # Reachability utilities

    def _compute_reachable_set(
        self,
        start: Tuple[int, int],
        tools: Set[str],
        buddy_active: bool,
        depth: int | None = None,
    ) -> Set[Tuple[int, int]]:
        max_depth = depth or self.BFS_DEPTH
        queue: List[Tuple[Tuple[int, int], int]] = [(start, 0)]
        visited: Set[Tuple[int, int]] = {start}
        while queue:
            (x, y), dist = queue.pop(0)
            if dist >= max_depth:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                cell = self.grid.get(nx, ny)
                if self._cell_is_passable((nx, ny), cell, tools=tools, buddy_active=buddy_active):
                    pos = (nx, ny)
                    if pos not in visited:
                        visited.add(pos)
                        queue.append((pos, dist + 1))
        return visited

    def _cell_is_passable(
        self,
        pos: Tuple[int, int],
        cell: WorldObj | None,
        *,
        tools: Optional[Set[str]] = None,
        buddy_active: Optional[bool] = None,
        allow_conditional: bool = False,
    ) -> bool:
        tool_set = tools if tools is not None else self.tools
        buddy_flag = buddy_active if buddy_active is not None else self.buddy_active
        if cell is None:
            return True
        if isinstance(cell, ConditionalTerrain):
            if allow_conditional:
                return True
            return cell.required_tool in tool_set
        if isinstance(cell, CapabilityToken):
            return True
        if isinstance(cell, Token):
            return True
        if isinstance(cell, BuddyStatue):
            return True
        if isinstance(cell, PressurePlate):
            return True
        if isinstance(cell, BuddyDoor):
            return buddy_flag or cell.is_open
        if isinstance(cell, BatteryDoor):
            return self.battery_active or cell.is_open
        if isinstance(cell, Door):
            if cell.is_open:
                return True
            return self.keyring_active
        if isinstance(cell, PushBlock):
            return False
        if isinstance(cell, Artifact):
            return True
        if cell.type == "wall":
            return False
        if cell.type == "lava":
            return False
        return True

    def _encode_full_map(self) -> List[int]:
        encoded = self.grid.encode()
        return encoded.astype(np.int16).flatten().tolist()

    def _compass_hint(self) -> List[Tuple[int, int, str]]:
        hints: List[Tuple[int, int, str]] = []
        for x in range(self.width):
            for y in range(self.height):
                cell = self.grid.get(x, y)
                if isinstance(cell, Door):
                    hints.append((x - self.agent_pos[0], y - self.agent_pos[1], getattr(cell, "color", "")))
        return hints


class OptionariumEnv(OptionariumBase):
    """Training environment focusing on option acquisition."""

    def __init__(self, **kwargs) -> None:
        super().__init__(OptionariumConfig(goal_variant="default", **kwargs))


class OptionariumBlockedEnv(OptionariumBase):
    """Variant that perturbs routes with additional conditional terrain."""

    def __init__(self, **kwargs) -> None:
        super().__init__(OptionariumConfig(goal_variant="bridge", **kwargs))


class OptionariumGoalRoomEnv(OptionariumBase):
    """Evaluation variant where the goal lies in a hidden room."""

    def __init__(self, **kwargs) -> None:
        super().__init__(OptionariumConfig(goal_variant="goal_room", **kwargs))


class OptionariumArtifactEnv(OptionariumBase):
    """Evaluation variant requiring block pushing and buddy coordination."""

    def __init__(self, **kwargs) -> None:
        super().__init__(OptionariumConfig(goal_variant="artifact", **kwargs))


class OptionariumTokensEnv(OptionariumBase):
    """Evaluation variant requiring collection of three tokens."""

    def __init__(self, **kwargs) -> None:
        super().__init__(OptionariumConfig(goal_variant="tokens", **kwargs))


class OptionariumBridgeEnv(OptionariumBase):
    """Evaluation variant combining water crossing and block-plate puzzle."""

    def __init__(self, **kwargs) -> None:
        super().__init__(OptionariumConfig(goal_variant="bridge", **kwargs))


class OptionariumDistractorEnv(OptionariumBase):
    """Evaluation variant with high distractor density."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("goal_variant", "distractor")
        kwargs.setdefault("distractor_density", 0.3)
        super().__init__(OptionariumConfig(**kwargs))


class OptionariumBatteryEnv(OptionariumBase):
    """Evaluation variant that requires the battery capability."""

    def __init__(self, **kwargs) -> None:
        super().__init__(OptionariumConfig(goal_variant="battery", **kwargs))


# ---------------------------------------------------------------------------
# Registration helper -------------------------------------------------------


def register_minigrid_envs() -> None:
    """Register custom MiniGrid environments if not already available."""

    if "MiniGrid-LeverGate-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-LeverGate-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:LeverGateEnv",
        )
    if "MiniGrid-LeverGateBlocked-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-LeverGateBlocked-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:LeverGateBlockedEnv",
        )
    if "MiniGrid-Optionarium-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-Optionarium-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumEnv",
        )
    if "MiniGrid-OptionariumBlocked-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-OptionariumBlocked-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumBlockedEnv",
        )
    if "MiniGrid-OptionariumGoalRoom-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-OptionariumGoalRoom-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumGoalRoomEnv",
        )
    if "MiniGrid-OptionariumArtifact-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-OptionariumArtifact-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumArtifactEnv",
        )
    if "MiniGrid-OptionariumTokens-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-OptionariumTokens-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumTokensEnv",
        )
    if "MiniGrid-OptionariumBridge-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-OptionariumBridge-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumBridgeEnv",
        )
    if "MiniGrid-OptionariumBattery-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-OptionariumBattery-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumBatteryEnv",
        )
    if "MiniGrid-OptionariumDistractor-v0" not in gym.envs.registry:
        register(
            id="MiniGrid-OptionariumDistractor-v0",
            entry_point="ofl_gridworld.envs.minigrid_tasks:OptionariumDistractorEnv",
        )


__all__ = [
    "LeverGateEnv",
    "LeverGateBlockedEnv",
    "OptionariumEnv",
    "OptionariumBlockedEnv",
    "OptionariumGoalRoomEnv",
    "OptionariumArtifactEnv",
    "OptionariumTokensEnv",
    "OptionariumBridgeEnv",
    "OptionariumBatteryEnv",
    "OptionariumDistractorEnv",
    "register_minigrid_envs",
]
