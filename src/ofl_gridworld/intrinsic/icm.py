"""Intrinsic Curiosity Module wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from ofl_gridworld.models.fhat import _select_device
from ofl_gridworld.utils import flatten_observation


class _RunningStat:
    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha
        self.initialized = False
        self.mean = 0.0
        self.var = 1.0

    def normalize(self, value: float, target_scale: float, clip: float) -> float:
        if not self.initialized:
            self.mean = value
            self.var = max(value * value, 1.0)
            self.initialized = True
        else:
            delta = value - self.mean
            self.mean += self.alpha * delta
            self.var = (1.0 - self.alpha) * self.var + self.alpha * delta * delta
        std = float(np.sqrt(max(self.var, 1e-6)))
        scaled = target_scale * (value / std if std > 0.0 else value)
        if clip > 0.0:
            scaled = float(np.clip(scaled, -clip, clip))
        return scaled


@dataclass
class ICMConfig:
    obs_dim: int
    action_dim: int
    hidden_dim: int = 128
    feature_dim: int = 64
    inverse_lr: float = 1e-3
    forward_lr: float = 1e-3
    forward_scale: float = 0.5
    inverse_scale: float = 0.5
    target_scale: float = 1.0
    clip_range: float = 5.0
    normalization_alpha: float = 0.01
    device: Optional[str] = "cpu"


class ICMModule(nn.Module):
    def __init__(self, config: ICMConfig) -> None:
        super().__init__()
        self.config = config
        self.device = _select_device(config.device)

        self.feature = nn.Sequential(
            nn.Linear(config.obs_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.feature_dim),
            nn.ReLU(),
        ).to(self.device)

        self.inverse = nn.Sequential(
            nn.Linear(config.feature_dim * 2, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.action_dim),
        ).to(self.device)

        self.forward_model = nn.Sequential(
            nn.Linear(config.feature_dim + config.action_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.feature_dim),
        ).to(self.device)

        self.inv_opt = torch.optim.Adam(self.inverse.parameters(), lr=config.inverse_lr)
        self.fwd_opt = torch.optim.Adam(self.forward_model.parameters(), lr=config.forward_lr)
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

    def forward_features(self, obs_vec: np.ndarray) -> torch.Tensor:
        obs_t = torch.from_numpy(obs_vec).float().to(self.device)
        return self.feature(obs_t)

    def compute_bonus(self, obs_vec: np.ndarray, action: int, next_vec: np.ndarray) -> Tuple[float, float]:
        phi_s = self.forward_features(obs_vec)
        phi_next = self.forward_features(next_vec).detach()

        action_tensor = torch.tensor([action], dtype=torch.long, device=self.device)

        inv_input = torch.cat([phi_s, phi_next], dim=0)
        inv_logits = self.inverse(inv_input)
        inv_loss = self.ce_loss(inv_logits.unsqueeze(0), action_tensor)

        action_one_hot = torch.zeros(self.config.action_dim, device=self.device)
        action_one_hot[action] = 1.0
        fwd_input = torch.cat([phi_s, action_one_hot], dim=0)
        fwd_pred = self.forward_model(fwd_input)
        fwd_loss = self.mse_loss(fwd_pred, phi_next)

        self.inv_opt.zero_grad()
        inv_loss.backward(retain_graph=True)
        self.inv_opt.step()

        self.fwd_opt.zero_grad()
        fwd_loss.backward()
        self.fwd_opt.step()

        return float(inv_loss.detach().cpu().item()), float(fwd_loss.detach().cpu().item())


class ICMIntrinsicWrapper(gym.Wrapper):
    """Adds ICM curiosity bonus to the reward."""

    def __init__(self, env: gym.Env, config: ICMConfig) -> None:
        super().__init__(env)
        self.model = ICMModule(config)
        self.normalizer = _RunningStat(alpha=config.normalization_alpha)
        self.target_scale = config.target_scale
        self.clip_range = config.clip_range
        self.forward_scale = config.forward_scale
        self.inverse_scale = config.inverse_scale
        self._last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        info.setdefault("icm", {"bonus": 0.0, "scaled": 0.0, "time": 0.0})
        return obs, info

    def step(self, action):
        if self._last_obs is None:
            raise RuntimeError("ICM wrapper requires reset() before step().")
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        obs_vec = flatten_observation(self._last_obs)
        next_vec = flatten_observation(next_obs)
        start = time.perf_counter()
        inv_loss, fwd_loss = self.model.compute_bonus(obs_vec, int(action), next_vec)
        elapsed = time.perf_counter() - start
        raw_bonus = self.inverse_scale * inv_loss + self.forward_scale * fwd_loss
        scaled_bonus = self.normalizer.normalize(raw_bonus, self.target_scale, self.clip_range)
        total_reward = reward + scaled_bonus
        info.setdefault("icm", {})
        info["icm"].update(
            {
                "bonus": raw_bonus,
                "scaled": scaled_bonus,
                "inverse_loss": inv_loss,
                "forward_loss": fwd_loss,
                "time": elapsed,
            }
        )
        info.setdefault("timing", {})
        info["timing"].setdefault("intrinsic", 0.0)
        info["timing"]["intrinsic"] += elapsed
        self._last_obs = next_obs if not terminated else None
        return next_obs, total_reward, terminated, truncated, info


__all__ = ["ICMConfig", "ICMIntrinsicWrapper"]
