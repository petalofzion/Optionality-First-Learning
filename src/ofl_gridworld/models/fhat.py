"""Tiny one-step predictive model used by the OFL intrinsic reward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import torch
from torch import nn


def _select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class FHatConfig:
    obs_dim: int
    action_dim: int
    hidden_sizes: Iterable[int] = (128, 128)
    learning_rate: float = 3e-4
    device: Optional[str] = None


class FHatModel:
    """Simple MLP predicting next observation given (obs, action)."""

    def __init__(self, config: FHatConfig) -> None:
        self.config = config
        self.device = _select_device(config.device)
        layers = []
        input_dim = config.obs_dim + config.action_dim
        prev_dim = input_dim
        for hidden_dim in config.hidden_sizes:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU()])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, config.obs_dim))
        self.model = nn.Sequential(*layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.loss_fn = nn.MSELoss()

    def _prepare_inputs(self, obs_vec: np.ndarray, action: int) -> torch.Tensor:
        action = int(action)
        obs_tensor = torch.from_numpy(obs_vec).float().to(self.device)
        action_one_hot = torch.zeros(self.config.action_dim, dtype=torch.float32, device=self.device)
        action_one_hot[action] = 1.0
        return torch.cat([obs_tensor, action_one_hot], dim=0)

    def predict(self, obs_vec: np.ndarray, action: int) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            inp = self._prepare_inputs(obs_vec, action)
            pred = self.model(inp)
        return pred.cpu().numpy()

    def update(
        self,
        obs_vec: np.ndarray,
        action: int,
        target_next: np.ndarray,
    ) -> tuple[float, float]:
        self.model.train()
        inp = self._prepare_inputs(obs_vec, action)
        target = torch.from_numpy(target_next).float().to(self.device)
        with torch.no_grad():
            pred_before = self.model(inp)
            loss_before = self.loss_fn(pred_before, target)

        pred = self.model(inp)
        loss = self.loss_fn(pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        with torch.no_grad():
            pred_after = self.model(self._prepare_inputs(obs_vec, action))
            loss_after = self.loss_fn(pred_after, target)
        return float(loss_before.item()), float(loss_after.item())


__all__ = ["FHatModel", "FHatConfig"]
