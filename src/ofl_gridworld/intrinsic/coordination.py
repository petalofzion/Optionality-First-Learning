"""Coordination metrics (iOFL-lite instrumentation)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict

import math
import numpy as np


def _distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute sample distance correlation between two 1-D arrays."""

    n = x.shape[0]
    if n < 3:
        return 0.0
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])

    a -= a.mean(axis=0, keepdims=True)
    a -= a.mean(axis=1, keepdims=True)
    a += a.mean()

    b -= b.mean(axis=0, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    b += b.mean()

    dcov2 = float((a * b).mean())
    dvar_x = float((a * a).mean())
    dvar_y = float((b * b).mean())

    if dvar_x <= 0.0 or dvar_y <= 0.0:
        return 0.0
    denom = math.sqrt(max(dvar_x * dvar_y, 1e-12))
    if denom <= 0.0:
        return 0.0
    corr_sq = max(dcov2, 0.0) / denom
    corr_sq = max(min(corr_sq, 1.0), 0.0)
    return math.sqrt(corr_sq)


@dataclass
class CoordinationConfig:
    window_size: int = 512
    min_samples: int = 64
    ema_beta: float = 0.98
    slope_threshold: float = 0.002
    cusum_threshold: float = 0.05
    cusum_drift: float = 0.001
    cusum_mad_coeff: float = 0.1
    rho_threshold: float = 0.1
    persistence_steps: int = 128
    bootstrap_samples: int = 200
    bootstrap_confidence: float = 0.95
    lomo_stride: int = 50


class CoordinationMonitor:
    """Track coordination metrics over a sliding window of competence vectors."""

    def __init__(self, config: CoordinationConfig) -> None:
        self.cfg = config
        self.buffer: Deque[np.ndarray] = deque(maxlen=self.cfg.window_size)
        self._rho_ema: float | None = None
        self._prev_ema: float | None = None
        self._baseline: float | None = None
        self._cusum: float = 0.0
        self._click_count: int = 0
        self._above_threshold_steps: int = 0
        self._slope_history: Deque[float] = deque(maxlen=512)
        self._rng = np.random.default_rng()
        self._step_counter: int = 0
        self._last_lomo_stats: Dict[str, float] = {}

    def update(self, vector) -> Dict[str, float]:
        vec = np.asarray(list(vector), dtype=np.float64)
        self.buffer.append(vec)

        if len(self.buffer) < self.cfg.min_samples:
            return {
                "rho_raw": 0.0,
                "rho_ema": float(self._rho_ema or 0.0),
                "rho_derivative": 0.0,
                "rho_click": 0.0,
                "rho_cusum": self._cusum,
                "rho_click_count": float(self._click_count),
                "top_singular": 0.0,
                "di_mean": 0.0,
                "di_ci_low": 0.0,
                "di_ci_high": 0.0,
            }

        data = np.stack(self.buffer, axis=0)
        means = data.mean(axis=0, keepdims=True)
        stds = data.std(axis=0, ddof=1, keepdims=True)
        stds = np.where(stds < 1e-6, 1.0, stds)
        z_data = (data - means) / stds

        num_dims = z_data.shape[1]
        corrs = []
        for i in range(num_dims):
            xi = z_data[:, i]
            for j in range(i + 1, num_dims):
                xj = z_data[:, j]
                corrs.append(_distance_correlation(xi, xj))
        rho_raw = float(np.clip(np.mean(corrs), 0.0, 1.0)) if corrs else 0.0

        beta = np.clip(self.cfg.ema_beta, 0.0, 0.999999)
        if self._rho_ema is None:
            self._rho_ema = rho_raw
            self._baseline = rho_raw
        else:
            self._rho_ema = beta * self._rho_ema + (1.0 - beta) * rho_raw

        derivative = 0.0
        if self._prev_ema is not None and self._rho_ema is not None:
            derivative = self._rho_ema - self._prev_ema
        self._prev_ema = self._rho_ema
        self._slope_history.append(derivative)

        if self._baseline is None and self._rho_ema is not None:
            self._baseline = self._rho_ema

        click_flag = 0.0
        if self._rho_ema is not None and self._baseline is not None:
            mad = 0.0
            if len(self._slope_history) >= 10:
                slopes = np.asarray(self._slope_history)
                median = np.median(slopes)
                mad = np.median(np.abs(slopes - median))
            drift = max(self.cfg.cusum_drift, self.cfg.cusum_mad_coeff * mad)
            self._cusum = max(0.0, self._cusum + (self._rho_ema - self._baseline - drift))
            if self._rho_ema >= self.cfg.rho_threshold:
                self._above_threshold_steps += 1
            else:
                self._above_threshold_steps = 0
            if (
                self._cusum > self.cfg.cusum_threshold
                and abs(derivative) >= self.cfg.slope_threshold
                and self._above_threshold_steps >= self.cfg.persistence_steps
            ):
                click_flag = 1.0
                self._click_count += 1
                self._baseline = self._rho_ema
                self._cusum = 0.0
                self._above_threshold_steps = 0

        cov = np.cov(z_data, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals.size:
            top_index = int(np.argmax(eigvals))
            top_singular = float(max(eigvals[top_index], 0.0))
            top_vec = eigvecs[:, top_index]
        else:
            top_singular = 0.0
            top_vec = np.zeros(z_data.shape[1], dtype=np.float64)

        di_stats = self._compute_di_stats(data)
        direction_metrics = {
            "top_singular_dir_reach": float(top_vec[0]) if top_vec.size > 0 else 0.0,
            "top_singular_dir_afford": float(top_vec[1]) if top_vec.size > 1 else 0.0,
            "top_singular_dir_di": float(top_vec[2]) if top_vec.size > 2 else 0.0,
            "top_singular_dir_info": float(top_vec[3]) if top_vec.size > 3 else 0.0,
        }
        if click_flag > 0.0:
            direction_metrics["click_direction_reach"] = direction_metrics["top_singular_dir_reach"]
            direction_metrics["click_direction_afford"] = direction_metrics["top_singular_dir_afford"]
            direction_metrics["click_direction_di"] = direction_metrics["top_singular_dir_di"]
            direction_metrics["click_direction_info"] = direction_metrics["top_singular_dir_info"]
        else:
            direction_metrics["click_direction_reach"] = 0.0
            direction_metrics["click_direction_afford"] = 0.0
            direction_metrics["click_direction_di"] = 0.0
            direction_metrics["click_direction_info"] = 0.0

        di_stats.update(direction_metrics)
        pending_flag = 1.0 if (
            abs(derivative) >= self.cfg.slope_threshold
            and self._rho_ema is not None
            and self._rho_ema >= self.cfg.rho_threshold
            and click_flag == 0.0
        ) else 0.0
        di_stats["rho_click_pending"] = pending_flag

        return {
            "rho_raw": rho_raw,
            "rho_ema": float(self._rho_ema or 0.0),
            "rho_derivative": derivative,
            "rho_click": click_flag,
            "rho_cusum": float(self._cusum),
            "rho_click_count": float(self._click_count),
            "top_singular": top_singular,
            **di_stats,
        }

    def _compute_di_stats(self, data: np.ndarray) -> Dict[str, float]:
        di = data[:, 2]
        stats: Dict[str, float] = {}
        di_mean = float(di.mean())
        stats["di_mean"] = di_mean

        b = max(1, self.cfg.bootstrap_samples)
        alpha = self.cfg.bootstrap_confidence
        rng = self._rng
        base_samples = []
        n = data.shape[0]
        for _ in range(b):
            idx = rng.integers(0, n, size=n)
            base_samples.append(float(di[idx].mean()))
        if base_samples:
            base_sorted = np.sort(base_samples)
            low_q = (1.0 - alpha) / 2.0
            high_q = 1.0 - low_q
            stats["di_ci_low"] = float(np.quantile(base_sorted, low_q))
            stats["di_ci_high"] = float(np.quantile(base_sorted, high_q))
        else:
            stats["di_ci_low"] = di_mean
            stats["di_ci_high"] = di_mean

        self._step_counter += 1
        if self.cfg.lomo_stride <= 0:
            stats.update(self._last_lomo_stats)
            return stats
        if self._step_counter % self.cfg.lomo_stride != 0 and self._last_lomo_stats:
            stats.update(self._last_lomo_stats)
            return stats

        modules = {
            "reach": 0,
            "afford": 1,
            "info": 3,
        }
        lomo_results: Dict[str, float] = {}
        for name, idx in modules.items():
            drops = []
            for _ in range(b):
                sample_idx = rng.integers(0, n, size=n)
                di_sample = di[sample_idx]
                comp_sample = data[sample_idx, idx]
                if np.std(comp_sample) < 1e-6 or np.std(di_sample) < 1e-6:
                    base_corr = 0.0
                else:
                    base_corr = abs(np.corrcoef(di_sample, comp_sample)[0, 1])
                shuffled = np.array(comp_sample, copy=True)
                rng.shuffle(shuffled)
                if np.std(shuffled) < 1e-6 or np.std(di_sample) < 1e-6:
                    shuffled_corr = 0.0
                else:
                    shuffled_corr = abs(np.corrcoef(di_sample, shuffled)[0, 1])
                drops.append(base_corr - shuffled_corr)
            if drops:
                drops_arr = np.asarray(drops)
                lomo_results[f"di_lomo_mean_{name}"] = float(drops_arr.mean())
                drops_sorted = np.sort(drops_arr)
                low_q = (1.0 - alpha) / 2.0
                high_q = 1.0 - low_q
                lomo_results[f"di_lomo_ci_low_{name}"] = float(np.quantile(drops_sorted, low_q))
                lomo_results[f"di_lomo_ci_high_{name}"] = float(np.quantile(drops_sorted, high_q))
            else:
                lomo_results[f"di_lomo_mean_{name}"] = 0.0
                lomo_results[f"di_lomo_ci_low_{name}"] = 0.0
                lomo_results[f"di_lomo_ci_high_{name}"] = 0.0

        self._last_lomo_stats = lomo_results
        stats.update(lomo_results)
        return stats


__all__ = ["CoordinationConfig", "CoordinationMonitor"]
