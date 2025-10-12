"""Minimal tests for the coordination monitor instrumentation."""

import numpy as np

from ofl_gridworld.intrinsic.coordination import CoordinationConfig, CoordinationMonitor


def test_coordination_monitor_accumulates_vectors():
    cfg = CoordinationConfig(window_size=16, min_samples=4, ema_beta=0.9)
    monitor = CoordinationMonitor(cfg)

    # Not enough samples yet -> zero metrics.
    metrics = monitor.update([0.0, 0.0, 0.0, 0.0])
    assert metrics["rho_raw"] == 0.0
    assert metrics["rho_click"] == 0.0

    for i in range(10):
        vec = np.array([np.sin(i), np.cos(i), 0.1 * i, (-1) ** i], dtype=np.float32)
        metrics = monitor.update(vec)

    assert 0.0 <= metrics["rho_raw"] <= 1.0
    assert 0.0 <= metrics["rho_ema"] <= 1.0
    assert metrics["top_singular"] >= 0.0
    for key in ("rho_click_pending", "di_mean", "di_ci_low", "di_ci_high"):
        assert key in metrics

