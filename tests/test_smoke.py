"""Basic import and environment smoke tests."""

from ofl_gridworld.envs.gridcraft import GridCraftEnv, GridCraftConfig


def test_env_reset_step():
    env = GridCraftEnv(GridCraftConfig(grid_size=5, max_steps=10))
    obs, _ = env.reset()
    assert "agent" in obs
    next_obs, reward, terminated, truncated, info = env.step(0)
    assert isinstance(reward, float)
    assert not terminated
    assert "inventory" in info
