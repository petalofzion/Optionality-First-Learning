# OFL Gridworld Architecture & Experiment Blueprint

This document captures the current technical design of the `ofl_gridworld`
repository after the February 2025 clean-up. It is intended as the primary
reference for contributors who need to understand how Optionality‑First
Learning (OFL) and its baselines are implemented, how experiments are staged,
and how to extend or review the system.

## Repository Layout

```
ofl_gridworld/
├── configs/            # YAML experiment definitions (train/eval budgets, variants)
│   ├── defaults/       # Shared hyperparameter fragments
│   ├── ofl_fair_xs.yaml# Main fairness comparison configuration
│   ├── ofl_xs.yaml     # Historical OFL-xs experiment (minimal setup)
│   └── ofl_smoke.yaml  # Quick sanity-check configuration
├── docs/               # Documentation (this file, design notes)
├── envs/               # Gridworld task definitions and wrappers (Optionarium, MiniGrid)
├── intrinsic/          # Intrinsic reward modules and curiosity baselines
├── models/             # Lightweight neural utilities (f-hat dynamics model)
├── notebooks/          # Optional analysis notebooks (empty in the clean repo)
├── reports/            # Generated figures/reports (currently empty after cleanup)
├── scripts/            # CLI helpers (smoke tests, sweeps, plotting)
├── src/ofl_gridworld/  # Installable package for training/eval entry points
├── tests/              # Unit/smoke tests for envs and utility code
├── train_ofl.py        # Training entry point (uses Stable-Baselines3 PPO)
├── eval_zero_shot.py   # Evaluation entry point for zero-shot tasks
└── pyproject.toml      # Project metadata and dependencies
```

## Core Concepts

- **Optionarium environments** (`envs/minigrid_tasks.py`): Based on Gymnasium
  MiniGrid. They provide compositional affordances (boots, rope, lantern, etc.)
  and gate progress behind tool chains. `OptionariumBase` now supports episode-level
  randomisation (size ranges, multiple layout variants, gate density, tool-chain
  depth, distractor density) and a dedicated distractor goal variant.
  `OptionariumBase.save_state/load_state` serialize full environment state to
  support archive-based baselines.

- **Optionality Reward Composer** (`intrinsic/ofl_reward.py`): Combines four
  intrinsic signals—ΔReach (OSE), ΔAfford, ΔDI (causal influence proxy), and
  ΔIG (prediction error reduction)—with running normalization. Two wrappers are
  provided:
  * `OptionalityRewardWrapper`: adds intrinsic reward during pretraining.
  * `OptionalityEvalWrapper`: logs metrics without modifying reward (used in
    zero-shot evaluation so DI/IG are visible).

- **Baselines**:
  * `coverage_count` – hash-count exploration bonus
  * `coverage_knn` – latent k-NN novelty (lightweight state entropy proxy)
  * `rnd`/`icm` – curiosity methods from the literature
  * `entropy` – latent entropy bonus
  * `go_explore` – archive wrapper supporting three return modes:
    - `teleport` (legacy, saves/loads environment state)
    - `replay` (replays stored action prefixes from a recorded seed)
    - `policy` (goal-conditioned Q-learning controller that reaches the target)
  * `ofl` plus ablations (`ofl_no_afford`, `ofl_reach_only`, `ofl_no_di`)
  * `iofl` – OFL with an additional smoothed, mean-centered, and clipped
    synergy term that rewards co-activation of reachability growth and
    affordance discovery. Coordination metrics (distance-correlation index,
    EMA, GLR-CUSUM with adaptive drift, persistence monitors, and the top
    singular vector) are logged for all OFL-family variants; the synergy
    component only contributes to reward when its weight is non-zero (currently
    just `iofl`).

## Training Pipeline (`train_ofl.py`)

The pretraining phase wires in a `PhaseScheduleCallback` that reacts to confirmed
coordination clicks by freezing synergy rewards for a short consolidation window,
boosting entropy temporarily, and applying a backoff if clicks arrive within a
minimum interval. Defaults live in `schedule_defaults`, with per-variant overrides
available under a `schedule` block. Automatic promotion from pretrain to
finetune based on click counts / return stabilization is **not** implemented yet;
the pipeline still follows the fixed budgets declared under `phases`. To add the
optional automation:

* Extend `PhaseScheduleCallback` with a moving window over recent episodic
  returns (already exposed in `info['ofl']['total_reward']`) and track the last
  confirmed click step.
* When `rho_click_count` reaches the configured threshold `K` and the return
  CUSUM has stayed below a target delta for `M` windows, emit a new callback
  flag (e.g., `schedule_event = "advance_finetune"`).
* Modify the training loop in `train_ofl.py` to break out of the pretrain phase
  early when that flag is observed: close the current vec env, save the
  intermediate checkpoint, and continue with the `finetune` phase using the
  same PPO model.
* Optionally add configuration knobs (`promotion_clicks`, `promotion_stability`
  window) under `schedule_defaults` so sweeps can vary the automation policy.

1. **Configuration**: Load YAML (defaults merged with variant overrides). Each
   variant block specifies a `type` (ofl, coverage, rnd, etc.) and optional
   intrinsic overrides. Seeds and per-phase budgets (`pretrain`, `finetune`) are
   taken directly from the config.

2. **Environment factory** (`_make_env_factory`):
   - Registers the desired MiniGrid env.
   - Wraps with `GoExploreWrapper` (if enabled), observation/affordance hooks,
     reachability tracker, and optional intrinsic reward wrapper.
   - Ensures observation dimensions for curiosity modules.

3. **Training loop**:
   - Builds a `DummyVecEnv` for each seed/phase.
   - Runs PPO with shared hyperparameters across variants (policy=MLP,
     identical batch size, etc.).
   - Attaches `IntrinsicLoggingCallback` to dump OFL metrics at a configurable
     interval (`log_interval` in the config).
   - Tracks wall-clock runtimes per phase in `timings_<variant>.jsonl`.

4. **Outputs**: Models are saved as `ppo_<variant>_<phase>.zip` per seed. Raw
   intrinsic logs (`metrics_<variant>.jsonl`) include delta reach/afford/DI/IG,
   normalized values, and per-step intrinsic computation time.

## Evaluation Pipeline (`eval_zero_shot.py`)

1. **Inputs**: Path to a trained policy zip, config, variant key, and phase
   label. Seeds and zero-shot tasks are read from the config.

2. **Environment setup**: Mirrors the training environment, but wraps
   `OptionalityEvalWrapper` to capture intrinsic metrics without altering
   rewards.

3. **Rollouts**: For each seed × task, run the policy deterministically for the
   configured number of episodes. Log success rate, cumulative reward, steps,
   reachability stats, affordance totals, DI proxy mean, and intrinsic timing.

4. **Outputs**: JSON file (`eval_<variant>_<phase>.json`) per run containing
   all episode-level summaries.

## Aggregation & Plotting

- `scripts/aggregate_ofl_xs.py` collects per-seed evaluation JSONs and produces
  a consolidated metrics file with means, standard deviations, bootstrap 95% CIs,
  and IQM statistics for each variant/task/phase. It also records summary stats
  from intrinsic telemetry (`metrics_*.jsonl`). Synergy traces, coordination
  indices, persistence/click signals, singular directions, and DI LOMO drops are
  included so we can audit how often reach×affordance compositions fire and when
  coordination “clicks” occur.

- `scripts/plot_metrics.py` reads the aggregated JSON and the raw eval files to
  plot:
  * Scatter plots of per-seed metrics (seed-level fairness visibility).
  * IQM bar charts with 95% bootstrap intervals.

## Key Configuration: `ofl_fair_xs.yaml`

- **Seeds**: `[0, 1, 2]`
- **Budgets**: 60k pretrain + 60k finetune environment steps per variant.
- **Constraint sweep**: `constraint_levels` run each variant over low/medium/high
  gate densities/tool-chain depths; aggregated metrics cover the full sweep.
- **Zero-shot tasks**: Base (GoalRoom), ZS1-Bridge, ZS2-Battery, ZS3-Distractor
  (heavy decoy placement). All tasks reuse the stochastic slip/layout range from
  pretrain for fairness.
- **Variants**: Full OFL suite, ablations, coverage baselines, curiosity, and
  Go-Explore-lite.
- **Normalization**: Intrinsic components normalized to unit scale and clipped
  to ±5. DI uses four counterfactual samples per step by default.

## Extending the Suite

1. **Adding a new baseline**: Implement the wrapper under `src/ofl_gridworld
   /intrinsic/`, export it via `intrinsic/__init__.py`, and update
   `_make_env_factory` to recognize a new `type`. Add the variant block to the
   YAML and include it in `aggregate_ofl_xs.py` if you want summaries.

2. **New zero-shot tasks**: Register them in `envs/minigrid_tasks.py` or supply
   a custom Gym env ID and add entries to the `zero_shot.tasks` list in the YAML.

3. **Different budgets**: Modify `phases.pretrain.steps` and
   `phases.finetune.steps` in the config and rerun `train_ofl.py`.

4. **Logging cadence**: Adjust `logging.log_interval` to change how frequently
   intrinsic metrics are recorded during pretrain.

## Data Hygiene

This repo intentionally ships without generated artifacts. Use `train_ofl.py`
to create fresh runs in `logs/<experiment>/`, then archive or remove those
directories when done. The `reports/` tree is also empty by default and can be
populated via `aggregate_ofl_xs.py` + `plot_metrics.py`.

## Known Limitations / TODOs

- The Go-Explore wrapper now supports `teleport`, `replay`, and `policy` modes.
  The fairness config defaults to `policy`, but if you use the legacy
  `teleport` mode you should explicitly note the assumption and optionally run
  robustification.
- Latent k-NN (`coverage_knn`) is a lightweight entropy proxy. Full Skew-Fit or
  RE3 could be integrated if desired.
- Finetune performance in small smoke tests can collapse due to the lack of
  intrinsic reward and tiny evaluation episode counts; rely on the full
  fairness protocol for substantive comparisons.

## Reproducing the Fairness Comparison

```
python train_ofl.py --config-path configs/ofl_fair_xs.yaml
python scripts/aggregate_ofl_xs.py --log-dir logs/ofl_fair_xs \
    --output-path reports/generated/ofl_fair_xs_results.json
python scripts/plot_metrics.py --log-dir logs/ofl_fair_xs \
    --aggregate-path reports/generated/ofl_fair_xs_results.json \
    --phase pretrain
python scripts/plot_metrics.py --log-dir logs/ofl_fair_xs \
    --aggregate-path reports/generated/ofl_fair_xs_results.json \
    --phase finetune
```

The first command trains every variant defined in the YAML; the remaining
commands produce the aggregated metrics and fairness plots (scatter + IQM).
