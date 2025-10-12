# Optionality-First Learning (OFL) Gridworld Suite

A lightweight, compute-frugal playground for prototyping Optionality-First Learning
(OFL) objectives, baselines, and evaluation pipelines on gridworld-style
environments.

## Layout

```
ofl_gridworld/
├── configs/            # YAML experiment configs and hyperparameter presets
├── envs/               # GridCraft-style environments and wrappers
├── intrinsic/          # Optionality-related intrinsic reward components
├── models/             # World-model utilities (e.g., f-hat predictors)
├── notebooks/          # Analysis and reporting notebooks (optional)
├── reports/            # Generated figures and write-ups (git-ignored subdir
│                        # `reports/generated` for derived artifacts)
├── scripts/            # CLI helpers (smoke tests, evaluations)
├── tests/              # Unit/smoke tests
├── train_ofl.py        # Training entry point
├── eval_zero_shot.py   # Evaluation entry point
└── pyproject.toml      # Project metadata and dependencies
```

## Getting started

1. Create a virtual environment (Python ≥3.9 recommended) and install
   dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -U pip
   pip install -e .
   ```

2. Run the pipeline smoke test (fast sanity check, ~<1h total) for the OFL
   agent:
   ```bash
   python scripts/run_smoke.py
   ```
   Pass `--variant sparse` or `--variant coverage` to exercise the baselines.

3. For the OFL-xs experiment, edit `configs/ofl_xs.yaml` as needed and launch
   training per variant:
   ```bash
   python train_ofl.py --config-path configs/ofl_xs.yaml --variant ofl
   python train_ofl.py --config-path configs/ofl_xs.yaml --variant sparse
   python train_ofl.py --config-path configs/ofl_xs.yaml --variant coverage
   ```
   Evaluate each trained policy via:
   ```bash
   python eval_zero_shot.py logs/ofl_xs/seed_0/ppo_ofl.zip --variant ofl --config-path configs/ofl_xs.yaml
   ```
   (Adjust the model path and variant per run.)

See `docs/blueprint.md` (to be added) for the full OFL blueprint mapping.

## Baselines and fairness notes

- The `ofl_fair_xs` configuration wires up the comparative suite described in
  the fairness blueprint: OFL (plus ablations), sparse PPO, count-based
  coverage, a latent k-NN novelty bonus (`coverage_knn`), curiosity methods
  (RND/ICM), and a Go-Explore wrapper with **selectable return modes**
  (`teleport`, `replay`, `policy`). The default fairness run uses the
  goal-conditioned **policy** mode so returns happen without teleports.
- The suite now includes an **iOFL** variant that layers a smoothed,
  mean-centered reach×affordance synergy bonus on top of OFL. The synergy term
  whitens each component, clamps the product to a small band, and applies an EMA
  before mixing so we sidestep the noise/exploration pitfalls we flagged; other
  variants keep the weight at zero so behaviour is unchanged.
- All OFL-style variants now log a **coordination index** (distance-correlation
  based, with an EMA), its slope, a GLR-CUSUM statistic, a persistence flag, and
  the top singular vector of the competence covariance. When a click is detected
  (CUSUM + slope guard + persistence window), a `phase_marker` is emitted so you
  can align the event with downstream performance in the logs.
- A click-reactive scheduler (see `schedule_defaults` in the YAML) freezes
  synergy, briefly boosts entropy, and applies a backoff if clicks arrive too
  quickly. Override per variant via a `schedule` block.
- The latent k-NN bonus plays the role of a lightweight state-entropy baseline;
  we do **not** ship a full Skew-Fit/RE3 implementation in this repo. When
  reporting results, note that distinction in any write-up.
- Directed-influence estimates now default to four counterfactual samples per
  step (`counterfactual_samples: 4`) so that the DI ablation is meaningful.
- Training traces record wall-clock runtimes per phase in
  `logs/<run>/seed_*/timings_<variant>.jsonl`, and the plotting script produces
  per-seed scatter plots alongside IQM summaries to align with the evaluation
  checklists.

### Running the fairness sweep

To reproduce the fairness comparison:

```bash
python train_ofl.py --config-path configs/ofl_fair_xs.yaml
python scripts/aggregate_ofl_xs.py --log-dir logs/ofl_fair_xs --output-path reports/generated/ofl_fair_xs_results.json
python scripts/plot_metrics.py --log-dir logs/ofl_fair_xs --aggregate-path reports/generated/ofl_fair_xs_results.json --phase pretrain
python scripts/plot_metrics.py --log-dir logs/ofl_fair_xs --aggregate-path reports/generated/ofl_fair_xs_results.json --phase finetune
```

The first command trains all variants defined in `ofl_fair_xs.yaml`; the helper
script then aggregates metrics with IQM + bootstrap CIs, and the plotting
script outputs seed-level scatter charts and IQM bar plots into
`reports/plots/`.

### Trimmed trio sweep (single-seed sanity check)

When you just need a quicker read on the OFL signal quality, use the trimmed
config and helper script:

```bash
python scripts/run_ofl_trim_suite.sh \
  configs/ofl_trim.yaml \
  logs/ofl_trim_run \
  reports/tmp/ofl_trim_results.json
```

This runs the full 60k/60k budgets for the `ofl`, `ofl_reach_only`, and
`coverage_ose` variants across all three constraint levels, evaluates each
phase, and writes an aggregate report alongside the raw logs. The original
fairness configuration remains untouched—delete `logs/ofl_trim_run`/
`reports/tmp` when you’re done without affecting the full experiment setup.
