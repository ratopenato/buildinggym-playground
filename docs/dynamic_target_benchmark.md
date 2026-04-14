# Dynamic-Target Benchmark

This document describes the canonical benchmark workflow for the BuildingGym dynamic-target cooling-load experiment corresponding to the paper's August Miami small-office setup.

## Goal

Use this benchmark when you want a stable research baseline for comparing control algorithms on the dynamic-target demand-response task.

The benchmark is designed so that:

- the environment semantics are frozen,
- DQN and PPO share the same dynamic-target definitions,
- deterministic evaluation is separated from training,
- checkpoint selection is based on deterministic paper-style metrics rather than final training reward alone,
- figures and tables can be regenerated from manifests and saved trajectories.

## Frozen Environment Contract

These items are fixed unless a genuine bug is demonstrated:

- Building model: `Small office-1A-Long.idf`
- Weather file: `USA_FL_Miami.722020_TMY2.epw`
- Simulation month: August 1 to August 31
- Control timestep: 10 minutes
- Observation set: outdoor air temperature, indoor air temperature, occupancy, lighting, equipment, external signal
- Thermostat bounds: 23 C to 27 C
- Dynamic target schedule:
  - `08:00 <= t < 11:00` -> `0%`
  - `11:00 <= t < 13:00` -> `30%`
  - `13:00 <= t < 14:00` -> `0%`
  - `14:00 <= t < 16:00` -> `15%`
  - `16:00 <= t < 17:00` -> `0%`
  - `17:00 <= t < 19:00` -> `30%`
- Baseline target construction from `Data/Day_mean.csv`
- Paper-style evaluation filter: weekdays, `08:00 <= t < 19:00`
- Paper-style metrics and plots
- Deterministic evaluation semantics:
  - DQN uses epsilon `0`
  - PPO uses deterministic action selection
- Corrected environment semantics:
  - one final applied DQN action per control step,
  - aligned thermostat/load logging,
  - target construction and signal windows shared across algorithms.

## What Counts As A Bug Fix

A change qualifies as an environment bug fix only if it corrects one of these:

- timestamp alignment,
- baseline lookup alignment,
- signal window definitions,
- thermostat clipping or action mapping,
- logging alignment between issued setpoint and measured load,
- deterministic evaluation semantics,
- working-hours filtering,
- paper metric aggregation logic.

A bug fix should not change the benchmark intent. It should only make the implementation match the intended experiment definition.

## What Can Be Tuned

Algorithm-side tuning is allowed without unfreezing the benchmark:

- optimizer choice,
- learning rate,
- batch size,
- rollout length,
- entropy coefficient,
- epoch count,
- checkpoint selection strategy,
- network initialization or optimizer stability fixes,
- training duration.

Allowed tuning must not change the environment contract above.

## Canonical Files

Shared benchmark logic:

- `benchmark_config.py`
- `benchmark/dynamic_benchmark.py`
- `benchmark/paper_analysis.py`
- `benchmark/evaluation_workflow.py`
- `rl/util/dynamic_target.py`

Training and evaluation entry points:

- `train_dqn_dynamic.py`
- `train_ppo_dynamic.py`
- `eval_dqn_dynamic.py`
- `eval_ppo_dynamic.py`
- `plot_dynamic_target_benchmark.py`
- `Makefile`

Environment backends used by the benchmark:

- `env/env_offline.py` for DQN
- `env/env.py` for PPO

## Output Layout

Each benchmark tag writes into:

```text
benchmark_outputs/dynamic_target/<tag>/
```

Contents:

- `runs/`: raw training artifacts and EnergyPlus reports
- `checkpoints/`: saved intermediate checkpoints plus selected `best-model.pth`
- `evaluations/`: deterministic checkpoint audits with saved trajectories
- `figures/`: final combined paper-style benchmark figures
- `metrics/`: summary tables, checkpoint ranking tables, paper comparison tables
- `manifests/`: machine-readable run metadata and selected-checkpoint manifests

## Recommended Workflow

1. Train DQN:

```sh
python train_dqn_dynamic.py --tag my-benchmark-run
```

2. Train PPO:

```sh
python train_ppo_dynamic.py --tag my-benchmark-run --profile stable_benchmark
```

3. Deterministically audit top checkpoints:

```sh
python eval_dqn_dynamic.py --tag my-benchmark-run --top-k 5
python eval_ppo_dynamic.py --tag my-benchmark-run --top-k 5
```

4. Generate the combined paper-style benchmark bundle:

```sh
python plot_dynamic_target_benchmark.py --tag my-benchmark-run
```

5. Or run the full pipeline in one command:

```sh
make benchmark-dynamic TAG=my-benchmark-run PPO_PROFILE=stable_benchmark TOP_K=5
```

## Paper-Style Outputs

The benchmark generates:

- Fig. 11 style signed control error boxplots by signal group
- Fig. 12 style absolute error-band time shares
- Fig. 13 style hourly mean cooling profile with target and signed error
- Fig. 14 style five-day indoor temperature profile

And summary tables for:

- mean signed control error
- mean absolute control error
- percent of working time with absolute error within `5%`
- percent of working time with absolute error within `10%`
- median signed control error for `Overall`, `0%`, `15%`, `30%`
- hourly mean cooling kW profile

## Current Benchmark Use

Use DQN as the paper-credibility anchor.

Use PPO as a benchmark algorithm only after deterministic checkpoint audit selects the best checkpoint for a tag. Do not judge PPO from the last checkpoint alone.
