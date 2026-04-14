from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rl.dqn.dqn_para import Args as DQNArgs
from rl.ppo.ppo_para import Args as PPOArgs


ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARK_ROOT = ROOT / "benchmark_outputs" / "dynamic_target"


@dataclass(frozen=True)
class FrozenEnvironmentConfig:
    building_model: Path = ROOT / "Small office-1A-Long.idf"
    weather_file: Path = ROOT / "USA_FL_Miami.722020_TMY2.epw"
    baseline_file: Path = ROOT / "Data" / "Day_mean.csv"
    simulation_period: str = "2018-08-01 to 2018-08-31"
    control_timestep_minutes: int = 10
    working_hours_start: str = "08:00"
    working_hours_end: str = "19:00"
    thermostat_min_c: float = 23.0
    thermostat_max_c: float = 27.0
    action_delta_c: tuple[float, float, float] = (-0.5, 0.0, 0.5)
    observation_names: tuple[str, ...] = ("t_out", "t_in", "occ", "light", "Equip", "signal")
    paper_signal_blocks: tuple[tuple[str, str], ...] = (
        ("08:00-11:00", "0%"),
        ("11:00-13:00", "30%"),
        ("13:00-14:00", "0%"),
        ("14:00-16:00", "15%"),
        ("16:00-17:00", "0%"),
        ("17:00-19:00", "30%"),
    )


@dataclass(frozen=True)
class AlgorithmBenchmarkConfig:
    name: str
    reward_offset: float
    initial_setpoint_c: float
    normalize_mean: tuple[float, ...]
    normalize_std: tuple[float, ...]


@dataclass(frozen=True)
class BenchmarkPaths:
    tag: str
    root: Path
    runs: Path
    checkpoints: Path
    evaluations: Path
    figures: Path
    metrics: Path
    manifests: Path

    def algorithm_run_dir(self, algorithm: str) -> Path:
        return self.runs / algorithm.lower()

    def algorithm_checkpoint_dir(self, algorithm: str) -> Path:
        return self.checkpoints / algorithm.lower()

    def algorithm_evaluation_dir(self, algorithm: str) -> Path:
        return self.evaluations / algorithm.lower()


FROZEN_ENVIRONMENT = FrozenEnvironmentConfig()

ALGORITHM_CONFIGS = {
    "dqn": AlgorithmBenchmarkConfig(
        name="DQN",
        reward_offset=10.0,
        initial_setpoint_c=24.0,
        normalize_mean=(29.3, 25.0, 0.78, 0.58, 0.89, 0.0),
        normalize_std=(2.0, 2.0, 0.39, 0.26, 0.26, 1.0),
    ),
    "ppo": AlgorithmBenchmarkConfig(
        name="PPO",
        reward_offset=1.5,
        initial_setpoint_c=25.0,
        normalize_mean=(28.7, 26.0, 0.78, 0.58, 0.89, 0.0),
        normalize_std=(2.17, 0.5, 0.39, 0.26, 0.26, 1.0),
    ),
}


def build_benchmark_paths(tag: str, root: Path | None = None) -> BenchmarkPaths:
    root_dir = (root or DEFAULT_BENCHMARK_ROOT) / tag
    paths = BenchmarkPaths(
        tag=tag,
        root=root_dir,
        runs=root_dir / "runs",
        checkpoints=root_dir / "checkpoints",
        evaluations=root_dir / "evaluations",
        figures=root_dir / "figures",
        metrics=root_dir / "metrics",
        manifests=root_dir / "manifests",
    )
    for path in (paths.root, paths.runs, paths.checkpoints, paths.evaluations, paths.figures, paths.metrics, paths.manifests):
        path.mkdir(parents=True, exist_ok=True)
    return paths


def make_dqn_args(*, seed: int | None = 1, overrides: dict[str, Any] | None = None) -> DQNArgs:
    args = DQNArgs()
    args.seed = seed
    args.log_wandb = False
    args.device = "cpu"
    if overrides:
        for key, value in overrides.items():
            setattr(args, key, value)
    return args


def make_ppo_args(
    *,
    seed: int = 1,
    profile: str = "stable_benchmark",
    overrides: dict[str, Any] | None = None,
) -> PPOArgs:
    args = PPOArgs()
    args.seed = seed
    args.log_wandb = False
    args.device = "cpu"
    if profile == "stable_benchmark":
        args.learning_rate = 5e-4
        args.n_epochs = 4
        args.batch_size = 12
        args.n_steps = 24
        args.ent_coef = 0.01
        args.alpha = 0.95
        args.optimizer_class = __import__("torch").optim.Adam
    elif profile != "legacy":
        raise ValueError(f"Unsupported PPO profile: {profile}")
    if overrides:
        for key, value in overrides.items():
            setattr(args, key, value)
    return args


def serializable_benchmark_config(paths: BenchmarkPaths, dqn_args: DQNArgs, ppo_args: PPOArgs) -> dict[str, Any]:
    return {
        "tag": paths.tag,
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "frozen_environment": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(FROZEN_ENVIRONMENT).items()
        },
        "algorithms": {
            key: {
                **asdict(value),
                "normalize_mean": list(value.normalize_mean),
                "normalize_std": list(value.normalize_std),
            }
            for key, value in ALGORITHM_CONFIGS.items()
        },
        "training_args": {
            "dqn": {
                key: (str(value) if key == "optimizer_class" else value)
                for key, value in vars(dqn_args).items()
            },
            "ppo": {
                key: (str(value) if key == "optimizer_class" else value)
                for key, value in vars(ppo_args).items()
            },
        },
    }


def normalize_array(config: AlgorithmBenchmarkConfig) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(config.normalize_mean, dtype=np.float32), np.asarray(config.normalize_std, dtype=np.float32)
