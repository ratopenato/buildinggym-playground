from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from gymnasium.spaces import Discrete

from benchmark_config import ALGORITHM_CONFIGS, FROZEN_ENVIRONMENT, AlgorithmBenchmarkConfig, BenchmarkPaths, normalize_array
from controllables.core.tools.gymnasium import Agent, BoxSpace, DictSpace
from controllables.energyplus import Actuator, OutputVariable, System
from controllables.energyplus.events import Event
from env.env import buildinggym_env as OnPolicyBuildingGymEnv
from env.env_offline import buildinggym_env as OffPolicyBuildingGymEnv
from rl.dqn.dqn import DQN
from rl.dqn.network import policy_network as DQNPolicy
from rl.ppo.network import policy_network as PPOPolicy
from rl.ppo.ppo import PPO
from rl.util.dynamic_target import baseline_for_timestamp, signal_for_timestamp
from rl.util.schedule import constfn


INTER_OBS_VARS = ["t_out", "t_in", "occ", "light", "Equip"]
ENERGY_VARS = [f"Energy_{i}" for i in range(1, 6)]


def set_global_seeds(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def make_ep_world(report_path: str | Path) -> System:
    report_dir = Path(report_path)
    report_dir.parent.mkdir(parents=True, exist_ok=True)
    return System(
        building=str(FROZEN_ENVIRONMENT.building_model),
        weather=str(FROZEN_ENVIRONMENT.weather_file),
        report=str(report_dir),
        repeat=False,
    ).add("logging:progress")


def make_ep_agent(world: System) -> Agent:
    return Agent(
        dict(
            action_space=DictSpace(
                {
                    "Thermostat": BoxSpace(
                        low=22.0,
                        high=30.0,
                        dtype=np.float32,
                        shape=(),
                    ).bind(
                        world[
                            Actuator.Ref(
                                type="Schedule:Compact",
                                control_type="Schedule Value",
                                key="Always 26",
                            )
                        ]
                    )
                }
            ),
            observation_space=DictSpace(
                {
                    "t_in": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[OutputVariable.Ref(type="Zone Mean Air Temperature", key="Perimeter_ZN_1 ZN")]
                    ),
                    "t_out": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[OutputVariable.Ref(type="Site Outdoor Air Drybulb Temperature", key="Environment")]
                    ),
                    "occ": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[OutputVariable.Ref(type="Schedule Value", key="Small Office Bldg Occ")]
                    ),
                    "light": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[OutputVariable.Ref(type="Schedule Value", key="Office Bldg Light")]
                    ),
                    "Equip": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[OutputVariable.Ref(type="Schedule Value", key="Small Office Bldg Equip")]
                    ),
                    "Energy_1": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[
                            OutputVariable.Ref(
                                type="Cooling Coil Total Cooling Rate",
                                key="CORE_ZN ZN PSZ-AC-1 1SPD DX AC CLG COIL 34KBTU/HR 9.7SEER",
                            )
                        ]
                    ),
                    "Energy_2": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[
                            OutputVariable.Ref(
                                type="Cooling Coil Total Cooling Rate",
                                key="PERIMETER_ZN_1 ZN PSZ-AC-2 1SPD DX AC CLG COIL 33KBTU/HR 9.7SEER",
                            )
                        ]
                    ),
                    "Energy_3": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[
                            OutputVariable.Ref(
                                type="Cooling Coil Total Cooling Rate",
                                key="PERIMETER_ZN_2 ZN PSZ-AC-3 1SPD DX AC CLG COIL 23KBTU/HR 9.7SEER",
                            )
                        ]
                    ),
                    "Energy_4": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[
                            OutputVariable.Ref(
                                type="Cooling Coil Total Cooling Rate",
                                key="PERIMETER_ZN_3 ZN PSZ-AC-4 1SPD DX AC CLG COIL 33KBTU/HR 9.7SEER",
                            )
                        ]
                    ),
                    "Energy_5": BoxSpace(low=-np.inf, high=np.inf, dtype=np.float32, shape=()).bind(
                        world[
                            OutputVariable.Ref(
                                type="Cooling Coil Total Cooling Rate",
                                key="PERIMETER_ZN_4 ZN PSZ-AC-5 1SPD DX AC CLG COIL 25KBTU/HR 9.7SEER",
                            )
                        ]
                    ),
                }
            ),
        )
    )


def cooling_energy_from_observation(obs: pd.DataFrame) -> float:
    return float(sum(obs[column].item() for column in ENERGY_VARS))


def reward_payload(obs: pd.DataFrame, time: pd.Timestamp, reward_offset: float) -> dict[str, float]:
    cooling_energy = cooling_energy_from_observation(obs)
    signal = signal_for_timestamp(time)
    baseline_i = baseline_for_timestamp(time)
    actual_reduction = (baseline_i - cooling_energy) / baseline_i
    target_reduction = 0.3 * signal
    reward = reward_offset - abs(actual_reduction - target_reduction) * 10
    return {
        "rewards": reward,
        "actual_reduction": actual_reduction,
        "baseline_i": baseline_i,
        "signal": signal,
        "cooling_energy": cooling_energy,
    }


def ext_signal_payload(ext_obs_var: list[str] | tuple[str, ...], time: pd.Timestamp | None) -> dict[str, float]:
    signal = signal_for_timestamp(time) if time is not None else 0.0
    return {name: signal for name in ext_obs_var}


def apply_discrete_setpoint_update(current_setpoint: float, action: int | float) -> float:
    next_setpoint = current_setpoint + (float(action) - 1.0) * 0.5
    return max(FROZEN_ENVIRONMENT.thermostat_min_c, min(FROZEN_ENVIRONMENT.thermostat_max_c, next_setpoint))


def normalize_state(state: list[float], algo_config: AlgorithmBenchmarkConfig) -> np.ndarray:
    mean, std = normalize_array(algo_config)
    return (np.asarray(state, dtype=np.float32) - mean) / std


class _DynamicTargetEnvMixin:
    algo_config: AlgorithmBenchmarkConfig

    def cal_r_i(self, obs, state, time):
        return reward_payload(obs, pd.Timestamp(time), self.algo_config.reward_offset)

    def get_ext_var(self, t=None):
        return ext_signal_payload(self.ext_obs_var, pd.Timestamp(t) if t is not None else None)

    def control_fun(self, actions):
        action_value = int(actions.cpu().item()) if hasattr(actions, "cpu") else int(actions)
        self.com = apply_discrete_setpoint_update(self.com, action_value)
        self.ep_para.action.value = {"Thermostat": self.com}

    def normalize_input_i(self, state):
        return normalize_state(state, self.algo_config)


class DynamicDQNEnv(_DynamicTargetEnvMixin, OffPolicyBuildingGymEnv):
    def __init__(self, *args, algo_config: AlgorithmBenchmarkConfig, **kwargs):
        self.algo_config = algo_config
        super().__init__(*args, **kwargs)


class DynamicPPOEnv(_DynamicTargetEnvMixin, OnPolicyBuildingGymEnv):
    def __init__(self, *args, algo_config: AlgorithmBenchmarkConfig, **kwargs):
        self.algo_config = algo_config
        super().__init__(*args, **kwargs)


def create_training_env(algorithm: str, args, report_path: str | Path):
    algo_key = algorithm.lower()
    world = make_ep_world(report_path)
    ep_para = make_ep_agent(world)
    algo_config = ALGORITHM_CONFIGS[algo_key]
    env_cls = DynamicDQNEnv if algo_key == "dqn" else DynamicPPOEnv
    env = env_cls(
        str(FROZEN_ENVIRONMENT.building_model),
        str(FROZEN_ENVIRONMENT.weather_file),
        world,
        ep_para,
        Discrete(3),
        args,
        inter_obs_var=INTER_OBS_VARS,
        ext_obs_var=["signal"],
        algo_config=algo_config,
    )
    return env


def create_algorithm(algorithm: str, env, args, run_name: str, checkpoint_dir: str | Path):
    algo_key = algorithm.lower()
    if algo_key == "dqn":
        algo = DQN(
            DQNPolicy,
            env,
            args,
            run_name,
            policy_kwargs={"optimizer_class": args.optimizer_class},
        )
    elif algo_key == "ppo":
        algo = PPO(
            PPOPolicy,
            env,
            args,
            run_name,
            policy_kwargs={"optimizer_class": args.optimizer_class},
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    algo.checkpoint_dir = Path(checkpoint_dir)
    env.setup(algo=algo)
    return algo


def load_policy(algorithm: str, model_path: str | Path):
    from benchmark_config import make_dqn_args, make_ppo_args

    algo_key = algorithm.lower()
    model_path = Path(model_path)
    if algo_key == "dqn":
        args = make_dqn_args()
        policy = DQNPolicy(
            env_observation_space(),
            Discrete(3),
            constfn(args.learning_rate),
            args=args,
        )
    elif algo_key == "ppo":
        args = make_ppo_args(profile="stable_benchmark")
        policy = PPOPolicy(
            env_observation_space(),
            Discrete(3),
            constfn(args.learning_rate),
            args=args,
            optimizer_class=args.optimizer_class,
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    state_dict = torch.load(model_path, map_location="cpu")
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy


def env_observation_space():
    from gymnasium.spaces import Box

    return Box(
        np.array([-np.inf] * len(FROZEN_ENVIRONMENT.observation_names), dtype=np.float32),
        np.array([np.inf] * len(FROZEN_ENVIRONMENT.observation_names), dtype=np.float32),
    )


def select_action(algorithm: str, policy, state: torch.Tensor, deterministic: bool = True) -> tuple[int, float | None, float | None]:
    algo_key = algorithm.lower()
    with torch.no_grad():
        if algo_key == "dqn":
            action = policy(state)
            return int(action.cpu().item()), None, None
        action, value, log_prob = policy(state, deterministic=deterministic)
        return int(action.cpu().item()), float(value.squeeze().cpu().item()), float(log_prob.squeeze().cpu().item())


def evaluate_policy_checkpoint(
    algorithm: str,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    deterministic: bool = True,
) -> Path:
    algo_key = algorithm.lower()
    algo_config = ALGORITHM_CONFIGS[algo_key]
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    world = make_ep_world(output_dir / "energyplus-report")
    ep_para = make_ep_agent(world)
    policy = load_policy(algorithm, checkpoint_path)
    current_setpoint = algo_config.initial_setpoint_c
    rows: list[dict[str, Any]] = []

    @world.on(Event.Ref("end_zone_timestep_after_zone_reporting", include_warmup=False))
    def _(_event):
        nonlocal current_setpoint
        try:
            ts = pd.Timestamp(world["wallclock:calendar"].value)
            obs = ep_para.observe()
        except Exception:
            return

        obs_dict = {key: float(obs[key]) for key in INTER_OBS_VARS + ENERGY_VARS}
        applied_setpoint = current_setpoint
        signal = signal_for_timestamp(ts)
        state_raw = [obs_dict[name] for name in INTER_OBS_VARS] + [signal]
        state = torch.tensor(normalize_state(state_raw, algo_config), dtype=torch.float32)
        action, value, log_prob = select_action(algorithm, policy, state, deterministic=deterministic)
        next_setpoint = apply_discrete_setpoint_update(applied_setpoint, action)
        ep_para.action.value = {"Thermostat": next_setpoint}
        current_setpoint = next_setpoint

        reward_info = reward_payload(pd.DataFrame(obs_dict, index=[0]), ts, algo_config.reward_offset)
        row = {
            "algorithm": algo_config.name,
            "day_of_week": ts.weekday(),
            "Working time": False,  # populated later by shared analysis utilities
            "Time": ts,
            "Thermostat": applied_setpoint,
            "Next_Thermostat": next_setpoint,
            "actions": action,
            **reward_info,
        }
        if value is not None:
            row["values"] = value
        if log_prob is not None:
            row["logprobs"] = log_prob
        row.update(obs_dict)
        rows.append(row)

    world.start().wait()
    csv_path = output_dir / "analysis_data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


_NEW_SCORE_PATTERN = re.compile(r"score-(-?\d+(?:\.\d+)?)")
_LEGACY_SCORE_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)\-model\.pth$")


def checkpoint_training_score(checkpoint_path: str | Path) -> float:
    checkpoint_path = Path(checkpoint_path)
    for pattern in (_NEW_SCORE_PATTERN, _LEGACY_SCORE_PATTERN):
        match = pattern.search(checkpoint_path.name)
        if match:
            return float(match.group(1))
    return float("-inf")


def collect_checkpoint_candidates(checkpoint_dir: str | Path, *, top_k: int = 5) -> list[Path]:
    checkpoint_dir = Path(checkpoint_dir)
    candidates = sorted(checkpoint_dir.glob("*-model.pth"))
    if not candidates:
        return []
    scored = sorted(
        ((checkpoint_training_score(path), path) for path in candidates),
        key=lambda item: (item[0], item[1].name),
        reverse=True,
    )
    selected = [path for _, path in scored[:top_k]]
    final_model = checkpoint_dir / "final-model.pth"
    if final_model.exists() and final_model not in selected:
        selected.append(final_model)
    return selected


def copy_best_checkpoint(best_checkpoint_path: str | Path, destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_checkpoint_path, destination)
    return destination


def training_manifest(
    *,
    algorithm: str,
    run_name: str,
    run_dir: str | Path,
    checkpoint_dir: str | Path,
    performance: float | None,
    args,
    status: str = "completed",
) -> dict[str, Any]:
    return {
        "algorithm": algorithm.lower(),
        "status": status,
        "run_name": run_name,
        "run_dir": str(Path(run_dir).resolve()),
        "checkpoint_dir": str(Path(checkpoint_dir).resolve()),
        "final_performance": float(performance) if performance is not None else None,
        "training_args": {
            key: (str(value) if key == "optimizer_class" else value)
            for key, value in vars(args).items()
        },
        "environment": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in asdict(FROZEN_ENVIRONMENT).items()
        },
    }


def benchmark_overview_manifest(paths: BenchmarkPaths) -> dict[str, Any]:
    return {
        "tag": paths.tag,
        "root": str(paths.root.resolve()),
        "runs": str(paths.runs.resolve()),
        "checkpoints": str(paths.checkpoints.resolve()),
        "evaluations": str(paths.evaluations.resolve()),
        "figures": str(paths.figures.resolve()),
        "metrics": str(paths.metrics.resolve()),
        "manifests": str(paths.manifests.resolve()),
    }
