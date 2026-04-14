from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from gymnasium.spaces import Box, Discrete
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from controllables.core.tools.gymnasium import Agent, BoxSpace, DictSpace
from controllables.energyplus import Actuator, OutputVariable, System
from controllables.energyplus.events import Event
from rl.dqn.dqn_para import Args as DQNArgs
from rl.dqn.network import policy_network as DQNPolicy
from rl.ppo.network import policy_network as PPOPolicy
from rl.ppo.ppo_para import Args as PPOArgs
from rl.util.schedule import constfn


ROOT = Path(__file__).resolve().parent
IDF_FILE = ROOT / "Small office-1A-Long.idf"
EPW_FILE = ROOT / "USA_FL_Miami.722020_TMY2.epw"
BASELINE_FILE = ROOT / "Data" / "Day_mean.csv"

DEFAULT_DQN_RUN = ROOT / "Archive results" / "EnergyGym-dqn-v1__buildinggym-dqn__None__1775830387"
DEFAULT_PPO_RUN = ROOT / "Archive results" / "EnergyGym-ppo-v1__buildinggym-ppo__1__1775833763"

INTER_OBS_VARS = ["t_out", "t_in", "occ", "light", "Equip"]
ENERGY_VARS = [f"Energy_{i}" for i in range(1, 6)]
OBS_DIM = len(INTER_OBS_VARS) + 1
OBS_SPACE = Box(np.array([-np.inf] * OBS_DIM, dtype=np.float32), np.array([np.inf] * OBS_DIM, dtype=np.float32))
ACTION_SPACE = Discrete(3)

COLORS = {
    "DQN": "#1f77b4",
    "PPO": "#ff7f0e",
}

ERROR_BINS = [0, 5, 10, 15, 20, np.inf]
ERROR_LABELS = ["0-5%", "5-10%", "10-15%", "15-20%", ">20%"]
SIGNAL_GROUPS = [
    ("Overall", None),
    ("0%", 0.0),
    ("15%", 0.5),
    ("30%", 1.0),
]

PAPER_EXPECTATIONS = {
    "DQN": {
        "overall_mean_signed_error_pct_abs_max": 2.0,
        "pct_abs_error_le_5_approx": 38.0,
        "pct_abs_error_le_10_approx": 63.0,
        "median_30_pct_approx": -1.0,
    },
    "PPO": {
        "overall_mean_signed_error_pct_approx": 6.0,
        "pct_abs_error_le_5_approx": 30.0,
        "pct_abs_error_le_10_approx": 50.0,
        "qualitative": "should visibly deviate more than DQN in Fig. 13",
    },
}


@dataclass(frozen=True)
class AlgorithmConfig:
    name: str
    reward_offset: float
    initial_setpoint: float
    normalize_mean: np.ndarray
    normalize_std: np.ndarray


ALGO_CONFIG = {
    "DQN": AlgorithmConfig(
        name="DQN",
        reward_offset=10.0,
        initial_setpoint=24.0,
        normalize_mean=np.array([29.3, 25.0, 0.78, 0.58, 0.89, 0.0], dtype=np.float32),
        normalize_std=np.array([2.0, 2.0, 0.39, 0.26, 0.26, 1.0], dtype=np.float32),
    ),
    "PPO": AlgorithmConfig(
        name="PPO",
        reward_offset=1.5,
        initial_setpoint=25.0,
        normalize_mean=np.array([28.7, 26.0, 0.78, 0.58, 0.89, 0.0], dtype=np.float32),
        normalize_std=np.array([2.17, 0.5, 0.39, 0.26, 0.26, 1.0], dtype=np.float32),
    ),
}


def _float_from_any(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else np.nan


def _bool_from_any(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return False


def _load_baseline_profile() -> dict[str, float]:
    baseline = pd.read_csv(BASELINE_FILE)
    baseline = baseline.loc[:, ~baseline.columns.str.startswith("Unnamed")].copy()
    baseline["Time"] = pd.to_datetime(baseline["Time"])
    baseline["slot"] = baseline["Time"].dt.strftime("%H:%M")
    return baseline.set_index("slot")["Day_mean"].astype(float).to_dict()


BASELINE_PROFILE = _load_baseline_profile()


def _round_to_control_slot(ts: pd.Series) -> pd.Series:
    return ts.dt.round("10min")


def _paper_signal(ts: pd.Timestamp) -> float:
    hour = ts.hour
    minute = ts.minute
    hhmm = hour * 60 + minute
    if 8 * 60 <= hhmm < 11 * 60:
        return 0.0
    if 11 * 60 <= hhmm < 13 * 60:
        return 1.0
    if 13 * 60 <= hhmm < 14 * 60:
        return 0.0
    if 14 * 60 <= hhmm < 16 * 60:
        return 0.5
    if 16 * 60 <= hhmm < 17 * 60:
        return 0.0
    if 17 * 60 <= hhmm < 19 * 60:
        return 1.0
    return 0.0


def _current_impl_signal(ts: pd.Timestamp) -> float:
    hour = ts.hour
    if 11 <= hour <= 13:
        return 1.0
    if 14 <= hour <= 16:
        return 0.5
    if 17 <= hour <= 19:
        return 1.0
    return 0.0


def _is_working_time(ts: pd.Timestamp) -> bool:
    hhmm = ts.hour * 60 + ts.minute
    return ts.weekday() < 5 and 8 * 60 <= hhmm < 19 * 60


def _baseline_for_slot(ts: pd.Timestamp) -> float:
    slot = ts.strftime("%H:%M")
    return float(BASELINE_PROFILE[slot])


def _target_reduction(signal: float) -> float:
    return 0.3 * signal


def _prepare_results_dataframe(
    csv_path: Path,
    algorithm: str,
    *,
    signal_mode: str,
    baseline_mode: str,
    working_mode: str,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()
    df["algorithm"] = algorithm
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df[df["Time"].notna()].copy()

    for column in df.columns:
        if column in {"Time", "Working time", "algorithm"}:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].map(_float_from_any)

    if "Working time" in df.columns:
        df["Working time"] = df["Working time"].map(_bool_from_any)
    else:
        df["Working time"] = False

    df["slot_time"] = _round_to_control_slot(df["Time"])
    df["slot_label"] = df["slot_time"].dt.strftime("%H:%M")
    synthetic_start = pd.Timestamp("2018-08-01 00:10:00")
    control_index = np.arange(len(df))
    df["control_index"] = control_index
    df["paper_time"] = synthetic_start + pd.to_timedelta(control_index * 10, unit="min")

    if signal_mode == "logged":
        if "signal" not in df.columns:
            df["signal_eval"] = 0.0
        else:
            df["signal_eval"] = df["signal"].fillna(0.0).astype(float)
        signal_time = df["slot_time"]
    elif signal_mode == "paper":
        signal_time = df["paper_time"]
        df["signal_eval"] = signal_time.map(_paper_signal)
    elif signal_mode == "current_impl":
        signal_time = df["paper_time"]
        df["signal_eval"] = signal_time.map(_current_impl_signal)
    else:
        raise ValueError(f"Unsupported signal_mode: {signal_mode}")

    if baseline_mode == "logged":
        if "baseline_i" not in df.columns:
            df["baseline_eval"] = 20000.0
        else:
            df["baseline_eval"] = df["baseline_i"].fillna(20000.0).astype(float)
        baseline_time = df["slot_time"]
    elif baseline_mode == "paper":
        baseline_time = df["paper_time"]
        df["baseline_eval"] = baseline_time.map(_baseline_for_slot)
    else:
        raise ValueError(f"Unsupported baseline_mode: {baseline_mode}")

    if working_mode == "logged":
        df["working_eval"] = df["Working time"]
        working_time = df["slot_time"]
    elif working_mode == "paper":
        working_time = df["paper_time"]
        df["working_eval"] = working_time.map(_is_working_time)
    else:
        raise ValueError(f"Unsupported working_mode: {working_mode}")

    df["cooling_kw"] = df["cooling_energy"].astype(float) / 1000.0
    df["target_reduction"] = df["signal_eval"].map(_target_reduction)
    df["actual_reduction_eval"] = (df["baseline_eval"] - df["cooling_energy"].astype(float)) / df["baseline_eval"]
    df["control_error_pct"] = 100.0 * (df["actual_reduction_eval"] - df["target_reduction"])
    df["abs_control_error_pct"] = df["control_error_pct"].abs()
    df["target_cooling_kw"] = df["baseline_eval"] * (1.0 - df["target_reduction"]) / 1000.0
    analysis_time = df["paper_time"] if "paper" in {signal_mode, baseline_mode, working_mode} else df["slot_time"]
    df["analysis_time"] = analysis_time
    df["date"] = analysis_time.dt.date
    df["hour"] = analysis_time.dt.hour
    df["time_of_day"] = pd.to_datetime(analysis_time.dt.strftime("%H:%M"), format="%H:%M", errors="coerce")
    return df


def _working(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["working_eval"]].copy()


def _summary_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics_rows = []
    median_rows = []
    hourly_rows = []
    band_rows = []

    for algorithm, algo_df in df.groupby("algorithm"):
        working = _working(algo_df)
        metrics_rows.append(
            {
                "algorithm": algorithm,
                "mean_reward": working["rewards"].mean() if "rewards" in working.columns else np.nan,
                "mean_signed_control_error_pct": working["control_error_pct"].mean(),
                "mean_abs_control_error_pct": working["abs_control_error_pct"].mean(),
                "pct_abs_error_le_5": (working["abs_control_error_pct"] <= 5).mean() * 100.0,
                "pct_abs_error_le_10": (working["abs_control_error_pct"] <= 10).mean() * 100.0,
                "mean_cooling_kw": working["cooling_kw"].mean(),
            }
        )

        for label, signal_value in SIGNAL_GROUPS:
            if signal_value is None:
                subset = working
            else:
                subset = working[np.isclose(working["signal_eval"], signal_value)]
            median_rows.append(
                {
                    "algorithm": algorithm,
                    "signal_group": label,
                    "median_signed_control_error_pct": subset["control_error_pct"].median(),
                }
            )

        error_bands = pd.cut(
            working["abs_control_error_pct"],
            bins=ERROR_BINS,
            labels=ERROR_LABELS,
            include_lowest=True,
            right=False,
        )
        shares = error_bands.value_counts(normalize=True).reindex(ERROR_LABELS, fill_value=0.0) * 100.0
        for label in ERROR_LABELS:
            band_rows.append(
                {
                    "algorithm": algorithm,
                    "error_band": label,
                    "pct_working_time": shares[label],
                }
            )

        hourly = working.groupby("hour", as_index=False).agg(
            hourly_mean_cooling_kw=("cooling_kw", "mean"),
            hourly_mean_target_kw=("target_cooling_kw", "mean"),
            hourly_mean_signed_control_error_pct=("control_error_pct", "mean"),
            hourly_mean_target_reduction_pct=("target_reduction", lambda s: s.mean() * 100.0),
        )
        hourly.insert(0, "algorithm", algorithm)
        hourly_rows.append(hourly)

    metrics = pd.DataFrame(metrics_rows).sort_values("algorithm").reset_index(drop=True)
    medians = pd.DataFrame(median_rows).reset_index(drop=True)
    bands = pd.DataFrame(band_rows).reset_index(drop=True)
    hourly = pd.concat(hourly_rows, ignore_index=True) if hourly_rows else pd.DataFrame()
    return metrics, medians, hourly, bands


def _choose_five_working_days(df: pd.DataFrame) -> list:
    dates = list(dict.fromkeys(_working(df).sort_values("slot_time")["date"].tolist()))
    return dates[:5]


def _plot_fig11(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    base_positions = np.arange(len(SIGNAL_GROUPS))
    algorithms = list(df["algorithm"].drop_duplicates())
    offsets = np.linspace(-0.18, 0.18, len(algorithms))

    legend_handles = []
    for idx, algorithm in enumerate(algorithms):
        algo_df = _working(df[df["algorithm"] == algorithm])
        grouped = []
        for _, signal_value in SIGNAL_GROUPS:
            if signal_value is None:
                series = algo_df["control_error_pct"].dropna()
            else:
                series = algo_df.loc[np.isclose(algo_df["signal_eval"], signal_value), "control_error_pct"].dropna()
            grouped.append(series.to_numpy())
        box = ax.boxplot(
            grouped,
            positions=base_positions + offsets[idx],
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        for patch in box["boxes"]:
            patch.set(facecolor=COLORS[algorithm], alpha=0.68)
        for key in ("whiskers", "caps"):
            for line in box[key]:
                line.set(color=COLORS[algorithm], linewidth=1.0)
        legend_handles.append(Patch(facecolor=COLORS[algorithm], alpha=0.68, label=algorithm))

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(base_positions)
    ax.set_xticklabels([label for label, _ in SIGNAL_GROUPS])
    ax.set_ylabel("Signed Control Error (%)")
    ax.set_title("Fig. 11 Style: Signed Control Error by Signal Group")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=legend_handles, loc="upper right")
    path = output_dir / "fig11_signed_control_error_boxplots.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _plot_fig12(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    algorithms = list(df["algorithm"].drop_duplicates())
    x = np.arange(len(algorithms))
    bottom = np.zeros(len(algorithms))
    cmap = plt.get_cmap("YlOrRd")
    colors = [cmap(v) for v in np.linspace(0.25, 0.9, len(ERROR_LABELS))]

    for band_idx, label in enumerate(ERROR_LABELS):
        heights = []
        for algorithm in algorithms:
            working = _working(df[df["algorithm"] == algorithm])
            error_bands = pd.cut(
                working["abs_control_error_pct"],
                bins=ERROR_BINS,
                labels=ERROR_LABELS,
                include_lowest=True,
                right=False,
            )
            shares = error_bands.value_counts(normalize=True).reindex(ERROR_LABELS, fill_value=0.0) * 100.0
            heights.append(shares[label])
        ax.bar(x, heights, bottom=bottom, color=colors[band_idx], label=label)
        bottom += np.array(heights)

    ax.set_xticks(x)
    ax.set_xticklabels(algorithms)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Working-Time Share (%)")
    ax.set_title("Fig. 12 Style: Absolute Error Bands")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="|Error| band", loc="upper right")
    path = output_dir / "fig12_absolute_error_bands.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _plot_fig13(df: pd.DataFrame, output_dir: Path) -> Path:
    algorithms = list(df["algorithm"].drop_duplicates())
    fig, axes = plt.subplots(len(algorithms), 1, figsize=(12.5, 4.4 * len(algorithms)), sharex=True, constrained_layout=True)
    if len(algorithms) == 1:
        axes = [axes]

    for ax, algorithm in zip(axes, algorithms):
        working = _working(df[df["algorithm"] == algorithm])
        daily = working.groupby(["date", "hour"], as_index=False).agg(
            cooling_kw=("cooling_kw", "mean"),
            control_error_pct=("control_error_pct", "mean"),
            target_cooling_kw=("target_cooling_kw", "mean"),
        )
        pivot = daily.pivot(index="hour", columns="date", values="cooling_kw").sort_index()
        for date in pivot.columns:
            ax.plot(pivot.index, pivot[date], color=COLORS[algorithm], alpha=0.08, linewidth=1.0)

        hourly = daily.groupby("hour", as_index=False).agg(
            mean_cooling_kw=("cooling_kw", "mean"),
            mean_target_kw=("target_cooling_kw", "mean"),
            mean_error_pct=("control_error_pct", "mean"),
        )

        ax.plot(hourly["hour"], hourly["mean_cooling_kw"], color=COLORS[algorithm], linewidth=2.5, label=f"{algorithm} mean cooling")
        ax.plot(hourly["hour"], hourly["mean_target_kw"], color="black", linestyle="--", linewidth=1.6, label="Target cooling")
        ax.set_ylabel("Cooling Load (kW)")
        ax.set_title(f"Fig. 13 Style: {algorithm} Hourly Average Cooling Profile")
        ax.grid(alpha=0.25)

        ax2 = ax.twinx()
        ax2.plot(hourly["hour"], hourly["mean_error_pct"], color="#b22222", linewidth=1.4, label="Mean signed control error")
        ax2.axhline(0.0, color="#b22222", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.set_ylabel("Mean Signed Error (%)", color="#b22222")
        ax2.tick_params(axis="y", colors="#b22222")

        handles = [
            Line2D([0], [0], color=COLORS[algorithm], lw=2.5, label=f"{algorithm} mean cooling"),
            Line2D([0], [0], color="black", lw=1.6, linestyle="--", label="Target cooling"),
            Line2D([0], [0], color="#b22222", lw=1.4, label="Mean signed control error"),
        ]
        ax.legend(handles=handles, loc="upper right")

    axes[-1].set_xlabel("Hour of Day")
    axes[-1].set_xticks(range(8, 19))
    path = output_dir / "fig13_hourly_average_cooling_profile.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _plot_fig14(df: pd.DataFrame, output_dir: Path) -> Path:
    algorithms = list(df["algorithm"].drop_duplicates())
    fig, axes = plt.subplots(len(algorithms), 1, figsize=(14, 4.8 * len(algorithms)), constrained_layout=True)
    if len(algorithms) == 1:
        axes = [axes]

    for ax, algorithm in zip(axes, algorithms):
        algo_df = df[df["algorithm"] == algorithm].copy()
        chosen_dates = _choose_five_working_days(algo_df)
        subset = _working(algo_df)
        subset = subset[subset["date"].isin(chosen_dates)].copy()

        ax.fill_between(subset["analysis_time"], 23.0, 27.0, color="#2ca02c", alpha=0.08, label="Comfort band")
        ax.plot(subset["analysis_time"], subset["t_in"], color=COLORS[algorithm], linewidth=1.7, label="Indoor temperature")
        ax.plot(subset["analysis_time"], subset["Thermostat"], color=COLORS[algorithm], linestyle="--", linewidth=1.4, label="Thermostat setpoint")
        ax.plot(subset["analysis_time"], subset["t_out"], color="gray", linewidth=1.0, alpha=0.7, label="Outdoor temperature")
        ax.set_ylabel("Temperature (C)")
        ax.set_title(f"Fig. 14 Style: {algorithm} Temperature Profile Across {len(chosen_dates)} Working Days")
        ax.grid(alpha=0.25)

        ax2 = ax.twinx()
        ax2.step(
            subset["analysis_time"],
            subset["target_reduction"] * 100.0,
            where="post",
            color="black",
            alpha=0.35,
            linewidth=1.2,
            label="Target reduction",
        )
        ax2.set_ylabel("Target Reduction (%)")
        ax2.set_ylim(-1, 35)

        handles = [
            Line2D([0], [0], color=COLORS[algorithm], lw=1.7, label="Indoor temperature"),
            Line2D([0], [0], color=COLORS[algorithm], lw=1.4, linestyle="--", label="Thermostat setpoint"),
            Line2D([0], [0], color="gray", lw=1.0, label="Outdoor temperature"),
            Patch(facecolor="#2ca02c", alpha=0.08, label="23-27 C comfort band"),
            Line2D([0], [0], color="black", lw=1.2, alpha=0.35, label="Target reduction (%)"),
        ]
        ax.legend(handles=handles, loc="upper left")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))

    axes[-1].set_xlabel("Time")
    path = output_dir / "fig14_five_day_temperature_profile.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _write_outputs(df: pd.DataFrame, output_dir: Path, metadata: dict) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, medians, hourly, bands = _summary_metrics(df)

    data_csv = output_dir / "analysis_data.csv"
    metrics_csv = output_dir / "metrics.csv"
    medians_csv = output_dir / "median_signed_control_error_by_signal.csv"
    hourly_csv = output_dir / "hourly_mean_profiles.csv"
    bands_csv = output_dir / "error_band_shares.csv"

    df.to_csv(data_csv, index=False)
    metrics.to_csv(metrics_csv, index=False)
    medians.to_csv(medians_csv, index=False)
    hourly.to_csv(hourly_csv, index=False)
    bands.to_csv(bands_csv, index=False)

    outputs = {
        "analysis_data": str(data_csv.resolve()),
        "metrics": str(metrics_csv.resolve()),
        "medians": str(medians_csv.resolve()),
        "hourly_profiles": str(hourly_csv.resolve()),
        "error_band_shares": str(bands_csv.resolve()),
        "fig11": str(_plot_fig11(df, output_dir).resolve()),
        "fig12": str(_plot_fig12(df, output_dir).resolve()),
        "fig13": str(_plot_fig13(df, output_dir).resolve()),
        "fig14": str(_plot_fig14(df, output_dir).resolve()),
    }
    (output_dir / "metadata.json").write_text(json.dumps({"metadata": metadata, "outputs": outputs}, indent=2), encoding="utf-8")
    return outputs


def _make_ep_agent(world: System) -> Agent:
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


def _load_policy(algorithm: str, model_path: Path):
    if algorithm == "DQN":
        args = DQNArgs()
        policy = DQNPolicy(OBS_SPACE, ACTION_SPACE, constfn(args.learning_rate), args=args)
    elif algorithm == "PPO":
        args = PPOArgs()
        policy = PPOPolicy(OBS_SPACE, ACTION_SPACE, constfn(args.learning_rate), args=args, optimizer_class=args.optimizer_class)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    state_dict = torch.load(model_path, map_location="cpu")
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy


def _ppo_select_action(policy, state: torch.Tensor, deterministic: bool) -> tuple[int, float | None, float | None]:
    with torch.no_grad():
        pi_features, vf_features = policy.features_extractor.extract_features(state)
        latent_pi = policy.mlp_extractor.policy_net(pi_features)
        dist = policy._get_action_dist_from_latent(latent_pi)
        if deterministic:
            action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        latent_vf = policy.mlp_extractor.value_net(vf_features)
        value = policy.value_network(latent_vf)
    return int(action.cpu().item()), float(value.squeeze().cpu().item()), float(log_prob.squeeze().cpu().item())


def _dqn_select_action(policy, state: torch.Tensor) -> int:
    with torch.no_grad():
        action = policy(state)
    return int(action.cpu().item())


def _normalize_state(algorithm: str, state_raw: list[float]) -> np.ndarray:
    cfg = ALGO_CONFIG[algorithm]
    return (np.asarray(state_raw, dtype=np.float32) - cfg.normalize_mean) / cfg.normalize_std


def _evaluate_saved_policy(algorithm: str, run_dir: Path, output_dir: Path, deterministic: bool) -> Path:
    model_path = run_dir / "final-model.pth"
    world = System(
        building=str(IDF_FILE),
        weather=str(EPW_FILE),
        report="tmp/ooep-report-paper-repro",
        repeat=False,
    ).add("logging:progress")
    ep_para = _make_ep_agent(world)
    policy = _load_policy(algorithm, model_path)
    cfg = ALGO_CONFIG[algorithm]

    rows: list[dict] = []
    current_setpoint = cfg.initial_setpoint

    @world.on(Event.Ref("end_zone_timestep_after_zone_reporting", include_warmup=False))
    def _(_event):
        nonlocal current_setpoint
        try:
            ts = world["wallclock:calendar"].value
            obs = ep_para.observe()
        except Exception:
            return

        obs_dict = {key: float(obs[key]) for key in INTER_OBS_VARS + ENERGY_VARS}
        slot_time = pd.Timestamp(ts).round("10min")
        signal = _paper_signal(slot_time)
        state_raw = [obs_dict[name] for name in INTER_OBS_VARS] + [signal]
        state = torch.tensor(_normalize_state(algorithm, state_raw), dtype=torch.float32)

        if algorithm == "DQN":
            action = _dqn_select_action(policy, state)
            value = None
            logprob = None
        else:
            action, value, logprob = _ppo_select_action(policy, state, deterministic=deterministic)

        current_setpoint = max(23.0, min(27.0, current_setpoint + (action - 1) * 0.5))
        ep_para.action.value = {"Thermostat": current_setpoint}

        cooling_energy = sum(obs_dict[name] for name in ENERGY_VARS)
        baseline_i = _baseline_for_slot(slot_time)
        actual_reduction = (baseline_i - cooling_energy) / baseline_i
        target_reduction = _target_reduction(signal)
        reward = cfg.reward_offset - abs(actual_reduction - target_reduction) * 10.0

        row = {
            "day_of_week": slot_time.weekday(),
            "Working time": _is_working_time(slot_time),
            "Time": slot_time,
            "Thermostat": current_setpoint,
            "rewards": reward,
            "actions": action,
            "actual_reduction": actual_reduction,
            "baseline_i": baseline_i,
            "signal": signal,
            "cooling_energy": cooling_energy,
            "slot_label": slot_time.strftime("%H:%M"),
        }
        if value is not None:
            row["values"] = value
        if logprob is not None:
            row["logprobs"] = logprob
        for key, value_i in obs_dict.items():
            row[key] = value_i
        rows.append(row)

    world.start().wait()

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{algorithm.lower()}_deterministic_eval.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def _audit_checklist() -> pd.DataFrame:
    rows = [
        {
            "item": "1. baseline cooling profile construction",
            "status": "FAIL",
            "evidence": "Dynamic-target scripts hardcode baseline_i=20000 instead of using Data/Day_mean.csv, so target cooling profile is flat rather than time-varying.",
        },
        {
            "item": "2. external signal schedule alignment with timestamps",
            "status": "FAIL",
            "evidence": "Signal windows use <=13 and <=16, which incorrectly include the 13:00-13:59 and 16:00-16:59 hours.",
        },
        {
            "item": "3. working-hours filtering",
            "status": "PASS",
            "evidence": "Working time is filtered to weekdays with 08:00 <= t < 19:00, matching the paper setup and giving 1518 August working timesteps.",
        },
        {
            "item": "4. cooling target computation from baseline",
            "status": "FAIL",
            "evidence": "Target reduction is applied to a constant baseline instead of the daily baseline profile, so Fig. 13 target cooling is mathematically inconsistent with the paper.",
        },
        {
            "item": "5. signed control error formula",
            "status": "PASS",
            "evidence": "The reproduced analysis uses 100 * (actual_reduction - target_reduction), which matches the paper’s signed control-error definition.",
        },
        {
            "item": "6. absolute control error binning",
            "status": "PASS",
            "evidence": "The reproduction uses the requested bands 0-5, 5-10, 10-15, 15-20, >20.",
        },
        {
            "item": "7. hourly aggregation logic",
            "status": "FAIL",
            "evidence": "The original comparison helper averaged by 10-minute slot rather than by hour, while Fig. 13 is explicitly hourly.",
        },
        {
            "item": "8. weekday-only extraction for the 5-day plots",
            "status": "PASS",
            "evidence": "The reproduction selects consecutive working days only, not weekends.",
        },
        {
            "item": "9. thermostat clipping to 23-27C",
            "status": "PASS",
            "evidence": "Both DQN and PPO setpoint updates are clipped to the 23-27 C band.",
        },
        {
            "item": "10. action-to-setpoint mapping",
            "status": "FAIL",
            "evidence": "DQN training path applies control before epsilon-greedy override and then mutates the setpoint a second time, so the logged setpoint is not the actual applied action.",
        },
        {
            "item": "11. observation normalization",
            "status": "PASS",
            "evidence": "All required observations plus the external signal are normalized before policy inference, although DQN and PPO use different normalization constants.",
        },
        {
            "item": "12. callback timing in EnergyPlus",
            "status": "FAIL",
            "evidence": "The callback logs current-step cooling and temperatures together with the newly issued setpoint, so thermostat traces are one control step ahead of the observed load.",
        },
        {
            "item": "13. use of same weather/building/simulation month as paper",
            "status": "PASS",
            "evidence": "The code uses Small office-1A-Long.idf, USA_FL_Miami.722020_TMY2.epw, August 1-31, and 6 timesteps/hour.",
        },
        {
            "item": "14. whether evaluation uses deterministic policy or exploratory policy",
            "status": "FAIL",
            "evidence": "DQN saved results come from epsilon-greedy rollouts; PPO saved results are sampled from a categorical policy instead of using deterministic argmax evaluation.",
        },
        {
            "item": "15. whether results are averaged over all August working timesteps only or all timesteps",
            "status": "PASS",
            "evidence": "Current summary metrics match the user’s reported values only when averaged over August working timesteps.",
        },
    ]
    return pd.DataFrame(rows)


def _compare_to_current(metrics: pd.DataFrame) -> pd.DataFrame:
    current = pd.DataFrame(
        [
            {
                "algorithm": "DQN",
                "current_mean_reward": 8.922022,
                "current_mean_abs_control_error_pct": 10.779769,
                "current_pct_abs_error_le_5": 29.11726,
                "current_pct_abs_error_le_10": 60.474308,
                "current_mean_cooling_kw": 16.936462,
            },
            {
                "algorithm": "PPO",
                "current_mean_reward": -0.219784,
                "current_mean_abs_control_error_pct": 17.197830,
                "current_pct_abs_error_le_5": 17.98419,
                "current_pct_abs_error_le_10": 38.998682,
                "current_mean_cooling_kw": 18.723951,
            },
        ]
    )
    return metrics.merge(current, on="algorithm", how="left")


def _compare_to_paper(metrics: pd.DataFrame, medians: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algorithm in metrics["algorithm"]:
        metric_row = metrics[metrics["algorithm"] == algorithm].iloc[0]
        median_30 = medians[(medians["algorithm"] == algorithm) & (medians["signal_group"] == "30%")]["median_signed_control_error_pct"].iloc[0]
        paper = PAPER_EXPECTATIONS[algorithm]
        rows.append(
            {
                "algorithm": algorithm,
                "mean_signed_control_error_pct": metric_row["mean_signed_control_error_pct"],
                "paper_reference": paper,
                "median_30_pct_signal": median_30,
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Forensic reproduction of the BuildingGym dynamic-target paper evaluation.")
    parser.add_argument("--dqn-run", default=str(DEFAULT_DQN_RUN), help="DQN run directory.")
    parser.add_argument("--ppo-run", default=str(DEFAULT_PPO_RUN), help="PPO run directory.")
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "Figures" / f"dynamic-target-repro-{datetime.now().strftime('%Y%m%d-%H%M%S')}"),
        help="Root directory for all reproduction outputs.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    dqn_run = Path(args.dqn_run)
    ppo_run = Path(args.ppo_run)

    audit = _audit_checklist()
    audit_path = output_root / "audit_checklist.csv"
    audit.to_csv(audit_path, index=False)

    current_df = pd.concat(
        [
            _prepare_results_dataframe(dqn_run / "final-results.csv", "DQN", signal_mode="logged", baseline_mode="logged", working_mode="logged"),
            _prepare_results_dataframe(ppo_run / "final-results.csv", "PPO", signal_mode="logged", baseline_mode="logged", working_mode="logged"),
        ],
        ignore_index=True,
    )
    current_dir = output_root / "stage0_current_saved_results"
    current_outputs = _write_outputs(
        current_df,
        current_dir,
        metadata={
            "stage": "stage0_current_saved_results",
            "description": "Direct analysis of the user’s saved DQN/PPO result CSVs with the logged signals and logged baseline values.",
            "inputs": {"dqn_run": str(dqn_run.resolve()), "ppo_run": str(ppo_run.resolve())},
        },
    )
    current_metrics, current_medians, _, _ = _summary_metrics(current_df)
    _compare_to_current(current_metrics).to_csv(current_dir / "comparison_to_user_current.csv", index=False)
    _compare_to_paper(current_metrics, current_medians).to_json(current_dir / "comparison_to_paper.json", orient="records", indent=2)

    paper_offline_df = pd.concat(
        [
            _prepare_results_dataframe(dqn_run / "final-results.csv", "DQN", signal_mode="paper", baseline_mode="paper", working_mode="paper"),
            _prepare_results_dataframe(ppo_run / "final-results.csv", "PPO", signal_mode="paper", baseline_mode="paper", working_mode="paper"),
        ],
        ignore_index=True,
    )
    paper_offline_dir = output_root / "stage1_offline_paper_reaggregation"
    paper_offline_outputs = _write_outputs(
        paper_offline_df,
        paper_offline_dir,
        metadata={
            "stage": "stage1_offline_paper_reaggregation",
            "description": "Same trajectories as the saved runs, but with paper-correct signal windows, Day_mean baseline profile, paper working-hour filter, and hourly aggregation.",
            "inputs": {"dqn_run": str(dqn_run.resolve()), "ppo_run": str(ppo_run.resolve())},
        },
    )
    paper_metrics, paper_medians, _, _ = _summary_metrics(paper_offline_df)
    _compare_to_current(paper_metrics).to_csv(paper_offline_dir / "comparison_to_user_current.csv", index=False)
    _compare_to_paper(paper_metrics, paper_medians).to_json(paper_offline_dir / "comparison_to_paper.json", orient="records", indent=2)

    deterministic_dir = output_root / "stage2_deterministic_policy_eval"
    dqn_eval_csv = _evaluate_saved_policy("DQN", dqn_run, deterministic_dir, deterministic=True)
    ppo_eval_csv = _evaluate_saved_policy("PPO", ppo_run, deterministic_dir, deterministic=True)
    deterministic_df = pd.concat(
        [
            _prepare_results_dataframe(dqn_eval_csv, "DQN", signal_mode="paper", baseline_mode="paper", working_mode="paper"),
            _prepare_results_dataframe(ppo_eval_csv, "PPO", signal_mode="paper", baseline_mode="paper", working_mode="paper"),
        ],
        ignore_index=True,
    )
    deterministic_outputs = _write_outputs(
        deterministic_df,
        deterministic_dir,
        metadata={
            "stage": "stage2_deterministic_policy_eval",
            "description": "Fresh EnergyPlus reevaluation of the saved policies with deterministic action selection, paper-correct signal windows, and Day_mean baseline profile.",
            "inputs": {
                "dqn_model": str((dqn_run / 'final-model.pth').resolve()),
                "ppo_model": str((ppo_run / 'final-model.pth').resolve()),
            },
        },
    )
    deterministic_metrics, deterministic_medians, _, _ = _summary_metrics(deterministic_df)
    _compare_to_current(deterministic_metrics).to_csv(deterministic_dir / "comparison_to_user_current.csv", index=False)
    _compare_to_paper(deterministic_metrics, deterministic_medians).to_json(deterministic_dir / "comparison_to_paper.json", orient="records", indent=2)

    manifest = {
        "audit_checklist": str(audit_path.resolve()),
        "stage0_current_saved_results": current_outputs,
        "stage1_offline_paper_reaggregation": paper_offline_outputs,
        "stage2_deterministic_policy_eval": deterministic_outputs,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Audit checklist: {audit_path.resolve()}")
    print("\nStage 0: current saved results")
    print(current_metrics.to_string(index=False))
    print("\nStage 1: offline paper reaggregation")
    print(paper_metrics.to_string(index=False))
    print("\nStage 2: deterministic policy reevaluation")
    print(deterministic_metrics.to_string(index=False))
    print(f"\nOutput root: {output_root.resolve()}")


if __name__ == "__main__":
    main()
