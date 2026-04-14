from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from benchmark_config import FROZEN_ENVIRONMENT
from rl.util.dynamic_target import align_control_timestamp, baseline_for_timestamp, is_working_time, signal_for_timestamp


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
        "mean_signed_control_error_pct": "within about +/-2%",
        "pct_abs_error_le_5": "about 38%",
        "pct_abs_error_le_10": "about 63%",
        "median_30_pct_signal": "about -1%",
    },
    "PPO": {
        "mean_signed_control_error_pct": "around 6%",
        "pct_abs_error_le_5": "about 30%",
        "pct_abs_error_le_10": "about 50%",
        "qualitative": "worse than DQN, but still sensible in Figs. 11-14",
    },
}


def _float_from_any(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    return float(text) if text else np.nan


def prepare_analysis_dataframe(csv_path: str | Path, algorithm: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()
    df["algorithm"] = algorithm
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df[df["Time"].notna()].copy()

    for column in df.columns:
        if column in {"Time", "algorithm"}:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].map(_float_from_any)

    df["slot_time"] = df["Time"].map(align_control_timestamp)
    df["signal_eval"] = df["slot_time"].map(signal_for_timestamp)
    df["baseline_eval"] = df["slot_time"].map(baseline_for_timestamp)
    df["working_eval"] = df["slot_time"].map(is_working_time)
    df["cooling_kw"] = df["cooling_energy"].astype(float) / 1000.0
    df["target_reduction"] = df["signal_eval"] * 0.3
    df["actual_reduction_eval"] = (df["baseline_eval"] - df["cooling_energy"].astype(float)) / df["baseline_eval"]
    df["control_error_pct"] = 100.0 * (df["actual_reduction_eval"] - df["target_reduction"])
    df["abs_control_error_pct"] = df["control_error_pct"].abs()
    df["target_cooling_kw"] = df["baseline_eval"] * (1.0 - df["target_reduction"]) / 1000.0
    df["analysis_time"] = df["slot_time"]
    df["date"] = df["analysis_time"].dt.date
    df["hour"] = df["analysis_time"].dt.hour
    if "Next_Thermostat" not in df.columns:
        df["Next_Thermostat"] = df["Thermostat"]
    return df


def working_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["working_eval"]].copy()


def summarize_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics_rows = []
    median_rows = []
    band_rows = []
    hourly_rows = []

    for algorithm, algo_df in df.groupby("algorithm"):
        working = working_rows(algo_df)
        metrics_rows.append(
            {
                "algorithm": algorithm,
                "mean_reward": working["rewards"].mean(),
                "mean_signed_control_error_pct": working["control_error_pct"].mean(),
                "mean_abs_control_error_pct": working["abs_control_error_pct"].mean(),
                "pct_abs_error_le_5": (working["abs_control_error_pct"] <= 5).mean() * 100.0,
                "pct_abs_error_le_10": (working["abs_control_error_pct"] <= 10).mean() * 100.0,
                "mean_cooling_kw": working["cooling_kw"].mean(),
            }
        )

        for label, signal_value in SIGNAL_GROUPS:
            subset = working if signal_value is None else working[np.isclose(working["signal_eval"], signal_value)]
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
        band_shares = error_bands.value_counts(normalize=True).reindex(ERROR_LABELS, fill_value=0.0) * 100.0
        for label in ERROR_LABELS:
            band_rows.append(
                {
                    "algorithm": algorithm,
                    "error_band": label,
                    "pct_working_time": band_shares[label],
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
    hourly = pd.concat(hourly_rows, ignore_index=True) if hourly_rows else pd.DataFrame()
    bands = pd.DataFrame(band_rows).reset_index(drop=True)
    return metrics, medians, hourly, bands


def candidate_validation_score(metric_row: pd.Series | dict[str, Any]) -> float:
    row = metric_row if isinstance(metric_row, dict) else metric_row.to_dict()
    return (
        -float(row["mean_abs_control_error_pct"])
        - 0.25 * abs(float(row["mean_signed_control_error_pct"]))
        + 0.05 * float(row["pct_abs_error_le_10"])
        + 0.025 * float(row["pct_abs_error_le_5"])
    )


def paper_comparison_table(metrics: pd.DataFrame, medians: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, metric_row in metrics.iterrows():
        algorithm = metric_row["algorithm"]
        median_30 = medians[
            (medians["algorithm"] == algorithm) & (medians["signal_group"] == "30%")
        ]["median_signed_control_error_pct"].iloc[0]
        rows.append(
            {
                "algorithm": algorithm,
                "mean_signed_control_error_pct": metric_row["mean_signed_control_error_pct"],
                "mean_abs_control_error_pct": metric_row["mean_abs_control_error_pct"],
                "pct_abs_error_le_5": metric_row["pct_abs_error_le_5"],
                "pct_abs_error_le_10": metric_row["pct_abs_error_le_10"],
                "median_30_pct_signal": median_30,
                "paper_reference": json.dumps(PAPER_EXPECTATIONS[algorithm]),
            }
        )
    return pd.DataFrame(rows)


def choose_five_working_days(df: pd.DataFrame) -> list:
    dates = list(dict.fromkeys(working_rows(df).sort_values("analysis_time")["date"].tolist()))
    return dates[:5]


def plot_fig11(df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    base_positions = np.arange(len(SIGNAL_GROUPS))
    algorithms = list(df["algorithm"].drop_duplicates())
    offsets = np.linspace(-0.18, 0.18, len(algorithms))
    handles = []

    for idx, algorithm in enumerate(algorithms):
        algo_df = working_rows(df[df["algorithm"] == algorithm])
        grouped = []
        for _, signal_value in SIGNAL_GROUPS:
            series = algo_df["control_error_pct"].dropna() if signal_value is None else algo_df.loc[
                np.isclose(algo_df["signal_eval"], signal_value),
                "control_error_pct",
            ].dropna()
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
        handles.append(Patch(facecolor=COLORS[algorithm], alpha=0.68, label=algorithm))

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(base_positions)
    ax.set_xticklabels([label for label, _ in SIGNAL_GROUPS])
    ax.set_ylabel("Signed Control Error (%)")
    ax.set_title("Fig. 11 Style: Signed Control Error by Signal Group")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=handles, loc="upper right")
    path = output_dir / "fig11_signed_control_error_boxplots.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_fig12(df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    algorithms = list(df["algorithm"].drop_duplicates())
    x = np.arange(len(algorithms))
    bottom = np.zeros(len(algorithms))
    cmap = plt.get_cmap("YlOrRd")
    colors = [cmap(v) for v in np.linspace(0.25, 0.9, len(ERROR_LABELS))]

    for band_idx, label in enumerate(ERROR_LABELS):
        heights = []
        for algorithm in algorithms:
            working = working_rows(df[df["algorithm"] == algorithm])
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


def plot_fig13(df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    algorithms = list(df["algorithm"].drop_duplicates())
    fig, axes = plt.subplots(len(algorithms), 1, figsize=(12.5, 4.4 * len(algorithms)), sharex=True, constrained_layout=True)
    if len(algorithms) == 1:
        axes = [axes]

    for ax, algorithm in zip(axes, algorithms):
        working = working_rows(df[df["algorithm"] == algorithm])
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


def plot_fig14(df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    algorithms = list(df["algorithm"].drop_duplicates())
    fig, axes = plt.subplots(len(algorithms), 1, figsize=(14, 4.8 * len(algorithms)), constrained_layout=True)
    if len(algorithms) == 1:
        axes = [axes]

    for ax, algorithm in zip(axes, algorithms):
        algo_df = df[df["algorithm"] == algorithm].copy()
        chosen_dates = choose_five_working_days(algo_df)
        subset = working_rows(algo_df)
        subset = subset[subset["date"].isin(chosen_dates)].copy()

        ax.fill_between(subset["analysis_time"], FROZEN_ENVIRONMENT.thermostat_min_c, FROZEN_ENVIRONMENT.thermostat_max_c, color="#2ca02c", alpha=0.08, label="Comfort band")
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


def write_paper_outputs(df: pd.DataFrame, output_dir: str | Path, metadata: dict[str, Any] | None = None) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, medians, hourly, bands = summarize_metrics(df)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    medians.to_csv(output_dir / "median_signed_control_error_by_signal.csv", index=False)
    hourly.to_csv(output_dir / "hourly_mean_profiles.csv", index=False)
    bands.to_csv(output_dir / "error_band_shares.csv", index=False)
    df.to_csv(output_dir / "analysis_data.csv", index=False)
    paper_comparison_table(metrics, medians).to_csv(output_dir / "comparison_to_paper.csv", index=False)

    outputs = {
        "analysis_data": str((output_dir / "analysis_data.csv").resolve()),
        "metrics": str((output_dir / "metrics.csv").resolve()),
        "medians": str((output_dir / "median_signed_control_error_by_signal.csv").resolve()),
        "hourly_profiles": str((output_dir / "hourly_mean_profiles.csv").resolve()),
        "error_band_shares": str((output_dir / "error_band_shares.csv").resolve()),
        "comparison_to_paper": str((output_dir / "comparison_to_paper.csv").resolve()),
        "fig11": str(plot_fig11(df, output_dir).resolve()),
        "fig12": str(plot_fig12(df, output_dir).resolve()),
        "fig13": str(plot_fig13(df, output_dir).resolve()),
        "fig14": str(plot_fig14(df, output_dir).resolve()),
    }
    payload = {"metadata": metadata or {}, "outputs": outputs}
    (output_dir / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return outputs
