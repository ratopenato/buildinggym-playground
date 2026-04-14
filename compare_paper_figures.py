from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


RUN_PATTERNS = {
    "DQN": "EnergyGym-dqn-v1*",
    "PPO": "EnergyGym-ppo-v1*",
}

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


def _float_from_any(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if text.lower() in {"true", "false"}:
        return np.nan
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


def _pick_latest_run(algorithm: str) -> Path:
    paths = [
        path for path in Path("Archive results").glob(RUN_PATTERNS[algorithm])
        if path.is_dir()
    ]
    if not paths:
        raise FileNotFoundError(f"No run directory found for {algorithm}")
    return max(paths, key=lambda path: path.stat().st_mtime)


def _pick_results_csv(run_dir: Path) -> Path:
    final_csv = run_dir / "final-results.csv"
    if final_csv.exists():
        return final_csv

    scored = []
    for path in run_dir.glob("*-results.csv"):
        stem = path.stem
        if stem == "final-results":
            continue
        prefix = stem.rsplit("-results", 1)[0]
        try:
            score = float(prefix)
        except ValueError:
            continue
        scored.append((score, path))

    if scored:
        return max(scored, key=lambda item: item[0])[1]

    raise FileNotFoundError(f"No results CSV found in {run_dir}")


def _resolve_run_csv(run_arg: str | None, algorithm: str) -> tuple[Path, Path]:
    if run_arg is None:
        run_dir = _pick_latest_run(algorithm)
        return run_dir, _pick_results_csv(run_dir)

    path = Path(run_arg)
    if path.is_file():
        return path.parent, path
    if path.is_dir():
        return path, _pick_results_csv(path)
    raise FileNotFoundError(f"Could not resolve run path: {run_arg}")


def _prepare_dataframe(path: Path, algorithm: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()
    df["algorithm"] = algorithm

    if "Time" not in df.columns:
        raise ValueError(f"{path} does not contain a 'Time' column")

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df[df["Time"].notna()].copy()

    if "Working time" in df.columns:
        df["Working time"] = df["Working time"].map(_bool_from_any)
    else:
        df["Working time"] = False

    for column in df.columns:
        if column in {"Time", "Working time", "algorithm"}:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].map(_float_from_any)

    if "signal" not in df.columns:
        df["signal"] = 0.5
    df["signal"] = df["signal"].fillna(0.5).round(2)

    if "baseline_i" not in df.columns:
        df["baseline_i"] = 20000.0
    df["baseline_i"] = df["baseline_i"].fillna(20000.0)

    df["target_reduction"] = 0.3 * df["signal"]
    df["control_error_pct"] = 100.0 * (df["actual_reduction"] - df["target_reduction"])
    df["abs_control_error_pct"] = df["control_error_pct"].abs()
    df["cooling_kw"] = df["cooling_energy"] / 1000.0
    df["target_cooling_kw"] = df["baseline_i"] * (1.0 - df["target_reduction"]) / 1000.0
    df["date"] = df["Time"].dt.date
    df["time_slot"] = df["Time"].dt.round("10min").dt.strftime("%H:%M")
    df["time_key"] = pd.to_datetime(df["time_slot"], format="%H:%M", errors="coerce")

    return df


def _working(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["Working time"]].copy()


def _mean_profile(df: pd.DataFrame, value_col: str) -> pd.Series:
    profile = _working(df).groupby("time_slot")[value_col].mean()
    time_index = pd.to_datetime(profile.index, format="%H:%M")
    return profile.iloc[np.argsort(time_index)]


def _pivot_daily(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    working = _working(df)
    pivot = working.pivot_table(
        index="time_slot",
        columns="date",
        values=value_col,
        aggfunc="mean",
    )
    time_index = pd.to_datetime(pivot.index, format="%H:%M")
    return pivot.iloc[np.argsort(time_index)]


def _choose_working_dates(df: pd.DataFrame, days: int) -> list:
    dates = list(dict.fromkeys(_working(df)["date"].tolist()))
    return dates[:days]


def _plot_fig11_boxplot(datasets: dict[str, pd.DataFrame], output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    base_positions = np.arange(len(SIGNAL_GROUPS))
    offsets = np.linspace(-0.18, 0.18, len(datasets))

    legend_handles = []
    for alg_idx, (algorithm, df) in enumerate(datasets.items()):
        working = _working(df)
        grouped = []
        for _, signal_value in SIGNAL_GROUPS:
            if signal_value is None:
                series = working["control_error_pct"].dropna()
            else:
                series = working.loc[
                    np.isclose(working["signal"], signal_value),
                    "control_error_pct",
                ].dropna()
            grouped.append(series.to_numpy())

        box = ax.boxplot(
            grouped,
            positions=base_positions + offsets[alg_idx],
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        for patch in box["boxes"]:
            patch.set(facecolor=COLORS[algorithm], alpha=0.65)
        for key in ("whiskers", "caps"):
            for line in box[key]:
                line.set(color=COLORS[algorithm], linewidth=1.0)
        legend_handles.append(Patch(facecolor=COLORS[algorithm], label=algorithm, alpha=0.65))

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(base_positions)
    ax.set_xticklabels([label for label, _ in SIGNAL_GROUPS])
    ax.set_ylabel("Control Error (%)")
    ax.set_title("Fig. 11 Style: Control Error by Reduction Signal")
    ax.legend(handles=legend_handles, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    path = output_dir / "fig11_control_error_boxplot.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_fig12_error_groups(datasets: dict[str, pd.DataFrame], output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    x = np.arange(len(datasets))
    bottom = np.zeros(len(datasets))

    cmap = plt.get_cmap("YlOrRd")
    colors = [cmap(v) for v in np.linspace(0.25, 0.9, len(ERROR_LABELS))]

    for bin_idx, (label, color) in enumerate(zip(ERROR_LABELS, colors)):
        heights = []
        for df in datasets.values():
            working = _working(df).copy()
            bins = pd.cut(
                working["abs_control_error_pct"],
                bins=ERROR_BINS,
                labels=ERROR_LABELS,
                include_lowest=True,
                right=False,
            )
            shares = bins.value_counts(normalize=True).reindex(ERROR_LABELS, fill_value=0.0) * 100.0
            heights.append(shares.iloc[bin_idx])
        ax.bar(x, heights, bottom=bottom, color=color, label=label)
        bottom += np.array(heights)

    ax.set_xticks(x)
    ax.set_xticklabels(list(datasets.keys()))
    ax.set_ylabel("Working-Time Share (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Fig. 12 Style: Time Share by Absolute Control Error")
    ax.legend(title="Absolute Error", loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    path = output_dir / "fig12_error_group_percentages.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_fig13_cooling_profile(datasets: dict[str, pd.DataFrame], output_dir: Path) -> Path:
    fig, axes = plt.subplots(
        len(datasets),
        1,
        figsize=(13, 4.5 * len(datasets)),
        sharex=True,
        constrained_layout=True,
    )
    if len(datasets) == 1:
        axes = [axes]

    for ax, (algorithm, df) in zip(axes, datasets.items()):
        pivot = _pivot_daily(df, "cooling_kw")
        mean_cooling = pivot.mean(axis=1)
        target_profile = _mean_profile(df, "target_cooling_kw").reindex(mean_cooling.index)
        error_profile = _mean_profile(df, "control_error_pct").reindex(mean_cooling.index)
        x = pd.to_datetime(mean_cooling.index, format="%H:%M")

        for date in pivot.columns:
            ax.plot(x, pivot[date], color=COLORS[algorithm], alpha=0.08, linewidth=1.0)

        ax.plot(x, mean_cooling, color=COLORS[algorithm], linewidth=2.5, label=f"{algorithm} mean cooling")
        ax.plot(x, target_profile, color="black", linestyle="--", linewidth=1.6, label="Target cooling")
        ax.set_ylabel("Cooling Load (kW)")
        ax.set_title(f"Fig. 13 Style: {algorithm} Daily Average Cooling Profile")
        ax.grid(alpha=0.25)

        ax2 = ax.twinx()
        ax2.plot(x, error_profile, color="#b22222", linewidth=1.5, label="Mean control error")
        ax2.set_ylabel("Mean Error (%)", color="#b22222")
        ax2.tick_params(axis="y", colors="#b22222")
        ax2.axhline(0.0, color="#b22222", linestyle=":", linewidth=1.0, alpha=0.6)

        handles = [
            Line2D([0], [0], color=COLORS[algorithm], lw=2.5, label=f"{algorithm} mean cooling"),
            Line2D([0], [0], color="black", lw=1.6, linestyle="--", label="Target cooling"),
            Line2D([0], [0], color="#b22222", lw=1.5, label="Mean control error"),
        ]
        ax.legend(handles=handles, loc="upper right")

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1].set_xlabel("Time of Day")

    path = output_dir / "fig13_hourly_average_cooling_profile.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_fig14_temperature_profile(
    datasets: dict[str, pd.DataFrame],
    output_dir: Path,
    days: int,
) -> Path:
    fig, axes = plt.subplots(
        len(datasets),
        1,
        figsize=(14, 4.8 * len(datasets)),
        sharex=False,
        constrained_layout=True,
    )
    if len(datasets) == 1:
        axes = [axes]

    for ax, (algorithm, df) in zip(axes, datasets.items()):
        chosen_dates = _choose_working_dates(df, days)
        subset = _working(df)
        subset = subset[subset["date"].isin(chosen_dates)].copy()

        ax.fill_between(
            subset["Time"],
            23,
            27,
            color="#2ca02c",
            alpha=0.08,
            label="Comfort band",
        )
        ax.plot(subset["Time"], subset["t_in"], color=COLORS[algorithm], linewidth=1.7, label="Indoor temperature")
        ax.plot(
            subset["Time"],
            subset["Thermostat"],
            color=COLORS[algorithm],
            linestyle="--",
            linewidth=1.4,
            label="Thermostat setpoint",
        )
        ax.plot(subset["Time"], subset["t_out"], color="gray", linewidth=1.0, alpha=0.6, label="Outdoor temperature")
        ax.set_ylabel("Temperature (C)")
        ax.set_title(f"Fig. 14 Style: {algorithm} Indoor Temperature Across {len(chosen_dates)} Working Days")
        ax.grid(alpha=0.25)

        ax2 = ax.twinx()
        ax2.step(
            subset["Time"],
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

    path = output_dir / "fig14_indoor_temperature_profile.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _build_summary(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for algorithm, df in datasets.items():
        working = _working(df)
        rows.append(
            {
                "algorithm": algorithm,
                "mean_reward": working["rewards"].mean(),
                "mean_abs_control_error_pct": working["abs_control_error_pct"].mean(),
                "pct_abs_error_le_5": (working["abs_control_error_pct"] <= 5).mean() * 100.0,
                "pct_abs_error_le_10": (working["abs_control_error_pct"] <= 10).mean() * 100.0,
                "mean_cooling_kw": working["cooling_kw"].mean(),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Generate paper-style PPO vs DQN comparison plots from BuildingGym results.",
    )
    parser.add_argument("--dqn-run", help="Path to a DQN run directory or results CSV.")
    parser.add_argument("--ppo-run", help="Path to a PPO run directory or results CSV.")
    parser.add_argument(
        "--output-dir",
        help="Directory to write figures into. Defaults to Figures/paper-compare-<timestamp>.",
    )
    parser.add_argument(
        "--working-days",
        type=int,
        default=5,
        help="Number of working days to show in the Fig. 14 style plot.",
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else Path("Figures") / f"paper-compare-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved = {}
    datasets = {}
    for algorithm, run_arg in (("DQN", args.dqn_run), ("PPO", args.ppo_run)):
        run_dir, csv_path = _resolve_run_csv(run_arg, algorithm)
        resolved[algorithm] = {
            "run_dir": str(run_dir.resolve()),
            "results_csv": str(csv_path.resolve()),
        }
        datasets[algorithm] = _prepare_dataframe(csv_path, algorithm)

    outputs = {
        "fig11": str(_plot_fig11_boxplot(datasets, output_dir).resolve()),
        "fig12": str(_plot_fig12_error_groups(datasets, output_dir).resolve()),
        "fig13": str(_plot_fig13_cooling_profile(datasets, output_dir).resolve()),
        "fig14": str(_plot_fig14_temperature_profile(datasets, output_dir, args.working_days).resolve()),
    }

    summary = _build_summary(datasets)
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    outputs["summary"] = str(summary_path.resolve())

    metadata = {
        "inputs": resolved,
        "outputs": outputs,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved comparison plots to {output_dir.resolve()}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
