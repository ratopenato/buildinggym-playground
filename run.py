from __future__ import annotations

import argparse
import json
import logging
import math
import threading
import time
import traceback
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.lines import Line2D
from gymnasium.spaces import Discrete
from stable_baselines3.common.callbacks import BaseCallback

from benchmark.dynamic_benchmark import (
    ALGORITHM_CONFIGS,
    INTER_OBS_VARS,
    DynamicDQNEnv,
    DynamicPPOEnv,
    make_ep_agent,
    make_ep_world,
)
from rl.dqn.dqn import DQN
from rl.dqn.dqn_para import Args as DQNArgs
from rl.dqn.network import policy_network as DQNPolicy
from rl.ppo.network import policy_network as PPOPolicy
from rl.ppo.ppo import PPO
from rl.ppo.ppo_para import Args as PPOArgs
from rl.util.run_artifacts import save_run_artifacts


# Centralized settings for plotting, buffers, logging, and output paths.
CONFIG: dict[str, Any] = {
    "comfort_band_c": (20.0, 26.0),
    "rolling_step_window": 500,
    "callback_buffer_maxlen": 1000,
    "power_rolling_window": 15,
    "reward_smoothing_window": 20,
    "learning_curve_smoothing_window": 5,
    "dashboard_refresh_seconds": 0.5,
    "matplotlib_pause_seconds": 0.01,
    "poll_sleep_seconds": 0.25,
    "control_timestep_minutes": 10.0,
    "occupancy_shade_color": "#f6e58d",
    "occupancy_shade_alpha": 0.18,
    "episode_boundary_color": "#9e9e9e",
    "episode_boundary_alpha": 0.65,
    "episode_boundary_linestyle": "--",
    "action_colors": {
        0: "tab:blue",
        1: "tab:orange",
        2: "tab:green",
        3: "tab:red",
        4: "tab:purple",
    },
    "action_labels": {
        0: "Setpoint -0.5C",
        1: "Hold setpoint",
        2: "Setpoint +0.5C",
    },
    "report_root": "tmp/live_dashboards",
    "summary_path": "building_rl_summary.png",
    "episode_log_paths": {
        "ppo": "episode_log_ppo.csv",
        "dqn": "episode_log_dqn.csv",
    },
}


logger = logging.getLogger("buildinggym.live")


def _interactive_matplotlib() -> bool:
    """Return True when matplotlib is using an interactive backend."""
    return "agg" not in plt.get_backend().lower()


def parse_args() -> argparse.Namespace:
    """Parse the single-script runner arguments."""
    parser = argparse.ArgumentParser(description="Run BuildingGym PPO/DQN with live dashboards and summary plots.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override the repo's total_epoch setting.")
    parser.add_argument("--algo", choices=["ppo", "dqn", "both"], default="both")
    parser.add_argument("--rollout-only", action="store_true", help="Run one episode per selected agent without training.")
    parser.add_argument("--seed", type=int, default=None, help="Optional shared seed override.")
    parser.add_argument("--window-steps", type=int, default=CONFIG["rolling_step_window"])
    parser.add_argument("--buffer-maxlen", type=int, default=CONFIG["callback_buffer_maxlen"])
    return parser.parse_args()


def _safe_float(value: Any) -> float:
    """Convert values to float where possible and return NaN otherwise."""
    if value is None:
        return float("nan")
    try:
        if pd.isna(value):
            return float("nan")
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return float("nan")


def _nan_series(values: list[float]) -> np.ndarray:
    """Create a float numpy array from a list of scalar values."""
    if not values:
        return np.asarray([], dtype=float)
    return np.asarray([_safe_float(value) for value in values], dtype=float)


def _rolling_mean(values: list[float], window: int) -> np.ndarray:
    """Compute a simple rolling mean with a fixed-size window."""
    arr = _nan_series(values)
    if arr.size == 0:
        return arr
    series = pd.Series(arr)
    return series.rolling(window=window, min_periods=1).mean().to_numpy()


def _json_default(value: Any) -> Any:
    """Serialize pandas timestamps and numpy values in step logs."""
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)


def _json_to_dict(value: Any) -> dict[str, Any]:
    """Best-effort conversion for raw JSON payload strings stored in step logs."""
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    if isinstance(value, float) and math.isnan(value):
        return {}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _match_key(payload: dict[str, Any], includes: tuple[str, ...], excludes: tuple[str, ...] = ()) -> str | None:
    """Find a payload key using flexible substring matching."""
    for key in payload.keys():
        lowered = str(key).lower()
        if any(term in lowered for term in includes) and not any(term in lowered for term in excludes):
            return key
    return None


def _coerce_series(values: list[Any]) -> np.ndarray:
    """Convert a list of values to numeric numpy array with NaN where needed."""
    return np.asarray([_safe_float(value) for value in values], dtype=float)


class RealTimeDashboard:
    """Interactive matplotlib dashboard for one agent."""

    SEARCH_TERMS: dict[str, tuple[str, ...]] = {
        "temperature_c": ("indoor", "zone", "temperature", "t_in"),
        "humidity_pct": ("humidity", "relative_humidity", "rh"),
        "co2_ppm": ("co2", "ppm"),
        "pmv": ("pmv", "thermal_comfort"),
        "setpoint_c": ("setpoint", "thermostat", "next_thermostat"),
        "window_opening": ("window", "window_opening", "window_state"),
        "shading_position": ("shading", "blind", "blind_position", "shade"),
        "occupancy": ("occupancy", "occupant", "occ"),
        "outdoor_temp_c": ("outdoor", "ambient", "external", "t_out", "out"),
        "power_w": ("cooling_energy", "energy_", "power"),
    }

    def __init__(self, agent_name: str, config: dict[str, Any]) -> None:
        self.agent_name = agent_name.upper()
        self.config = config
        self.window_steps = int(config["rolling_step_window"])
        self.comfort_low, self.comfort_high = config["comfort_band_c"]
        plt.ion()
        self.fig, self.axes = plt.subplots(6, 4, figsize=(20, 18), constrained_layout=True)
        manager = getattr(self.fig.canvas, "manager", None)
        if manager is not None and hasattr(manager, "set_window_title"):
            manager.set_window_title(f"{self.agent_name} Dashboard")
        self.fig.suptitle(f"{self.agent_name} Dashboard", fontsize=14)
        self.reward_twin = self.axes[3, 2].twinx()
        self._history: list[dict[str, Any]] = []
        self._last_seen_global_step = 0
        self._episode_boundary_steps: list[int] = []
        self._episode_stats: dict[int, dict[str, float]] = {}
        self._source_keys: dict[str, str] = {}
        self._printed_info_sample = False
        self._first_info_keys: list[str] = []

    def close(self) -> None:
        """Close the dashboard figure."""
        if plt.fignum_exists(self.fig.number):
            plt.close(self.fig)

    def _prepare_axis(self, ax, title: str, ylabel: str = "", xlabel: str = "Step") -> None:
        ax.clear()
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.25)

    def _mark_unavailable(self, ax, title: str, note: str | None = None) -> None:
        self._prepare_axis(ax, title)
        message = "Not available" if not note else f"Not available\n{note}"
        ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    def _searched_note(self, metric_name: str) -> str:
        searched = ", ".join(self.SEARCH_TERMS.get(metric_name, (metric_name,)))
        return f"Searched: {searched}"

    def _plot_line(
        self,
        ax,
        x: np.ndarray,
        y: np.ndarray,
        title: str,
        ylabel: str,
        *,
        color: str = "tab:blue",
        unavailable_note: str | None = None,
    ) -> None:
        if y.size == 0 or np.isnan(y).all():
            self._mark_unavailable(ax, title, unavailable_note)
            return
        self._prepare_axis(ax, title, ylabel)
        ax.plot(x, y, color=color, linewidth=1.5)

    def _plot_step(
        self,
        ax,
        x: np.ndarray,
        y: np.ndarray,
        title: str,
        ylabel: str,
        *,
        color: str = "tab:orange",
        unavailable_note: str | None = None,
    ) -> None:
        if y.size == 0 or np.isnan(y).all():
            self._mark_unavailable(ax, title, unavailable_note)
            return
        self._prepare_axis(ax, title, ylabel)
        ax.step(x, y, where="post", color=color, linewidth=1.5)

    def _log_first_info_payload(self, payload: dict[str, Any]) -> None:
        """Print the first-step info keys/values once so missing panels can be diagnosed."""
        if self._printed_info_sample or not payload:
            return
        self._printed_info_sample = True
        self._first_info_keys = sorted(payload.keys())
        pretty_lines = [f"{key} = {payload[key]}" for key in self._first_info_keys]
        logger.info("%s first-step info dict keys and values:\n%s", self.agent_name, "\n".join(pretty_lines))

    def _resolve_metric(
        self,
        record: dict[str, Any],
        payload: dict[str, Any],
        metric_name: str,
        primary_keys: tuple[str, ...],
        search_terms: tuple[str, ...],
        *,
        exclude_terms: tuple[str, ...] = (),
    ) -> tuple[float, str | None]:
        """Resolve a metric from the cached record first, then raw info-dict fields."""
        for key in primary_keys:
            value = _safe_float(record.get(key))
            if not math.isnan(value):
                return value, key
        matched_key = _match_key(payload, search_terms, exclude_terms)
        if matched_key is not None:
            value = _safe_float(payload.get(matched_key))
            if not math.isnan(value):
                return value, matched_key
        return float("nan"), None

    def _ingest_history(self, records: list[dict[str, Any]]) -> None:
        """Build a visualization-only history without changing callback storage."""
        if not records:
            return

        for record in sorted(records, key=lambda item: _safe_float(item.get("global_step"))):
            global_step = int(_safe_float(record.get("global_step")))
            if global_step <= self._last_seen_global_step:
                continue

            payload = _json_to_dict(record.get("raw_info_json"))
            self._log_first_info_payload(payload)

            episode = int(_safe_float(record.get("episode"))) if not math.isnan(_safe_float(record.get("episode"))) else 1
            reward = _safe_float(record.get("reward"))
            action = _safe_float(record.get("action"))

            temperature_c, temp_source = self._resolve_metric(
                record,
                payload,
                "temperature_c",
                ("temperature_c",),
                self.SEARCH_TERMS["temperature_c"],
            )
            humidity_pct, humidity_source = self._resolve_metric(
                record,
                payload,
                "humidity_pct",
                ("humidity_pct",),
                self.SEARCH_TERMS["humidity_pct"],
            )
            co2_ppm, co2_source = self._resolve_metric(
                record,
                payload,
                "co2_ppm",
                ("co2_ppm",),
                self.SEARCH_TERMS["co2_ppm"],
            )
            pmv, pmv_source = self._resolve_metric(
                record,
                payload,
                "pmv",
                ("pmv",),
                self.SEARCH_TERMS["pmv"],
            )
            setpoint_c, setpoint_source = self._resolve_metric(
                record,
                payload,
                "setpoint_c",
                ("setpoint_c",),
                self.SEARCH_TERMS["setpoint_c"],
            )
            window_opening, window_source = self._resolve_metric(
                record,
                payload,
                "window_opening",
                ("window_opening",),
                self.SEARCH_TERMS["window_opening"],
            )
            shading_position, shading_source = self._resolve_metric(
                record,
                payload,
                "shading_position",
                ("shading_position",),
                self.SEARCH_TERMS["shading_position"],
            )
            occupancy, occupancy_source = self._resolve_metric(
                record,
                payload,
                "occupancy",
                ("occupancy",),
                self.SEARCH_TERMS["occupancy"],
            )
            outdoor_temp_c, outdoor_source = self._resolve_metric(
                record,
                payload,
                "outdoor_temp_c",
                ("outdoor_temp_c",),
                self.SEARCH_TERMS["outdoor_temp_c"],
            )
            power_w, power_source = self._resolve_metric(
                record,
                payload,
                "power_w",
                ("power_w",),
                self.SEARCH_TERMS["power_w"],
            )
            if math.isnan(power_w) and "cooling_energy" in payload:
                power_w = _safe_float(payload.get("cooling_energy"))
                power_source = "cooling_energy"

            for metric_name, source in (
                ("temperature_c", temp_source),
                ("humidity_pct", humidity_source),
                ("co2_ppm", co2_source),
                ("pmv", pmv_source),
                ("setpoint_c", setpoint_source),
                ("window_opening", window_source),
                ("shading_position", shading_source),
                ("occupancy", occupancy_source),
                ("outdoor_temp_c", outdoor_source),
                ("power_w", power_source),
            ):
                if source is not None and metric_name not in self._source_keys:
                    self._source_keys[metric_name] = source

            step_energy_kwh = 0.0
            if not math.isnan(power_w):
                step_energy_kwh = power_w * float(self.config["control_timestep_minutes"]) / 60.0 / 1000.0

            prev_energy = self._history[-1]["global_cumulative_energy_kwh"] if self._history else 0.0
            prev_reward = self._history[-1]["global_cumulative_reward"] if self._history else 0.0

            if self._history and episode != self._history[-1]["episode"]:
                self._episode_boundary_steps.append(global_step)

            compact = {
                "global_step": global_step,
                "episode": episode,
                "reward": reward,
                "action": action,
                "temperature_c": temperature_c,
                "humidity_pct": humidity_pct,
                "co2_ppm": co2_ppm,
                "pmv": pmv,
                "setpoint_c": setpoint_c,
                "window_opening": window_opening,
                "shading_position": shading_position,
                "occupancy": occupancy,
                "outdoor_temp_c": outdoor_temp_c,
                "power_w": power_w,
                "power_kw": power_w / 1000.0 if not math.isnan(power_w) else float("nan"),
                "step_energy_kwh": step_energy_kwh,
                "global_cumulative_energy_kwh": prev_energy + step_energy_kwh,
                "global_cumulative_reward": prev_reward + (0.0 if math.isnan(reward) else reward),
            }
            self._history.append(compact)
            self._last_seen_global_step = global_step

            stats = self._episode_stats.setdefault(
                episode,
                {
                    "energy_kwh": 0.0,
                    "temp_sum": 0.0,
                    "temp_count": 0.0,
                    "inside_count": 0.0,
                    "outside_count": 0.0,
                    "reward": 0.0,
                    "step_count": 0.0,
                    "start_step": float(global_step),
                    "end_step": float(global_step),
                },
            )
            stats["energy_kwh"] += step_energy_kwh
            stats["reward"] += 0.0 if math.isnan(reward) else reward
            stats["step_count"] += 1.0
            stats["end_step"] = float(global_step)
            if not math.isnan(temperature_c):
                stats["temp_sum"] += temperature_c
                stats["temp_count"] += 1.0
                inside = self.comfort_low <= temperature_c <= self.comfort_high
                if inside:
                    stats["inside_count"] += 1.0
                else:
                    stats["outside_count"] += 1.0

    def _window_history(self) -> list[dict[str, Any]]:
        return self._history[-self.window_steps :]

    def _draw_episode_boundaries(self, ax, x_values: np.ndarray) -> None:
        if x_values.size == 0:
            return
        x_min = float(np.nanmin(x_values))
        x_max = float(np.nanmax(x_values))
        for boundary in self._episode_boundary_steps:
            if x_min <= boundary <= x_max:
                ax.axvline(
                    boundary,
                    color=self.config["episode_boundary_color"],
                    alpha=float(self.config["episode_boundary_alpha"]),
                    linestyle=self.config["episode_boundary_linestyle"],
                    linewidth=1.0,
                )

    def _shade_occupancy(self, ax, history: list[dict[str, Any]]) -> None:
        if not history:
            return
        start_step: int | None = None
        for item in history:
            occupied = _safe_float(item.get("occupancy")) > 0.5
            step = int(item["global_step"])
            if occupied and start_step is None:
                start_step = step
            if not occupied and start_step is not None:
                ax.axvspan(
                    start_step,
                    step,
                    color=self.config["occupancy_shade_color"],
                    alpha=float(self.config["occupancy_shade_alpha"]),
                    lw=0,
                )
                start_step = None
        if start_step is not None:
            ax.axvspan(
                start_step,
                int(history[-1]["global_step"]),
                color=self.config["occupancy_shade_color"],
                alpha=float(self.config["occupancy_shade_alpha"]),
                lw=0,
            )

    def _current_violation_streak(self, episode: int) -> int:
        streak = 0
        for item in reversed(self._history):
            if int(item["episode"]) != episode:
                break
            temperature = _safe_float(item.get("temperature_c"))
            if math.isnan(temperature):
                continue
            if self.comfort_low <= temperature <= self.comfort_high:
                break
            streak += 1
        return streak

    def _episode_arrays(
        self,
        episode_numbers: list[int],
        episode_returns: list[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        episodes = np.asarray([int(value) for value in episode_numbers], dtype=float) if episode_numbers else np.asarray([], dtype=float)
        if episodes.size == 0:
            empty = np.asarray([], dtype=float)
            return empty, empty, empty, empty, empty

        energy = []
        mean_temp = []
        inside_pct = []
        reward_total = []
        end_steps = []
        for idx, episode in enumerate(episodes.astype(int)):
            stats = self._episode_stats.get(episode, {})
            energy.append(_safe_float(stats.get("energy_kwh")))
            temp_count = _safe_float(stats.get("temp_count"))
            mean_temp.append(
                _safe_float(stats.get("temp_sum")) / temp_count if temp_count and not math.isnan(temp_count) else float("nan")
            )
            step_count = _safe_float(stats.get("step_count"))
            inside_count = _safe_float(stats.get("inside_count"))
            inside_pct.append(
                inside_count / step_count * 100.0 if step_count and not math.isnan(step_count) else float("nan")
            )
            reward_total.append(_safe_float(episode_returns[idx]) if idx < len(episode_returns) else _safe_float(stats.get("reward")))
            end_steps.append(_safe_float(stats.get("end_step")))

        return (
            episodes,
            np.asarray(energy, dtype=float),
            np.asarray(mean_temp, dtype=float),
            np.asarray(inside_pct, dtype=float),
            np.asarray(reward_total, dtype=float),
        )

    def refresh(
        self,
        records: list[dict[str, Any]],
        episode_numbers: list[int],
        episode_returns: list[float],
        policy_losses: list[float],
        value_losses: list[float],
        epsilon_points: list[float],
    ) -> None:
        """Refresh all dashboard panels using the latest buffered records."""
        if not records:
            return

        self._ingest_history(records)
        recent = self._window_history()
        if not recent:
            return

        x = _coerce_series([record["global_step"] for record in recent])
        temp = _coerce_series([record.get("temperature_c") for record in recent])
        outdoor_temp = _coerce_series([record.get("outdoor_temp_c") for record in recent])
        humidity = _coerce_series([record.get("humidity_pct") for record in recent])
        co2 = _coerce_series([record.get("co2_ppm") for record in recent])
        pmv = _coerce_series([record.get("pmv") for record in recent])
        setpoint = _coerce_series([record.get("setpoint_c") for record in recent])
        window_state = _coerce_series([record.get("window_opening") for record in recent])
        shading_state = _coerce_series([record.get("shading_position") for record in recent])
        actuator_action = _coerce_series([record.get("action") for record in recent])
        cumulative_energy = _coerce_series([record.get("global_cumulative_energy_kwh") for record in recent])
        power_kw = _coerce_series([record.get("power_kw") for record in recent])
        rolling_power_kw = _rolling_mean(list(power_kw), int(self.config["power_rolling_window"]))
        occupancy = _coerce_series([record.get("occupancy") for record in recent])
        reward = _coerce_series([record.get("reward") for record in recent])
        reward_smoothed = _rolling_mean(list(reward), int(self.config["reward_smoothing_window"]))
        cumulative_reward = _coerce_series([record.get("global_cumulative_reward") for record in recent])
        episode_idx = np.asarray(episode_numbers, dtype=float) if episode_numbers else np.asarray([], dtype=float)
        episode_ret = _coerce_series(episode_returns)
        policy_loss_arr = _coerce_series(policy_losses)
        value_loss_arr = _coerce_series(value_losses)
        epsilon_arr = _coerce_series(epsilon_points)
        episode_numbers_arr, episode_energy_arr, episode_mean_temp_arr, episode_inside_pct_arr, episode_reward_arr = self._episode_arrays(
            episode_numbers,
            episode_returns,
        )
        episode_reward_smooth = _rolling_mean(list(episode_reward_arr), int(self.config["learning_curve_smoothing_window"]))

        axes = self.axes
        self.reward_twin.clear()

        # Row 1: IEQ
        if temp.size and not np.isnan(temp).all():
            self._prepare_axis(axes[0, 0], "Zone Air Temperature", "Temperature (C)")
            axes[0, 0].fill_between(x, self.comfort_low, self.comfort_high, color="tab:green", alpha=0.12)
            axes[0, 0].plot(x, temp, color="tab:red", linewidth=1.5)
            if outdoor_temp.size and not np.isnan(outdoor_temp).all():
                axes[0, 0].plot(x, outdoor_temp, color="tab:gray", linewidth=1.2, linestyle="--", label="Outdoor")
            current = recent[-1]
            current_episode = int(current["episode"])
            current_temp = _safe_float(current.get("temperature_c"))
            current_stats = self._episode_stats.get(current_episode, {})
            axes[0, 0].text(
                0.98,
                0.98,
                "\n".join(
                    [
                        f"Indoor: {current_temp:.2f} C" if not math.isnan(current_temp) else "Indoor: n/a",
                        f"Streak: {self._current_violation_streak(current_episode)}",
                        f"Violations: {int(_safe_float(current_stats.get('outside_count')))}",
                    ]
                ),
                transform=axes[0, 0].transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.7, edgecolor="none"),
            )
            if axes[0, 0].lines:
                axes[0, 0].legend(loc="upper left", fontsize=8)
            self._draw_episode_boundaries(axes[0, 0], x)
        else:
            self._mark_unavailable(axes[0, 0], "Zone Air Temperature", self._searched_note("temperature_c"))
        self._plot_line(
            axes[0, 1],
            x,
            humidity,
            "Relative Humidity",
            "Humidity (%)",
            color="tab:blue",
            unavailable_note=self._searched_note("humidity_pct"),
        )
        self._draw_episode_boundaries(axes[0, 1], x)
        self._plot_line(
            axes[0, 2],
            x,
            co2,
            "CO2 Concentration",
            "CO2 (ppm)",
            color="tab:purple",
            unavailable_note=self._searched_note("co2_ppm"),
        )
        self._draw_episode_boundaries(axes[0, 2], x)
        self._plot_line(
            axes[0, 3],
            x,
            pmv,
            "PMV / Comfort",
            "PMV",
            color="tab:brown",
            unavailable_note=self._searched_note("pmv"),
        )
        self._draw_episode_boundaries(axes[0, 3], x)

        # Row 2: Actuators
        self._plot_step(axes[1, 0], x, setpoint, "HVAC Setpoint", "Setpoint (C)", color="tab:orange")
        self._draw_episode_boundaries(axes[1, 0], x)
        self._plot_step(
            axes[1, 1],
            x,
            window_state,
            "Window Opening",
            "State",
            color="tab:cyan",
            unavailable_note=self._searched_note("window_opening"),
        )
        self._draw_episode_boundaries(axes[1, 1], x)
        self._plot_step(
            axes[1, 2],
            x,
            shading_state,
            "Shading / Blind",
            "Position",
            color="tab:olive",
            unavailable_note=self._searched_note("shading_position"),
        )
        self._draw_episode_boundaries(axes[1, 2], x)
        if actuator_action.size and not np.isnan(actuator_action).all():
            self._prepare_axis(axes[1, 3], "Other Actuator / Action", "Action")
            unique_actions = sorted({int(value) for value in actuator_action if not math.isnan(value)})
            for action_value in unique_actions:
                color = self.config["action_colors"].get(action_value, "tab:gray")
                axes[1, 3].axhspan(action_value - 0.5, action_value + 0.5, color=color, alpha=0.08)
            axes[1, 3].step(x, actuator_action, where="post", color="black", linewidth=1.5)
            if unique_actions:
                axes[1, 3].set_yticks(unique_actions)
            legend_handles = []
            legend_labels = []
            for action_value in unique_actions:
                legend_handles.append(Line2D([0], [0], color=self.config["action_colors"].get(action_value, "tab:gray"), lw=4))
                legend_labels.append(self.config["action_labels"].get(action_value, f"Action {action_value}"))
            if legend_handles:
                axes[1, 3].legend(legend_handles, legend_labels, loc="upper right", fontsize=8)
            self._draw_episode_boundaries(axes[1, 3], x)
        else:
            self._mark_unavailable(axes[1, 3], "Other Actuator / Action", "Searched: action")

        # Row 3: Energy
        self._plot_line(axes[2, 0], x, cumulative_energy, "Cumulative Energy", "Energy (kWh)", color="tab:green")
        self._shade_occupancy(axes[2, 0], recent)
        self._draw_episode_boundaries(axes[2, 0], x)
        if episode_numbers_arr.size:
            self._prepare_axis(axes[2, 1], "Total Energy per Episode", "Energy (kWh)", xlabel="Episode")
            axes[2, 1].bar(episode_numbers_arr, episode_energy_arr, color="tab:green", alpha=0.8)
        else:
            self._mark_unavailable(axes[2, 1], "Total Energy per Episode", "Awaiting first completed episode")
        self._plot_line(axes[2, 2], x, power_kw, "Instantaneous Power", "Power (kW)", color="tab:blue")
        self._shade_occupancy(axes[2, 2], recent)
        self._draw_episode_boundaries(axes[2, 2], x)
        self._plot_line(axes[2, 3], x, rolling_power_kw, "Rolling Avg Power", "Power (kW)", color="tab:gray")
        self._shade_occupancy(axes[2, 3], recent)
        self._draw_episode_boundaries(axes[2, 3], x)

        # Row 4: Occupant behavior and rewards
        if occupancy.size and not np.isnan(occupancy).all():
            self._prepare_axis(axes[3, 0], "Occupancy Schedule", "Occupancy")
            axes[3, 0].fill_between(x, 0.0, occupancy, step="post", alpha=0.25, color="tab:blue")
            axes[3, 0].step(x, occupancy, where="post", color="tab:blue", linewidth=1.5)
            self._draw_episode_boundaries(axes[3, 0], x)
        else:
            self._mark_unavailable(axes[3, 0], "Occupancy Schedule")
        if reward.size and not np.isnan(reward).all():
            self._prepare_axis(axes[3, 1], "Reward per Step", "Reward")
            axes[3, 1].plot(x, reward, color="tab:red", alpha=0.35, linewidth=1.0, label="Raw")
            axes[3, 1].plot(x, reward_smoothed, color="tab:red", linewidth=1.8, label="Smoothed")
            axes[3, 1].legend(loc="upper right", fontsize=8)
            self._draw_episode_boundaries(axes[3, 1], x)
        else:
            self._mark_unavailable(axes[3, 1], "Reward per Step")
        if cumulative_reward.size and not np.isnan(cumulative_reward).all():
            self._prepare_axis(axes[3, 2], "Cumulative Reward", "Reward")
            axes[3, 2].plot(x, cumulative_reward, color="tab:green", linewidth=1.8, label="Global cumulative")
            self._draw_episode_boundaries(axes[3, 2], x)
            if episode_numbers_arr.size:
                reward_end_steps = np.asarray(
                    [_safe_float(self._episode_stats.get(int(ep), {}).get("end_step")) for ep in episode_numbers_arr],
                    dtype=float,
                )
                self.reward_twin.plot(
                    reward_end_steps,
                    episode_reward_arr,
                    color="tab:purple",
                    linewidth=1.2,
                    marker="o",
                    label="Episode total",
                )
                self.reward_twin.set_ylabel("Episode total reward", color="tab:purple")
                self.reward_twin.tick_params(axis="y", colors="tab:purple")
            else:
                self.reward_twin.set_ylabel("Episode total reward", color="tab:purple")
        else:
            self._mark_unavailable(axes[3, 2], "Cumulative Reward")
            self.reward_twin.set_ylabel("Episode total reward", color="tab:purple")
        self._mark_unavailable(axes[3, 3], "Occupant-related Signal")

        # Row 5: Training diagnostics
        self._plot_line(axes[4, 0], episode_idx, episode_ret, "Episode Return", "Return", color="tab:blue")
        if policy_loss_arr.size or value_loss_arr.size:
            self._prepare_axis(axes[4, 1], "Loss Diagnostics", "Loss", xlabel="Episode")
            if policy_loss_arr.size and not np.isnan(policy_loss_arr).all():
                axes[4, 1].plot(episode_idx, policy_loss_arr, label="Policy loss", color="tab:red")
            if value_loss_arr.size and not np.isnan(value_loss_arr).all():
                axes[4, 1].plot(episode_idx, value_loss_arr, label="Value loss", color="tab:green")
            if axes[4, 1].lines:
                axes[4, 1].legend(loc="upper right", fontsize=8)
        else:
            self._mark_unavailable(axes[4, 1], "Loss Diagnostics")
        if self.agent_name == "DQN":
            self._plot_line(axes[4, 2], episode_idx, epsilon_arr, "Epsilon", "Exploration", color="tab:purple")
        else:
            self._mark_unavailable(axes[4, 2], "Epsilon")
        self._mark_unavailable(axes[4, 3], "Additional Diagnostic")

        # Row 6: Cross-episode summary
        if episode_numbers_arr.size:
            self._prepare_axis(axes[5, 0], "Episode Energy Summary", "Energy (kWh)", xlabel="Episode")
            axes[5, 0].bar(episode_numbers_arr, episode_energy_arr, color="tab:green", alpha=0.85)

            self._prepare_axis(axes[5, 1], "Mean Zone Temperature per Episode", "Temperature (C)", xlabel="Episode")
            axes[5, 1].fill_between(
                episode_numbers_arr,
                np.full_like(episode_numbers_arr, self.comfort_low, dtype=float),
                np.full_like(episode_numbers_arr, self.comfort_high, dtype=float),
                color="tab:green",
                alpha=0.12,
            )
            axes[5, 1].plot(episode_numbers_arr, episode_mean_temp_arr, color="tab:red", linewidth=1.8, marker="o")

            self._prepare_axis(axes[5, 2], "Comfort Band Compliance", "Percent inside comfort", xlabel="Episode")
            comfort_colors = []
            for pct in episode_inside_pct_arr:
                if math.isnan(pct):
                    comfort_colors.append("tab:gray")
                elif pct > 80.0:
                    comfort_colors.append("tab:green")
                elif pct >= 50.0:
                    comfort_colors.append("tab:orange")
                else:
                    comfort_colors.append("tab:red")
            axes[5, 2].bar(episode_numbers_arr, episode_inside_pct_arr, color=comfort_colors, alpha=0.9)
            axes[5, 2].set_ylim(0, 100)

            self._prepare_axis(axes[5, 3], "Episode Reward Summary", "Total reward", xlabel="Episode")
            axes[5, 3].bar(episode_numbers_arr, episode_reward_arr, color="tab:blue", alpha=0.4)
            axes[5, 3].plot(episode_numbers_arr, episode_reward_smooth, color="tab:blue", linewidth=1.8, marker="o")
        else:
            self._mark_unavailable(axes[5, 0], "Episode Energy Summary", "Awaiting first completed episode")
            self._mark_unavailable(axes[5, 1], "Mean Zone Temperature per Episode", "Awaiting first completed episode")
            self._mark_unavailable(axes[5, 2], "Comfort Band Compliance", "Awaiting first completed episode")
            self._mark_unavailable(axes[5, 3], "Episode Reward Summary", "Awaiting first completed episode")

        latest = recent[-1]
        self.fig.suptitle(
            f"{self.agent_name} Dashboard | step={latest['global_step']} | episode={latest['episode']}",
            fontsize=14,
        )
        self.fig.canvas.draw_idle()


class LivePlotCallback(BaseCallback):
    """Collect per-step env data and feed a rolling dashboard without changing training flow."""

    def __init__(self, agent_name: str, config: dict[str, Any], csv_path: str | Path, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.agent_name = agent_name.lower()
        self.label = agent_name.upper()
        self.config = config
        self.csv_path = Path(csv_path)
        self.lock = threading.RLock()
        self.recent_records: deque[dict[str, Any]] = deque(maxlen=int(config["callback_buffer_maxlen"]))
        self.all_records: list[dict[str, Any]] = []
        self.episode_numbers: list[int] = []
        self.episode_returns: list[float] = []
        self.policy_losses: list[float] = []
        self.value_losses: list[float] = []
        self.epsilon_points: list[float] = []
        self._poll_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._last_seen_rows = 0
        self._global_step = 0
        self._episode_number = 1
        self._episode_step = 0
        self._episode_cumulative_reward = 0.0
        self._episode_cumulative_energy_kwh = 0.0
        self._episode_has_new_data = False
        self._last_policy_loss_idx = 0
        self._last_value_loss_idx = 0

    def _on_step(self) -> bool:
        """Required by SB3 BaseCallback; rollout collection is env-driven here."""
        return True

    def _on_training_start(self) -> None:
        """Start a lightweight poller that tails env.sensor_dic while training runs."""
        self._stop_event.clear()
        self._poll_thread = threading.Thread(target=self._poll_env, name=f"{self.label}-dashboard", daemon=True)
        self._poll_thread.start()

    def _on_rollout_end(self) -> None:
        """Flush any pending rows and finalize the just-finished episode."""
        self._ingest_sensor_rows()
        self._finalize_episode()

    def _on_training_end(self) -> None:
        """Stop polling and flush remaining outputs."""
        self.stop()

    def stop(self) -> None:
        """Stop the polling thread and keep the collected histories available."""
        self._stop_event.set()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=2.0)
        self._ingest_sensor_rows()
        self._finalize_episode()

    def export_csv(self) -> Path:
        """Persist the collected per-step log to CSV."""
        with self.lock:
            frame = pd.DataFrame(self.all_records)
        frame.to_csv(self.csv_path, index=False)
        return self.csv_path

    def get_records_frame(self) -> pd.DataFrame:
        """Return all collected step records as a DataFrame."""
        with self.lock:
            return pd.DataFrame(self.all_records)

    def snapshot(
        self,
    ) -> tuple[list[dict[str, Any]], list[int], list[float], list[float], list[float], list[float]]:
        """Return a thread-safe snapshot for the main-thread dashboard renderer."""
        with self.lock:
            return (
                list(self.recent_records),
                list(self.episode_numbers),
                list(self.episode_returns),
                list(self.policy_losses),
                list(self.value_losses),
                list(self.epsilon_points),
            )

    def _poll_env(self) -> None:
        """Poll env.sensor_dic during training so the main thread can render live dashboards."""
        while not self._stop_event.is_set():
            try:
                self._ingest_sensor_rows()
            except Exception as exc:
                logger.debug("%s poller retry after transient error: %s", self.label, exc)
            time.sleep(float(self.config["poll_sleep_seconds"]))

    def _extract_metric(self, payload: dict[str, Any], obs_map: dict[str, Any]) -> dict[str, float]:
        """Map whatever keys the env exposes to standardized dashboard metrics."""
        key_map = {str(key).lower(): key for key in payload.keys()}

        def exact_or_match(*names: str, fallback: Any = float("nan")) -> float:
            for name in names:
                if name in payload:
                    return _safe_float(payload[name])
                lowered = name.lower()
                if lowered in key_map:
                    return _safe_float(payload[key_map[lowered]])
            match = _match_key(payload, tuple(name.lower() for name in names))
            if match is not None:
                return _safe_float(payload[match])
            return _safe_float(fallback)

        temperature_c = exact_or_match("temperature", "indoor_temp", "zone_temperature", fallback=obs_map.get("t_in"))
        humidity_pct = exact_or_match("humidity", "rh", "relative_humidity")
        co2_ppm = exact_or_match("co2", "co2_ppm")
        pmv = exact_or_match("pmv", "thermal_comfort")
        setpoint_c = exact_or_match("setpoint", "thermostat", "next_thermostat", fallback=payload.get("Thermostat"))
        window_opening = exact_or_match("window", "window_opening", "window_state")
        shading_position = exact_or_match("shading", "blind", "blind_position", "shade")
        occupancy = exact_or_match("occupancy", "occupant", "occ", fallback=obs_map.get("occ"))
        outdoor_temp_c = exact_or_match("outdoor_temp", "t_out", fallback=obs_map.get("t_out"))

        power_candidates = []
        if "cooling_energy" in payload:
            power_candidates.append(_safe_float(payload["cooling_energy"]))
        energy_keys = [
            key
            for key in payload.keys()
            if str(key).lower().startswith("energy_") and not math.isnan(_safe_float(payload[key]))
        ]
        if energy_keys:
            power_candidates.append(sum(_safe_float(payload[key]) for key in energy_keys))
        power_w = next((value for value in power_candidates if not math.isnan(value)), float("nan"))

        return {
            "temperature_c": temperature_c,
            "humidity_pct": humidity_pct,
            "co2_ppm": co2_ppm,
            "pmv": pmv,
            "setpoint_c": setpoint_c,
            "window_opening": window_opening,
            "shading_position": shading_position,
            "occupancy": occupancy,
            "outdoor_temp_c": outdoor_temp_c,
            "power_w": power_w,
        }

    def _ingest_sensor_rows(self) -> None:
        """Append newly observed env rows into the rolling deque and full history."""
        env = getattr(self.model, "env", None)
        sensor_dic = getattr(env, "sensor_dic", None)
        if sensor_dic is None or len(sensor_dic) == 0:
            return

        with self.lock:
            current_len = len(sensor_dic)
            if current_len < self._last_seen_rows:
                self._last_seen_rows = 0
                self._episode_step = 0
                self._episode_cumulative_reward = 0.0
                self._episode_cumulative_energy_kwh = 0.0

            if current_len == self._last_seen_rows:
                return

            obs_columns = list(getattr(env, "inter_obs_var", []))
            obs_columns.extend(list(getattr(env, "ext_obs_var", []) or []))
            new_rows = sensor_dic.iloc[self._last_seen_rows : current_len].copy()

            for _, row in new_rows.iterrows():
                row_dict = row.to_dict()
                obs_values = [_safe_float(row_dict.get(column, float("nan"))) for column in obs_columns]
                obs_map = {
                    column: row_dict.get(column, float("nan"))
                    for column in getattr(env, "inter_obs_var", [])
                }
                parsed = self._extract_metric(row_dict, obs_map)

                reward = _safe_float(row_dict.get("rewards"))
                self._episode_step += 1
                self._global_step += 1
                self._episode_cumulative_reward += 0.0 if math.isnan(reward) else reward

                power_w = parsed["power_w"]
                power_kw = power_w / 1000.0 if not math.isnan(power_w) else float("nan")
                if not math.isnan(power_w):
                    self._episode_cumulative_energy_kwh += (
                        power_w * float(self.config["control_timestep_minutes"]) / 60.0 / 1000.0
                    )

                record: dict[str, Any] = {
                    "agent": self.label,
                    "episode": self._episode_number,
                    "episode_step": self._episode_step,
                    "global_step": self._global_step,
                    "timestep": row_dict.get("Time"),
                    "reward": reward,
                    "action": _safe_float(row_dict.get("actions")),
                    "episode_cumulative_reward": self._episode_cumulative_reward,
                    "cumulative_energy_kwh": self._episode_cumulative_energy_kwh,
                    "power_kw": power_kw,
                    "power_w": power_w,
                    "temperature_c": parsed["temperature_c"],
                    "humidity_pct": parsed["humidity_pct"],
                    "co2_ppm": parsed["co2_ppm"],
                    "pmv": parsed["pmv"],
                    "setpoint_c": parsed["setpoint_c"],
                    "window_opening": parsed["window_opening"],
                    "shading_position": parsed["shading_position"],
                    "occupancy": parsed["occupancy"],
                    "outdoor_temp_c": parsed["outdoor_temp_c"],
                    "working_time": row_dict.get("Working time"),
                    "raw_info_json": json.dumps(row_dict, default=_json_default),
                    "raw_obs_json": json.dumps(
                        {f"Obs[{idx}]": value for idx, value in enumerate(obs_values)},
                        default=_json_default,
                    ),
                    "epsilon": getattr(self.model, "epsilon", float("nan")),
                }

                for idx, obs_value in enumerate(obs_values):
                    record[f"Obs[{idx}]"] = obs_value

                self.recent_records.append(record)
                self.all_records.append(record)
                self._episode_has_new_data = True

            self._last_seen_rows = current_len

    def _collect_loss_snapshot(self) -> tuple[float, float]:
        """Capture the latest loss values from env-side logs or the SB3 logger."""
        env = getattr(self.model, "env", None)
        p_loss = float("nan")
        v_loss = float("nan")

        p_loss_list = list(getattr(env, "p_loss_list", []) or [])
        v_loss_list = list(getattr(env, "v_loss_list", []) or [])

        new_p = p_loss_list[self._last_policy_loss_idx :]
        new_v = v_loss_list[self._last_value_loss_idx :]
        if new_p:
            p_loss = float(np.mean(new_p))
        if new_v:
            v_loss = float(np.mean(new_v))
        self._last_policy_loss_idx = len(p_loss_list)
        self._last_value_loss_idx = len(v_loss_list)

        logger_values = getattr(getattr(self.model, "logger", None), "name_to_value", {})
        if math.isnan(p_loss):
            p_loss = _safe_float(logger_values.get("train/policy_gradient_loss", logger_values.get("train/loss")))
        if math.isnan(v_loss):
            v_loss = _safe_float(logger_values.get("train/value_loss"))
        return p_loss, v_loss

    def _finalize_episode(self) -> None:
        """Record one episode-level summary point after the rollout ends."""
        if not self._episode_has_new_data:
            return

        episode_return = self._episode_cumulative_reward
        policy_loss, value_loss = self._collect_loss_snapshot()
        epsilon = _safe_float(getattr(self.model, "epsilon", float("nan")))

        with self.lock:
            self.episode_numbers.append(self._episode_number)
            self.episode_returns.append(episode_return)
            self.policy_losses.append(policy_loss)
            self.value_losses.append(value_loss)
            self.epsilon_points.append(epsilon)
            if self.all_records:
                self.all_records[-1]["episode_return"] = episode_return

        logger.info(
            "%s episode %s completed | return=%.4f | epsilon=%s",
            self.label,
            self._episode_number,
            episode_return,
            "n/a" if math.isnan(epsilon) else f"{epsilon:.4f}",
        )

        self._episode_number += 1
        self._episode_step = 0
        self._episode_cumulative_reward = 0.0
        self._episode_cumulative_energy_kwh = 0.0
        self._episode_has_new_data = False


class SummaryPlotter:
    """Build the final post-training comparison figure for PPO and DQN."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def _latest_episode_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty or "episode" not in frame.columns:
            return frame
        latest_episode = frame["episode"].dropna().max()
        return frame[frame["episode"] == latest_episode].copy()

    def _comfort_stats(self, frame: pd.DataFrame) -> tuple[float, float]:
        if frame.empty or "temperature_c" not in frame.columns:
            return float("nan"), float("nan")
        low, high = self.config["comfort_band_c"]
        temperature = pd.to_numeric(frame["temperature_c"], errors="coerce")
        outside = ((temperature < low) | (temperature > high)).fillna(False)
        occupancy = pd.to_numeric(frame.get("occupancy"), errors="coerce")
        occupied = (occupancy > 0.5).fillna(False) if occupancy is not None else pd.Series(False, index=frame.index)
        outside_pct = outside.mean() * 100.0 if len(outside) else float("nan")
        occupied_discomfort = outside[occupied].mean() * 100.0 if occupied.any() else float("nan")
        return outside_pct, occupied_discomfort

    def render(self, results: list[dict[str, Any]], output_path: str | Path) -> Path:
        """Render and save the multi-panel summary comparison figure."""
        output_path = Path(output_path)
        fig = plt.figure(figsize=(20, 18), constrained_layout=True)
        outer = gridspec.GridSpec(4, 2, figure=fig)

        ax_learning = fig.add_subplot(outer[0, 0])
        ieq_grid = outer[0, 1].subgridspec(3, 1)
        ax_temp = fig.add_subplot(ieq_grid[0, 0])
        ax_humidity = fig.add_subplot(ieq_grid[1, 0])
        ax_co2 = fig.add_subplot(ieq_grid[2, 0])

        energy_grid = outer[1, 0].subgridspec(2, 1)
        ax_energy_cum = fig.add_subplot(energy_grid[0, 0])
        ax_energy_inst = fig.add_subplot(energy_grid[1, 0])

        heatmap_grid = outer[1, 1].subgridspec(max(len(results), 1), 1)
        heatmap_axes = [fig.add_subplot(heatmap_grid[idx, 0]) for idx in range(max(len(results), 1))]

        ax_comfort = fig.add_subplot(outer[2, 0])
        ax_reward = fig.add_subplot(outer[2, 1])
        ax_table = fig.add_subplot(outer[3, :])

        summary_rows = []

        for idx, result in enumerate(results):
            label = result["label"]
            color = "tab:blue" if label == "PPO" else "tab:orange"
            episode_numbers = np.asarray(result["callback"].episode_numbers, dtype=float)
            episode_returns = np.asarray(result["callback"].episode_returns, dtype=float)
            smoothed = _rolling_mean(list(episode_returns), int(self.config["learning_curve_smoothing_window"]))

            if episode_numbers.size:
                ax_learning.plot(episode_numbers, episode_returns, alpha=0.3, color=color, label=f"{label} raw")
                ax_learning.plot(episode_numbers, smoothed, linewidth=2.0, color=color, label=f"{label} smoothed")

            frame = result["callback"].get_records_frame()
            latest = self._latest_episode_frame(frame)

            if not latest.empty:
                x = np.arange(len(latest))
                ax_temp.plot(x, pd.to_numeric(latest.get("temperature_c"), errors="coerce"), color=color, label=label)
                ax_humidity.plot(x, pd.to_numeric(latest.get("humidity_pct"), errors="coerce"), color=color, label=label)
                ax_co2.plot(x, pd.to_numeric(latest.get("co2_ppm"), errors="coerce"), color=color, label=label)
                ax_energy_cum.plot(x, pd.to_numeric(latest.get("cumulative_energy_kwh"), errors="coerce"), color=color, label=label)
                ax_energy_inst.plot(x, pd.to_numeric(latest.get("power_kw"), errors="coerce"), color=color, label=label)

                actuator_columns = [
                    column
                    for column in ["setpoint_c", "action", "window_opening", "shading_position"]
                    if column in latest.columns
                ]
                if actuator_columns:
                    heatmap_data = latest[actuator_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy().T
                    im = heatmap_axes[idx].imshow(heatmap_data, aspect="auto", interpolation="nearest", cmap="viridis")
                    heatmap_axes[idx].set_yticks(range(len(actuator_columns)))
                    heatmap_axes[idx].set_yticklabels(actuator_columns)
                    heatmap_axes[idx].set_title(f"{label} Actuator Heatmap")
                    heatmap_axes[idx].set_xlabel("Timestep")
                    fig.colorbar(im, ax=heatmap_axes[idx], fraction=0.02, pad=0.02)
                else:
                    heatmap_axes[idx].text(0.5, 0.5, "No actuator channels", ha="center", va="center")
                    heatmap_axes[idx].set_title(f"{label} Actuator Heatmap")
                    heatmap_axes[idx].set_xticks([])
                    heatmap_axes[idx].set_yticks([])

            outside_pct, occupied_discomfort = self._comfort_stats(latest)
            total_energy = float(pd.to_numeric(latest.get("cumulative_energy_kwh"), errors="coerce").dropna().max()) if not latest.empty else float("nan")
            mean_return = float(np.nanmean(episode_returns)) if episode_returns.size else float("nan")
            std_return = float(np.nanstd(episode_returns)) if episode_returns.size else float("nan")
            best_return = float(np.nanmax(episode_returns)) if episode_returns.size else float("nan")
            total_reward = float(pd.to_numeric(frame.get("reward"), errors="coerce").fillna(0.0).sum()) if not frame.empty else float("nan")

            summary_rows.append(
                {
                    "Agent": label,
                    "Mean return": mean_return,
                    "Std": std_return,
                    "Total energy (kWh)": total_energy,
                    "Comfort violation (%)": outside_pct,
                    "Best return": best_return,
                    "Occupied discomfort (%)": occupied_discomfort,
                    "Total reward": total_reward,
                }
            )

        low, high = self.config["comfort_band_c"]
        ax_learning.set_title("Learning Curves")
        ax_learning.set_xlabel("Episode")
        ax_learning.set_ylabel("Episode Return")
        ax_learning.grid(alpha=0.25)
        ax_learning.legend(loc="best")

        ax_temp.set_title("Temperature Comparison")
        ax_temp.axhspan(low, high, color="tab:green", alpha=0.12)
        ax_temp.set_ylabel("Temperature (C)")
        ax_temp.grid(alpha=0.25)
        ax_temp.legend(loc="best")

        for ax, title, ylabel in (
            (ax_humidity, "Humidity Comparison", "Humidity (%)"),
            (ax_co2, "CO2 Comparison", "CO2 (ppm)"),
            (ax_energy_cum, "Cumulative Energy", "Energy (kWh)"),
            (ax_energy_inst, "Instantaneous Power", "Power (kW)"),
        ):
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Timestep")
            ax.grid(alpha=0.25)
            if ax.lines:
                ax.legend(loc="best")
            else:
                ax.text(0.5, 0.5, "Not available", ha="center", va="center", transform=ax.transAxes)

        comfort_labels = [row["Agent"] for row in summary_rows]
        comfort_values = [row["Comfort violation (%)"] for row in summary_rows]
        occupied_values = [row["Occupied discomfort (%)"] for row in summary_rows]
        x = np.arange(len(summary_rows))
        width = 0.35
        ax_comfort.bar(x - width / 2, comfort_values, width=width, label="Outside comfort")
        ax_comfort.bar(x + width / 2, occupied_values, width=width, label="Occupied discomfort")
        ax_comfort.set_xticks(x)
        ax_comfort.set_xticklabels(comfort_labels)
        ax_comfort.set_ylabel("Percent")
        ax_comfort.set_title("Comfort Violation Summary")
        ax_comfort.grid(axis="y", alpha=0.25)
        ax_comfort.legend(loc="best")

        reward_values = [row["Total reward"] for row in summary_rows]
        ax_reward.bar(comfort_labels, reward_values, color=["tab:blue", "tab:orange"][: len(summary_rows)])
        ax_reward.set_title("Reward Decomposition")
        ax_reward.set_ylabel("Total reward")
        ax_reward.grid(axis="y", alpha=0.25)
        ax_reward.text(
            0.02,
            0.95,
            "Reward components unavailable in env info; showing total reward only.",
            transform=ax_reward.transAxes,
            va="top",
            fontsize=9,
        )

        ax_table.axis("off")
        if summary_rows:
            table_frame = pd.DataFrame(summary_rows)
            cell_text = [
                [
                    row["Agent"],
                    f"{row['Mean return']:.3f}" if not math.isnan(row["Mean return"]) else "n/a",
                    f"{row['Std']:.3f}" if not math.isnan(row["Std"]) else "n/a",
                    f"{row['Total energy (kWh)']:.3f}" if not math.isnan(row["Total energy (kWh)"]) else "n/a",
                    f"{row['Comfort violation (%)']:.2f}" if not math.isnan(row["Comfort violation (%)"]) else "n/a",
                    f"{row['Best return']:.3f}" if not math.isnan(row["Best return"]) else "n/a",
                ]
                for row in summary_rows
            ]
            table = ax_table.table(
                cellText=cell_text,
                colLabels=[
                    "Agent",
                    "Mean episode return",
                    "Std",
                    "Total energy (kWh)",
                    "Comfort violation (%)",
                    "Best episode return",
                ],
                loc="center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.6)
        ax_table.set_title("Statistical Summary Table")

        fig.suptitle("Building RL Training Summary", fontsize=16)
        fig.savefig(output_path, dpi=220)
        return output_path


def _build_args(algo: str, cli_args: argparse.Namespace) -> Any:
    """Create algorithm args from the repo defaults and apply CLI overrides."""
    if algo == "ppo":
        args = PPOArgs()
    else:
        args = DQNArgs()
    if cli_args.timesteps is not None:
        args.total_epoch = cli_args.timesteps
    if cli_args.seed is not None:
        args.seed = cli_args.seed
    return args


def make_env(algo: str, algo_args: Any, report_dir: str | Path):
    """Recreate the existing BuildingGym env stack without changing its setup."""
    world = make_ep_world(report_dir)
    ep_agent = make_ep_agent(world)
    env_cls = DynamicPPOEnv if algo == "ppo" else DynamicDQNEnv
    return env_cls(
        "Small office-1A-Long.idf",
        "USA_FL_Miami.722020_TMY2.epw",
        world,
        ep_agent,
        Discrete(3),
        algo_args,
        inter_obs_var=INTER_OBS_VARS,
        ext_obs_var=["signal"],
        algo_config=ALGORITHM_CONFIGS[algo],
    )


def _algorithm_label(algo: str) -> str:
    return algo.upper()


def _make_model(algo: str, env, algo_args: Any, run_name: str):
    """Instantiate the existing PPO or DQN model classes with unchanged training calls."""
    if algo == "ppo":
        model = PPO(
            PPOPolicy,
            env,
            algo_args,
            run_name,
            policy_kwargs={"optimizer_class": algo_args.optimizer_class},
        )
    else:
        model = DQN(
            DQNPolicy,
            env,
            algo_args,
            run_name,
            policy_kwargs={"optimizer_class": algo_args.optimizer_class},
        )
    env.setup(algo=model)
    return model


def _run_rollout_only(model, env, callback: LivePlotCallback, algo: str) -> float:
    """Execute one env episode without training while still collecting dashboard data."""
    callback.init_callback(model)
    callback.on_training_start(locals(), globals())
    callback.on_rollout_start()
    if algo == "ppo":
        env.run(train=False, deterministic=False)
    else:
        env.run(epsilon=0.0, train=False, deterministic=False)
    callback.update_locals({"env": env, "model": model})
    callback.on_rollout_end()
    callback.on_training_end()
    working = env.sensor_dic["Working time"] if getattr(env, "sensor_dic", None) is not None else []
    if getattr(env, "sensor_dic", None) is not None and len(env.sensor_dic) > 0:
        reward_series = env.sensor_dic["rewards"][np.where(working)[0]]
        return float(np.mean(reward_series)) if len(reward_series) else float(np.mean(env.sensor_dic["rewards"]))
    return float("nan")


def _render_dashboard_frame(callback: LivePlotCallback, dashboard: RealTimeDashboard | None) -> None:
    """Refresh one dashboard frame on the main thread."""
    if dashboard is None:
        return
    records, episode_numbers, episode_returns, policy_losses, value_losses, epsilon_points = callback.snapshot()
    if not records:
        return
    dashboard.refresh(records, episode_numbers, episode_returns, policy_losses, value_losses, epsilon_points)


def _run_agent_worker(run_state: dict[str, Any], algo: str, cli_args: argparse.Namespace) -> None:
    """Execute the actual PPO/DQN run inside a worker thread."""
    callback: LivePlotCallback = run_state["callback"]
    algo_args = run_state["args"]
    run_name = run_state["run_name"]
    report_dir = run_state["report_dir"]

    try:
        env = make_env(algo, algo_args, report_dir)
        model = _make_model(algo, env, algo_args, run_name)
        run_state["env"] = env
        run_state["model"] = model

        logger.info("Starting %s run %s", _algorithm_label(algo), run_name)
        if cli_args.rollout_only:
            performance = _run_rollout_only(model, env, callback, algo)
        else:
            _, performance = model.learn(algo_args.total_epoch, callback)
            callback.stop()

        archive_dir = save_run_artifacts(
            run_name=run_name,
            algorithm=algo,
            env=env,
            model=model.policy,
            performance=performance,
        )
        csv_path = callback.export_csv()
        logger.info("%s step log saved to %s", _algorithm_label(algo), csv_path.resolve())

        run_state.update(
            {
                "performance": performance,
                "archive_dir": archive_dir,
                "csv_path": csv_path,
            }
        )
    except Exception as exc:
        run_state["error"] = exc
        run_state["traceback"] = traceback.format_exc()
    finally:
        try:
            callback.stop()
        except Exception:
            pass
        run_state["finished"] = True


def run_agent(algo: str, cli_args: argparse.Namespace) -> dict[str, Any]:
    """Run one agent end-to-end with the live dashboard rendered on the main thread."""
    algo_args = _build_args(algo, cli_args)
    report_root = Path(CONFIG["report_root"])
    report_root.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time())
    run_name = f"{algo_args.env_id}__{algo_args.exp_name}__{algo_args.seed}__{timestamp}"

    callback = LivePlotCallback(
        agent_name=_algorithm_label(algo),
        config={
            **CONFIG,
            "rolling_step_window": cli_args.window_steps,
            "callback_buffer_maxlen": cli_args.buffer_maxlen,
        },
        csv_path=CONFIG["episode_log_paths"][algo],
    )
    dashboard = RealTimeDashboard(_algorithm_label(algo), callback.config) if _interactive_matplotlib() else None

    run_state: dict[str, Any] = {
        "algo": algo,
        "label": _algorithm_label(algo),
        "args": algo_args,
        "run_name": run_name,
        "report_dir": report_root / f"{algo}-{timestamp}",
        "callback": callback,
        "dashboard": dashboard,
    }
    worker = threading.Thread(
        target=_run_agent_worker,
        args=(run_state, algo, cli_args),
        name=f"{algo}-runner",
        daemon=False,
    )
    worker.start()

    refresh_every = float(callback.config["dashboard_refresh_seconds"])
    next_refresh = 0.0
    while worker.is_alive():
        now = time.time()
        if now >= next_refresh:
            _render_dashboard_frame(callback, dashboard)
            next_refresh = now + refresh_every
        if _interactive_matplotlib():
            plt.pause(float(callback.config["matplotlib_pause_seconds"]))
        else:
            time.sleep(float(callback.config["matplotlib_pause_seconds"]))

    worker.join()
    _render_dashboard_frame(callback, dashboard)

    if run_state.get("error") is not None:
        raise RuntimeError(
            f"{_algorithm_label(algo)} run failed:\n{run_state.get('traceback', run_state['error'])}"
        ) from run_state["error"]

    return run_state


def main() -> None:
    """Run selected agents sequentially and visualize both the live and final results."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    selected_algorithms = ["ppo", "dqn"] if args.algo == "both" else [args.algo]
    results: list[dict[str, Any]] = []

    try:
        for algo in selected_algorithms:
            results.append(run_agent(algo, args))

        summary = SummaryPlotter(CONFIG)
        summary_path = summary.render(results, CONFIG["summary_path"])
        logger.info("Final summary figure saved to %s", Path(summary_path).resolve())
        if _interactive_matplotlib():
            plt.show(block=True)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user; stopping dashboards and writing any collected data.")
    finally:
        for result in results:
            try:
                result["callback"].stop()
                result["callback"].export_csv()
            except Exception as exc:
                logger.debug("Failed to flush callback for %s: %s", result.get("label"), exc)
            try:
                dashboard = result.get("dashboard")
                if dashboard is not None:
                    dashboard.close()
            except Exception:
                pass

            env = result.get("env")
            world = getattr(env, "world", None)
            stop_method = getattr(world, "stop", None)
            if callable(stop_method):
                try:
                    stop_method()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
