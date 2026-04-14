from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd


_ROOT = Path(__file__).resolve().parents[2]
_BASELINE_PATH = _ROOT / "Data" / "Day_mean.csv"


def align_control_timestamp(t) -> pd.Timestamp:
    return pd.Timestamp(t).round("10min")


@lru_cache(maxsize=1)
def _baseline_profile() -> dict[str, float]:
    baseline = pd.read_csv(_BASELINE_PATH)
    baseline = baseline.loc[:, ~baseline.columns.str.startswith("Unnamed")].copy()
    baseline["Time"] = pd.to_datetime(baseline["Time"])
    baseline["slot"] = baseline["Time"].dt.strftime("%H:%M")
    return baseline.set_index("slot")["Day_mean"].astype(float).to_dict()


def baseline_for_timestamp(t) -> float:
    aligned = align_control_timestamp(t)
    return _baseline_profile()[aligned.strftime("%H:%M")]


def signal_for_timestamp(t) -> float:
    aligned = align_control_timestamp(t)
    hhmm = aligned.hour * 60 + aligned.minute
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


def is_working_time(t) -> bool:
    aligned = align_control_timestamp(t)
    hhmm = aligned.hour * 60 + aligned.minute
    return aligned.weekday() < 5 and 8 * 60 <= hhmm < 19 * 60
