from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def _json_default(value: Any):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def save_run_artifacts(
    *,
    run_name: str,
    algorithm: str,
    env,
    model,
    performance,
    output_dir: str | Path | None = None,
    extra_summary: dict[str, Any] | None = None,
) -> Path:
    output_dir = Path(output_dir) if output_dir is not None else Path("Archive results") / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if getattr(env, "sensor_dic", None) is not None:
        env.sensor_dic.to_csv(output_dir / "final-results.csv", index=False)

    torch.save(model.state_dict(), output_dir / "final-model.pth")

    summary = {
        "algorithm": algorithm,
        "run_name": run_name,
        "performance": performance,
        "best_performance": getattr(env, "best_performance", None),
    }
    if extra_summary:
        summary.update(extra_summary)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default),
        encoding="utf-8",
    )

    return output_dir


def save_checkpoint_artifacts(
    *,
    checkpoint_dir: str | Path,
    model,
    env,
    performance,
    step: int | None = None,
) -> Path:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stem_parts = []
    if step is not None:
        stem_parts.append(f"step-{int(step):05d}")
    stem_parts.append(f"score-{float(performance):.4f}")
    stem = "_".join(stem_parts)

    if getattr(env, "sensor_dic", None) is not None:
        env.sensor_dic.to_csv(checkpoint_dir / f"{stem}-results.csv", index=False)

    model_path = checkpoint_dir / f"{stem}-model.pth"
    torch.save(model.state_dict(), model_path)
    return model_path
