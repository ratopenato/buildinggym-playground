from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from benchmark.dynamic_benchmark import (
    BenchmarkPaths,
    checkpoint_training_score,
    collect_checkpoint_candidates,
    copy_best_checkpoint,
    evaluate_policy_checkpoint,
    write_json,
)
from benchmark.paper_analysis import (
    candidate_validation_score,
    prepare_analysis_dataframe,
    summarize_metrics,
    write_paper_outputs,
)


def _write_tables_only(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, medians, hourly, bands = summarize_metrics(df)
    df.to_csv(output_dir / "analysis_data.csv", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    medians.to_csv(output_dir / "median_signed_control_error_by_signal.csv", index=False)
    hourly.to_csv(output_dir / "hourly_mean_profiles.csv", index=False)
    bands.to_csv(output_dir / "error_band_shares.csv", index=False)
    return metrics, medians, hourly, bands


def evaluate_algorithm_checkpoints(
    *,
    algorithm: str,
    paths: BenchmarkPaths,
    checkpoint_dir: str | Path,
    top_k: int = 5,
    train_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    algo_key = algorithm.lower()
    algo_name = algorithm.upper()
    checkpoint_dir = Path(checkpoint_dir)
    evaluation_root = paths.algorithm_evaluation_dir(algorithm)
    candidates = collect_checkpoint_candidates(checkpoint_dir, top_k=top_k)
    ranking_rows: list[dict[str, Any]] = []

    if not candidates:
        raise FileNotFoundError(f"No checkpoint candidates found in {checkpoint_dir}")

    for checkpoint_path in candidates:
        candidate_slug = checkpoint_path.stem.removesuffix("-model")
        candidate_dir = evaluation_root / candidate_slug
        csv_path = evaluate_policy_checkpoint(algo_name, checkpoint_path, candidate_dir, deterministic=True)
        df = prepare_analysis_dataframe(csv_path, algo_name)
        metrics, medians, _, _ = _write_tables_only(df, candidate_dir)
        metric_row = metrics.iloc[0].to_dict()
        metric_row["checkpoint_path"] = str(checkpoint_path.resolve())
        metric_row["evaluation_dir"] = str(candidate_dir.resolve())
        metric_row["training_score"] = checkpoint_training_score(checkpoint_path)
        metric_row["validation_score"] = candidate_validation_score(metric_row)
        metric_row["median_30_pct_signal"] = medians[
            medians["signal_group"] == "30%"
        ]["median_signed_control_error_pct"].iloc[0]
        ranking_rows.append(metric_row)

    ranking = pd.DataFrame(ranking_rows).sort_values("validation_score", ascending=False).reset_index(drop=True)
    ranking["rank"] = ranking.index + 1
    ranking.to_csv(paths.metrics / f"{algo_key}_checkpoint_audit.csv", index=False)

    best_row = ranking.iloc[0].to_dict()
    best_dir = Path(best_row["evaluation_dir"])
    best_df = pd.read_csv(best_dir / "analysis_data.csv")
    best_outputs = write_paper_outputs(
        best_df,
        best_dir,
        metadata={
            "algorithm": algo_name,
            "checkpoint_path": best_row["checkpoint_path"],
            "validation_score": best_row["validation_score"],
        },
    )
    best_model_path = copy_best_checkpoint(
        best_row["checkpoint_path"],
        paths.algorithm_checkpoint_dir(algorithm) / "best-model.pth",
    )

    manifest = {
        "algorithm": algo_key,
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "train_manifest": train_manifest or {},
        "ranking_csv": str((paths.metrics / f"{algo_key}_checkpoint_audit.csv").resolve()),
        "best_checkpoint_path": str(best_model_path.resolve()),
        "best_evaluation_dir": str(best_dir.resolve()),
        "best_metrics": {
            key: (float(value) if isinstance(value, (int, float)) else value)
            for key, value in best_row.items()
        },
        "best_outputs": best_outputs,
    }
    write_json(paths.manifests / f"{algo_key}_best_checkpoint.json", manifest)
    return manifest
