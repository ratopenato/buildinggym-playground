from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from benchmark.dynamic_benchmark import write_json
from benchmark.paper_analysis import paper_comparison_table, summarize_metrics, write_paper_outputs
from benchmark_config import build_benchmark_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final paper-style benchmark plots from best DQN/PPO checkpoints.")
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    paths = build_benchmark_paths(args.tag)
    dqn_manifest = json.loads((paths.manifests / "dqn_best_checkpoint.json").read_text())
    ppo_manifest = json.loads((paths.manifests / "ppo_best_checkpoint.json").read_text())

    dqn_df = pd.read_csv(Path(dqn_manifest["best_evaluation_dir"]) / "analysis_data.csv")
    ppo_df = pd.read_csv(Path(ppo_manifest["best_evaluation_dir"]) / "analysis_data.csv")
    combined = pd.concat([dqn_df, ppo_df], ignore_index=True)

    final_output_dir = paths.figures / "dynamic_target_benchmark"
    outputs = write_paper_outputs(
        combined,
        final_output_dir,
        metadata={
            "tag": args.tag,
            "dqn_best_checkpoint": dqn_manifest["best_checkpoint_path"],
            "ppo_best_checkpoint": ppo_manifest["best_checkpoint_path"],
        },
    )

    metrics, medians, hourly, bands = summarize_metrics(combined)
    metrics.to_csv(paths.metrics / "final_benchmark_metrics.csv", index=False)
    medians.to_csv(paths.metrics / "final_benchmark_medians.csv", index=False)
    hourly.to_csv(paths.metrics / "final_benchmark_hourly_profiles.csv", index=False)
    bands.to_csv(paths.metrics / "final_benchmark_error_bands.csv", index=False)
    paper_comparison_table(metrics, medians).to_csv(paths.metrics / "final_benchmark_vs_paper.csv", index=False)

    summary_manifest = {
        "tag": args.tag,
        "dqn_best_manifest": str((paths.manifests / "dqn_best_checkpoint.json").resolve()),
        "ppo_best_manifest": str((paths.manifests / "ppo_best_checkpoint.json").resolve()),
        "final_outputs": outputs,
        "final_metrics_csv": str((paths.metrics / "final_benchmark_metrics.csv").resolve()),
        "final_vs_paper_csv": str((paths.metrics / "final_benchmark_vs_paper.csv").resolve()),
    }
    write_json(paths.manifests / "final_benchmark_summary.json", summary_manifest)

    print(f"Final benchmark figures: {final_output_dir.resolve()}")
    print(f"Final benchmark metrics: {(paths.metrics / 'final_benchmark_metrics.csv').resolve()}")


if __name__ == "__main__":
    main()
