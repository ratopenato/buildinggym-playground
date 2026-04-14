from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.evaluation_workflow import evaluate_algorithm_checkpoints
from benchmark_config import build_benchmark_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministically audit DQN dynamic-target checkpoints.")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--checkpoint-dir", default=None)
    args = parser.parse_args()

    paths = build_benchmark_paths(args.tag)
    train_manifest_path = paths.manifests / "dqn_train_manifest.json"
    train_manifest = json.loads(train_manifest_path.read_text()) if train_manifest_path.exists() else {}
    checkpoint_dir = args.checkpoint_dir or train_manifest.get("checkpoint_dir")
    if checkpoint_dir is None:
        raise FileNotFoundError("No DQN checkpoint directory provided and no dqn_train_manifest.json found.")

    manifest = evaluate_algorithm_checkpoints(
        algorithm="dqn",
        paths=paths,
        checkpoint_dir=checkpoint_dir,
        top_k=args.top_k,
        train_manifest=train_manifest,
    )
    print(f"DQN best checkpoint: {manifest['best_checkpoint_path']}")
    print(f"DQN ranking table: {manifest['ranking_csv']}")


if __name__ == "__main__":
    main()
