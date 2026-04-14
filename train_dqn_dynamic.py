from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from benchmark.dynamic_benchmark import (
    benchmark_overview_manifest,
    create_algorithm,
    create_training_env,
    set_global_seeds,
    training_manifest,
    write_json,
)
from benchmark_config import build_benchmark_paths, make_dqn_args, make_ppo_args, serializable_benchmark_config
from rl.util.run_artifacts import save_run_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the frozen dynamic-target DQN benchmark.")
    parser.add_argument("--tag", default=f"dynamic-target-{time.strftime('%Y%m%d-%H%M%S')}")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-epoch", type=int, default=None)
    args = parser.parse_args()

    paths = build_benchmark_paths(args.tag)
    dqn_args = make_dqn_args(seed=args.seed)
    if args.total_epoch is not None:
        dqn_args.total_epoch = args.total_epoch

    write_json(paths.manifests / "benchmark_overview.json", benchmark_overview_manifest(paths))
    write_json(
        paths.manifests / "benchmark_config.json",
        serializable_benchmark_config(paths, dqn_args, make_ppo_args(seed=args.seed)),
    )

    set_global_seeds(dqn_args.seed)
    timestamp = int(time.time())
    run_name = f"dqn_dynamic__{args.tag}__seed-{dqn_args.seed}__{timestamp}"
    run_dir = paths.algorithm_run_dir("dqn") / run_name
    checkpoint_dir = paths.algorithm_checkpoint_dir("dqn") / run_name

    running_manifest = training_manifest(
        algorithm="dqn",
        run_name=run_name,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        performance=None,
        args=dqn_args,
        status="running",
    )
    write_json(paths.manifests / "dqn_train_manifest.json", running_manifest)

    env = create_training_env("dqn", dqn_args, run_dir / "energyplus-report")
    algo = create_algorithm("dqn", env, dqn_args, run_name, checkpoint_dir)
    _, performance = algo.learn(dqn_args.total_epoch, None)

    final_dir = save_run_artifacts(
        run_name=run_name,
        algorithm="dqn",
        env=env,
        model=algo.policy,
        performance=performance,
        output_dir=run_dir,
        extra_summary={
            "tag": args.tag,
            "seed": dqn_args.seed,
            "checkpoint_dir": str(checkpoint_dir.resolve()),
        },
    )
    shutil.copy2(final_dir / "final-model.pth", checkpoint_dir / "final-model.pth")

    manifest = training_manifest(
        algorithm="dqn",
        run_name=run_name,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        performance=performance,
        args=dqn_args,
        status="completed",
    )
    write_json(paths.manifests / "dqn_train_manifest.json", manifest)

    print(f"DQN run directory: {run_dir.resolve()}")
    print(f"DQN checkpoint directory: {checkpoint_dir.resolve()}")
    print(f"DQN final performance: {performance:.6f}")


if __name__ == "__main__":
    main()
