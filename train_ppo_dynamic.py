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
    parser = argparse.ArgumentParser(description="Train the frozen dynamic-target PPO benchmark.")
    parser.add_argument("--tag", default=f"dynamic-target-{time.strftime('%Y%m%d-%H%M%S')}")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", default="stable_benchmark", choices=["legacy", "stable_benchmark"])
    parser.add_argument("--total-epoch", type=int, default=None)
    args = parser.parse_args()

    paths = build_benchmark_paths(args.tag)
    ppo_args = make_ppo_args(seed=args.seed, profile=args.profile)
    if args.total_epoch is not None:
        ppo_args.total_epoch = args.total_epoch

    write_json(paths.manifests / "benchmark_overview.json", benchmark_overview_manifest(paths))
    write_json(
        paths.manifests / "benchmark_config.json",
        serializable_benchmark_config(paths, make_dqn_args(seed=args.seed), ppo_args),
    )

    set_global_seeds(ppo_args.seed)
    timestamp = int(time.time())
    run_name = f"ppo_dynamic__{args.tag}__{args.profile}__seed-{ppo_args.seed}__{timestamp}"
    run_dir = paths.algorithm_run_dir("ppo") / run_name
    checkpoint_dir = paths.algorithm_checkpoint_dir("ppo") / run_name

    running_manifest = training_manifest(
        algorithm="ppo",
        run_name=run_name,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        performance=None,
        args=ppo_args,
        status="running",
    )
    running_manifest["profile"] = args.profile
    write_json(paths.manifests / "ppo_train_manifest.json", running_manifest)

    env = create_training_env("ppo", ppo_args, run_dir / "energyplus-report")
    algo = create_algorithm("ppo", env, ppo_args, run_name, checkpoint_dir)
    _, performance = algo.learn(ppo_args.total_epoch, None)

    final_dir = save_run_artifacts(
        run_name=run_name,
        algorithm="ppo",
        env=env,
        model=algo.policy,
        performance=performance,
        output_dir=run_dir,
        extra_summary={
            "tag": args.tag,
            "seed": ppo_args.seed,
            "profile": args.profile,
            "checkpoint_dir": str(checkpoint_dir.resolve()),
        },
    )
    shutil.copy2(final_dir / "final-model.pth", checkpoint_dir / "final-model.pth")

    manifest = training_manifest(
        algorithm="ppo",
        run_name=run_name,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        performance=performance,
        args=ppo_args,
        status="completed",
    )
    manifest["profile"] = args.profile
    write_json(paths.manifests / "ppo_train_manifest.json", manifest)

    print(f"PPO run directory: {run_dir.resolve()}")
    print(f"PPO checkpoint directory: {checkpoint_dir.resolve()}")
    print(f"PPO final performance: {performance:.6f}")


if __name__ == "__main__":
    main()
