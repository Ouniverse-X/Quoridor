"""Command-line entry point for local NPZ-replay training.

The training path is intentionally narrow: it accepts only versioned NPZ
shards produced by :mod:`ai.bootstrap` or :mod:`ai.self_play`.  All training
and checkpoint operations run locally.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Optional

from ai.checkpoint import CheckpointError
from ai.trainer import (
    NPZReplayDataset,
    ReplayDataError,
    Trainer,
    TrainingResult,
    ZeroVisitError,
    build_optimizer,
    build_scheduler,
    collate_replay_samples,
    make_grad_scaler,
    make_replay_loader,
    resolve_replay_shards,
    run_replay_training,
)


def run_training(data_path: Any, **kwargs: Any) -> TrainingResult:
    """Train a candidate from verified local replay shards."""

    return run_replay_training(data_path, **kwargs)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _nonnegative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a Quoridor policy/value network from verified NPZ replay shards"
    )
    parser.add_argument(
        "data_positional",
        nargs="*",
        help="NPZ replay shard, verified manifest, directory, or shard list",
    )
    parser.add_argument(
        "--data",
        "--data-path",
        dest="data_option",
        action="append",
        help="NPZ replay shard/directory; repeat for multiple shards",
    )
    parser.add_argument("--epochs", type=_positive_int, default=10)
    parser.add_argument("--batch-size", type=_positive_int, default=1024)
    parser.add_argument(
        "--device",
        default="cpu",
        help="one explicit device such as cpu or cuda:1",
    )
    parser.add_argument(
        "--checkpoint",
        help="candidate checkpoint to save; an existing candidate is resumed",
    )
    parser.add_argument(
        "--best-checkpoint",
        help="best checkpoint used to initialize a candidate",
    )
    parser.add_argument("--generation", type=_nonnegative_int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=_nonnegative_int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=_nonnegative_int, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--max-steps", type=_nonnegative_int, default=None)
    parser.add_argument("--checkpoint-interval-steps", type=_nonnegative_int, default=0)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--mirror-probability", type=float, default=0.5)
    parser.add_argument("--model-channels", type=_positive_int, default=96)
    parser.add_argument("--model-blocks", type=_nonnegative_int, default=8)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.data_option and args.data_positional:
        parser.error("provide data paths either positionally or with --data, not both")
    data_paths = args.data_option or args.data_positional
    if not data_paths:
        parser.error("a replay data path is required (use --data PATH)")

    try:
        result = run_training(
            data_paths,
            epochs=args.epochs,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            device=args.device,
            checkpoint=args.checkpoint,
            best_checkpoint=args.best_checkpoint,
            generation=args.generation,
            seed=args.seed,
            num_workers=args.num_workers,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            value_loss_weight=args.value_loss_weight,
            grad_clip=args.grad_clip,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
            mirror=not args.no_mirror,
            mirror_probability=args.mirror_probability,
            model_channels=args.model_channels,
            model_blocks=args.model_blocks,
            checkpoint_interval_steps=args.checkpoint_interval_steps,
        )
        print(
            json.dumps(
                {
                    "source": "npz-replay",
                    "epoch": result.epoch,
                    "global_step": result.global_step,
                    "samples": result.dataset_manifest["samples"],
                    "dataset_hash": result.dataset_hash,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    except (FileNotFoundError, RuntimeError, ValueError, CheckpointError) as exc:
        parser.error(str(exc))
    return 0


__all__ = [
    "NPZReplayDataset",
    "ReplayDataError",
    "Trainer",
    "TrainingResult",
    "ZeroVisitError",
    "build_arg_parser",
    "build_optimizer",
    "build_scheduler",
    "collate_replay_samples",
    "main",
    "make_grad_scaler",
    "make_replay_loader",
    "resolve_replay_shards",
    "run_replay_training",
    "run_training",
]


if __name__ == "__main__":
    raise SystemExit(main())
