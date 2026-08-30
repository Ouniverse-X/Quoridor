"""Resumable local orchestration for iterative Quoridor self-play training."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Optional, Sequence

from .arena import run_arena
from .bootstrap import write_bootstrap_shard
from .checkpoint import (
    checkpoint_sha256,
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
)
from .loop_config import LoopConfig, LoopConfigError, load_loop_config
from .promotion import PromotionPolicy, promote_candidate
from .replay_buffer import ReplayBuffer, read_replay_shard
from .sample_store import read_shard_with_manifest
from .self_play import write_self_play_shard
from .trainer import run_replay_training


LOOP_STATE_VERSION = "qdr-loop-state-v1"


class LoopError(RuntimeError):
    """Raised when a generation cannot safely continue."""


@dataclass(frozen=True, slots=True)
class ResolvedPaths:
    root: Path
    best_checkpoint: Path
    candidate_dir: Path
    replay_dir: Path
    bootstrap_dir: Path
    log_dir: Path
    state_file: Path


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def resolve_paths(config: LoopConfig, root: str | Path = ".") -> ResolvedPaths:
    base = Path(root).expanduser().resolve()
    paths = config.paths
    return ResolvedPaths(
        root=base,
        best_checkpoint=_resolve(base, paths.best_checkpoint),
        candidate_dir=_resolve(base, paths.candidate_dir),
        replay_dir=_resolve(base, paths.replay_dir),
        bootstrap_dir=_resolve(base, paths.bootstrap_dir),
        log_dir=_resolve(base, paths.log_dir),
        state_file=_resolve(base, paths.state_file),
    )


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def config_sha256(config: LoopConfig) -> str:
    return hashlib.sha256(_canonical_json(config.to_dict())).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(_canonical_json(dict(value)) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if descriptor != -1:
            os.close(descriptor)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LoopError(f"cannot read loop state {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise LoopError(f"loop state {path} must contain a JSON object")
    return value


def _prepare_directories(paths: ResolvedPaths) -> None:
    for directory in (
        paths.best_checkpoint.parent,
        paths.candidate_dir,
        paths.replay_dir,
        paths.bootstrap_dir,
        paths.log_dir,
        paths.state_file.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def _checkpoint_payload(path: Path, *, identity: str) -> dict[str, Any]:
    if not path.is_file():
        raise LoopError(f"checkpoint not found: {path}")
    return load_checkpoint(
        path,
        map_location="cpu",
        restore_rng=False,
        expected_identity=identity,
    )


def ensure_initial_best(
    config: LoopConfig,
    paths: ResolvedPaths,
) -> dict[str, Any]:
    """Return a valid best checkpoint, bootstrapping generation zero if needed."""

    if paths.best_checkpoint.is_file():
        return _checkpoint_payload(paths.best_checkpoint, identity="best")
    settings = config.bootstrap
    if not settings.enabled:
        raise LoopError(
            f"best checkpoint is missing and bootstrap is disabled: {paths.best_checkpoint}"
        )

    shard = paths.bootstrap_dir / "g0000.npz"
    if shard.is_file():
        read_shard_with_manifest(shard)
    else:
        write_bootstrap_shard(
            shard,
            games=settings.games,
            max_plies=settings.max_plies,
            seed=settings.seed,
            strategy=settings.strategy,
            max_wall_candidates=settings.max_wall_candidates,
            generation=0,
        )

    candidate = paths.candidate_dir / "bootstrap-candidate.pt"
    result = run_replay_training(
        shard,
        epochs=settings.train_epochs,
        max_steps=settings.train_steps,
        batch_size=settings.batch_size,
        device=config.device,
        checkpoint=candidate,
        generation=0,
        seed=settings.seed,
        num_workers=0,
        mirror=True,
        model_channels=settings.model_channels,
        model_blocks=settings.model_blocks,
    )
    model, payload = load_model_from_checkpoint(candidate, map_location="cpu")
    extra = dict(payload.get("extra") or {})
    extra.update(
        {
            "initialization": "local-bootstrap",
            "source_candidate_sha256": checkpoint_sha256(candidate),
        }
    )
    save_checkpoint(
        paths.best_checkpoint,
        model,
        generation=0,
        parent=None,
        identity="best",
        global_step=result.global_step,
        epoch=result.epoch,
        dataset_manifest=payload.get("dataset_manifest"),
        dataset_hash=payload.get("dataset_hash"),
        metrics=payload.get("metrics"),
        extra=extra,
    )
    return _checkpoint_payload(paths.best_checkpoint, identity="best")


def _generation_log(paths: ResolvedPaths, generation: int) -> Path:
    return paths.log_dir / f"g{generation:04d}.json"


def _candidate_path(paths: ResolvedPaths, generation: int) -> Path:
    return paths.candidate_dir / f"candidate-g{generation:04d}.pt"


def _self_play_shard(paths: ResolvedPaths, generation: int, worker_id: int) -> Path:
    return paths.replay_dir / f"g{generation:04d}-w{worker_id:04d}.npz"


def _last_metrics(history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return dict(history[-1]) if history else {}


def run_generation(
    config: LoopConfig,
    paths: ResolvedPaths,
    generation: int,
) -> dict[str, Any]:
    """Run one idempotent self-play/train/arena/promotion generation."""

    generation = int(generation)
    if generation <= 0:
        raise LoopError("self-play generations must be positive")
    log_path = _generation_log(paths, generation)
    if log_path.is_file():
        existing = _read_json(log_path)
        if existing.get("status") == "complete":
            return existing

    best_payload = _checkpoint_payload(paths.best_checkpoint, identity="best")
    best_generation = int(best_payload["generation"])
    if best_generation >= generation:
        recovered = {
            "schema_version": LOOP_STATE_VERSION,
            "status": "complete",
            "generation": generation,
            "result": "already-promoted",
            "best_generation": best_generation,
            "best_sha256": checkpoint_sha256(paths.best_checkpoint),
            "config_sha256": config_sha256(config),
        }
        _atomic_json(log_path, recovered)
        return recovered

    best_digest = checkpoint_sha256(paths.best_checkpoint)
    sp = config.self_play
    games_per_worker = sp.games // sp.workers
    manifests: list[dict[str, Any]] = []
    for worker_id in range(sp.workers):
        shard = _self_play_shard(paths, generation, worker_id)
        if shard.is_file():
            committed = read_replay_shard(
                shard,
                expected_checkpoint_sha256=best_digest,
            )
            if committed.generation != generation:
                raise LoopError(f"{shard} has generation {committed.generation}")
            manifests.append(dict(committed.manifest))
            continue
        manifests.append(
            write_self_play_shard(
                paths.replay_dir,
                checkpoint=paths.best_checkpoint,
                device=config.device,
                autocast=config.autocast,
                generation=generation,
                games=games_per_worker,
                simulations=sp.simulations,
                max_plies=sp.max_plies,
                seed=sp.seed + generation,
                temperature=sp.temperature,
                temperature_cutoff=sp.temperature_cutoff,
                c_puct=sp.c_puct,
                root_dirichlet_noise=sp.root_dirichlet_noise,
                dirichlet_alpha=sp.dirichlet_alpha,
                dirichlet_epsilon=sp.dirichlet_epsilon,
                workers=sp.workers,
                worker_id=worker_id,
            )
        )

    replay = ReplayBuffer(
        paths.replay_dir,
        max_generations=config.replay_max_generations,
        max_samples=config.replay_max_samples,
        seed=config.training.num_workers + generation,
    )
    if not replay.shards:
        raise LoopError("self-play completed without a committed replay shard")

    candidate = _candidate_path(paths, generation)
    train = config.training
    training_result = run_replay_training(
        replay,
        epochs=train.epochs,
        max_steps=train.max_steps,
        batch_size=train.batch_size,
        device=config.device,
        checkpoint=candidate,
        best_checkpoint=paths.best_checkpoint,
        generation=generation,
        seed=generation,
        num_workers=train.num_workers,
        learning_rate=train.learning_rate,
        weight_decay=train.weight_decay,
        value_loss_weight=train.value_loss_weight,
        grad_clip=train.grad_clip,
        warmup_steps=train.warmup_steps,
        min_lr_ratio=train.min_lr_ratio,
        mirror=True,
        mirror_probability=train.mirror_probability,
        checkpoint_interval_steps=train.checkpoint_interval_steps,
    )

    arena = config.arena
    summary = run_arena(
        candidate,
        paths.best_checkpoint,
        games=arena.games,
        simulations=arena.simulations,
        device=config.device,
        seed=arena.seed + generation,
        max_plies=arena.max_plies,
        bootstrap_resamples=arena.bootstrap_resamples,
        confidence=arena.confidence,
    )
    gate = config.promotion
    policy = PromotionPolicy(
        min_score_rate=gate.min_score_rate,
        min_ci_lower=gate.min_ci_lower,
        min_games=gate.min_games,
        confidence=arena.confidence,
    )
    promotion_record = paths.log_dir / f"g{generation:04d}.promotion.json"
    decision = promote_candidate(
        candidate,
        paths.best_checkpoint,
        summary,
        policy=policy,
        promotion_record=promotion_record,
    )

    record = {
        "schema_version": LOOP_STATE_VERSION,
        "status": "complete",
        "generation": generation,
        "result": "promoted" if decision.promoted else "rejected",
        "config_sha256": config_sha256(config),
        "best_sha256_before": best_digest,
        "self_play": {
            "workers": sp.workers,
            "games": sum(int(item["games"]) for item in manifests),
            "samples": sum(int(item["samples"]) for item in manifests),
            "shards": [str(_self_play_shard(paths, generation, worker)) for worker in range(sp.workers)],
        },
        "training": {
            "candidate": str(candidate),
            "global_step": training_result.global_step,
            "epoch": training_result.epoch,
            "dataset_hash": training_result.dataset_hash,
            "metrics": _last_metrics(training_result.history),
        },
        "arena": summary.to_dict(include_games=False),
        "promotion": decision.to_dict(),
    }
    _atomic_json(log_path, record)
    return record


def _load_state(paths: ResolvedPaths) -> dict[str, Any] | None:
    if not paths.state_file.is_file():
        return None
    state = _read_json(paths.state_file)
    if state.get("schema_version") != LOOP_STATE_VERSION:
        raise LoopError(f"unsupported loop state schema in {paths.state_file}")
    return state


def _write_state(
    config: LoopConfig,
    paths: ResolvedPaths,
    *,
    next_generation: int,
    history: Sequence[Mapping[str, Any]],
) -> None:
    _atomic_json(
        paths.state_file,
        {
            "schema_version": LOOP_STATE_VERSION,
            "config_sha256": config_sha256(config),
            "next_generation": int(next_generation),
            "best_checkpoint": str(paths.best_checkpoint),
            "best_sha256": checkpoint_sha256(paths.best_checkpoint),
            "history": [
                {
                    "generation": int(item["generation"]),
                    "result": item.get("result"),
                    "log": str(_generation_log(paths, int(item["generation"]))),
                }
                for item in history
            ],
        },
    )


def plan_loop(
    config: LoopConfig,
    paths: ResolvedPaths,
    *,
    start_generation: int | None = None,
    generations: int | None = None,
) -> dict[str, Any]:
    count = config.generations if generations is None else int(generations)
    if count <= 0:
        raise LoopError("generations must be positive")
    state = _load_state(paths)
    if start_generation is not None:
        start = int(start_generation)
    elif state is not None:
        start = int(state["next_generation"])
    elif paths.best_checkpoint.is_file():
        payload = _checkpoint_payload(paths.best_checkpoint, identity="best")
        start = int(payload["generation"]) + 1
    else:
        start = 1
    if start <= 0:
        raise LoopError("start_generation must be positive")
    return {
        "config_sha256": config_sha256(config),
        "device": config.device,
        "best_checkpoint": str(paths.best_checkpoint),
        "generations": list(range(start, start + count)),
        "self_play_games_per_generation": config.self_play.games,
        "self_play_simulations": config.self_play.simulations,
        "training_max_steps": config.training.max_steps,
        "arena_games": config.arena.games,
    }


def run_loop(
    config: LoopConfig,
    *,
    root: str | Path = ".",
    start_generation: int | None = None,
    generations: int | None = None,
    initialize_only: bool = False,
) -> dict[str, Any]:
    """Run a bounded number of generations and persist restart state."""

    paths = resolve_paths(config, root)
    _prepare_directories(paths)
    best = ensure_initial_best(config, paths)
    if initialize_only:
        return {
            "initialized": True,
            "best_checkpoint": str(paths.best_checkpoint),
            "best_generation": int(best["generation"]),
            "best_sha256": checkpoint_sha256(paths.best_checkpoint),
        }

    state = _load_state(paths)
    count = config.generations if generations is None else int(generations)
    if count <= 0:
        raise LoopError("generations must be positive")
    start = (
        int(start_generation)
        if start_generation is not None
        else int(state["next_generation"])
        if state is not None
        else int(best["generation"]) + 1
    )
    if start <= 0:
        raise LoopError("start_generation must be positive")

    history: list[dict[str, Any]] = []
    persisted_history = [] if state is None else list(state.get("history", []))
    for generation in range(start, start + count):
        record = run_generation(config, paths, generation)
        history.append(record)
        merged = {
            int(item["generation"]): item
            for item in [*persisted_history, *history]
        }
        _write_state(
            config,
            paths,
            next_generation=generation + 1,
            history=[merged[key] for key in sorted(merged)],
        )
    return {
        "completed": len(history),
        "start_generation": start,
        "next_generation": start + len(history),
        "best_checkpoint": str(paths.best_checkpoint),
        "best_sha256": checkpoint_sha256(paths.best_checkpoint),
        "history": history,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run resumable local Quoridor self-play generations"
    )
    parser.add_argument("--config", required=True, help="loop JSON configuration")
    parser.add_argument("--root", default=".", help="project root for relative paths")
    parser.add_argument("--start-generation", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--device", default=None, help="override the configured device")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without writing")
    parser.add_argument(
        "--initialize-only",
        action="store_true",
        help="create or validate generation-zero best and stop",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_loop_config(args.config)
        if args.device is not None:
            config = replace(config, device=args.device)
        paths = resolve_paths(config, args.root)
        if args.dry_run:
            result = plan_loop(
                config,
                paths,
                start_generation=args.start_generation,
                generations=args.generations,
            )
        else:
            result = run_loop(
                config,
                root=args.root,
                start_generation=args.start_generation,
                generations=args.generations,
                initialize_only=args.initialize_only,
            )
    except (FileNotFoundError, LoopConfigError, LoopError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


__all__ = [
    "LOOP_STATE_VERSION",
    "LoopError",
    "ResolvedPaths",
    "build_parser",
    "config_sha256",
    "ensure_initial_best",
    "main",
    "plan_loop",
    "resolve_paths",
    "run_generation",
    "run_loop",
]


if __name__ == "__main__":
    raise SystemExit(main())
