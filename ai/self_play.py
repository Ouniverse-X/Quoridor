"""Local MCTS self-play for Quoridor.

This is the L6 data producer.  A caller supplies one frozen ``best``
checkpoint; the checkpoint is loaded once, wrapped in a local PyTorch
evaluator, and used by the same PUCT configuration for both sides of every
game.

The public writer emits the strict NPZ/manifest contract from
:mod:`ai.sample_store`.  A worker process can be assigned a disjoint
``worker_id``/``workers`` slice of game ids; each worker writes one uniquely
named shard and :class:`ai.replay_buffer.ReplayBuffer` discovers all of them.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from numbers import Integral, Real
from typing import Any, Optional

import numpy as np

from .checkpoint import (
    CheckpointValidationError,
    checkpoint_sha256 as compute_checkpoint_sha256,
    load_model_from_checkpoint,
)
from .encoding import (
    CANONICAL_PLANE_SHAPE,
    encode_canonical_planes,
    to_canonical_legal_mask,
    to_canonical_selected,
    to_canonical_visit_counts,
)
from .fast_engine import FastState
from .mcts import MCTSConfig, PUCTMCTS, TorchEvaluator
from .sample_store import (
    STATE_HASH_DTYPE,
    make_manifest,
    validate_sample_arrays,
    write_shard,
)
from .spec import ACTION_SPACE_SIZE, ENCODING_VERSION, RULESET_VERSION


SELF_PLAY_SOURCE = "local-mcts-self-play"
POLICY_TARGET = "visit-counts"
NO_SHARD_SHA256 = "0" * 64
DEFAULT_GENERATION = 1
DEFAULT_GAMES = 8
DEFAULT_SIMULATIONS = 128
DEFAULT_MAX_PLIES = 256
DEFAULT_SEED = 0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TEMPERATURE_CUTOFF = 30
DEFAULT_C_PUCT = 1.5
DEFAULT_DIRICHLET_ALPHA = 0.3
DEFAULT_DIRICHLET_EPSILON = 0.25
DEFAULT_WORKERS = 1
DEFAULT_WORKER_ID = 0

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class SelfPlayError(RuntimeError):
    """Base error for local MCTS self-play."""


class SelfPlayValidationError(SelfPlayError):
    """Raised when a checkpoint, evaluator, or generated row is invalid."""


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _finite_number(value: Any, name: str, *, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        if minimum is None:
            raise ValueError(f"{name} must be a finite number")
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return result


def _digest(value: Any, name: str = "checkpoint_sha256") -> str:
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name} must be ASCII") from exc
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a SHA-256 string")
    if value.startswith("sha256:"):
        value = value[7:]
    if _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must contain 64 lowercase hexadecimal characters")
    return value


def _resolve_device(device: Any) -> str:
    if device is None or str(device).strip().lower() == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError as exc:  # pragma: no cover - torch is a project dependency.
            raise SelfPlayError("PyTorch is required for local checkpoint self-play") from exc
    return str(device)


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    """All stochastic-search and bounded-game parameters for one worker."""

    generation: int = DEFAULT_GENERATION
    games: int = DEFAULT_GAMES
    simulations: int = DEFAULT_SIMULATIONS
    max_plies: int = DEFAULT_MAX_PLIES
    seed: int = DEFAULT_SEED
    temperature: float = DEFAULT_TEMPERATURE
    temperature_cutoff: int = DEFAULT_TEMPERATURE_CUTOFF
    c_puct: float = DEFAULT_C_PUCT
    root_dirichlet_noise: bool = True
    dirichlet_alpha: float = DEFAULT_DIRICHLET_ALPHA
    dirichlet_epsilon: float = DEFAULT_DIRICHLET_EPSILON
    workers: int = DEFAULT_WORKERS
    worker_id: int = DEFAULT_WORKER_ID
    add_root_noise: Optional[bool] = None

    def __post_init__(self) -> None:
        generation = _integer(self.generation, "generation")
        games = _integer(self.games, "games", minimum=1)
        simulations = _integer(self.simulations, "simulations", minimum=1)
        max_plies = _integer(self.max_plies, "max_plies", minimum=1)
        seed = _integer(self.seed, "seed")
        temperature_cutoff = _integer(
            self.temperature_cutoff, "temperature_cutoff", minimum=0
        )
        workers = _integer(self.workers, "workers", minimum=1)
        worker_id = _integer(self.worker_id, "worker_id")
        if worker_id >= workers:
            raise ValueError("worker_id must be smaller than workers")
        if simulations > np.iinfo(np.uint16).max:
            raise ValueError("simulations must fit in uint16 visit-count storage")
        if max_plies > np.iinfo(np.uint16).max:
            raise ValueError("max_plies must fit in uint16 sample storage")
        _finite_number(self.temperature, "temperature", minimum=0.0)
        _finite_number(self.c_puct, "c_puct", minimum=0.0)
        alpha = _finite_number(self.dirichlet_alpha, "dirichlet_alpha", minimum=0.0)
        epsilon = _finite_number(
            self.dirichlet_epsilon, "dirichlet_epsilon", minimum=0.0
        )
        if alpha <= 0:
            raise ValueError("dirichlet_alpha must be positive")
        if epsilon > 1:
            raise ValueError("dirichlet_epsilon must be <= 1")
        if not isinstance(self.root_dirichlet_noise, (bool, np.bool_)):
            raise ValueError("root_dirichlet_noise must be boolean")
        if self.add_root_noise is not None and not isinstance(
            self.add_root_noise, (bool, np.bool_)
        ):
            raise ValueError("add_root_noise must be boolean when supplied")
        if self.add_root_noise is not None:
            object.__setattr__(
                self,
                "root_dirichlet_noise",
                bool(self.add_root_noise),
            )

        # Explicitly assign normalized primitive values so NumPy scalar inputs
        # cannot leak into JSON manifests or seed arithmetic.
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "games", games)
        object.__setattr__(self, "simulations", simulations)
        object.__setattr__(self, "max_plies", max_plies)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(self, "temperature_cutoff", temperature_cutoff)
        object.__setattr__(self, "c_puct", float(self.c_puct))
        object.__setattr__(self, "root_dirichlet_noise", bool(self.root_dirichlet_noise))
        object.__setattr__(self, "dirichlet_alpha", alpha)
        object.__setattr__(self, "dirichlet_epsilon", epsilon)
        object.__setattr__(self, "workers", workers)
        object.__setattr__(self, "worker_id", worker_id)
        if self.add_root_noise is not None:
            object.__setattr__(self, "add_root_noise", bool(self.add_root_noise))

    @property
    def temperature_moves(self) -> int:
        """Compatibility spelling for the number of exploratory plies."""

        return self.temperature_cutoff

    @property
    def game_ids(self) -> tuple[int, ...]:
        """Disjoint global game ids assigned to this worker."""

        return tuple(
            self.worker_id + index * self.workers for index in range(self.games)
        )

    @property
    def seed_values(self) -> tuple[int, ...]:
        return tuple(self.seed + game_id for game_id in self.game_ids)

    @property
    def seed_range(self) -> dict[str, int]:
        values = self.seed_values
        return {"start": min(values), "end": max(values)}

    def mcts_config(self, game_seed: int) -> MCTSConfig:
        """Create the exact PUCT configuration shared by both sides."""

        return MCTSConfig(
            simulations=self.simulations,
            c_puct=self.c_puct,
            dirichlet_alpha=self.dirichlet_alpha,
            dirichlet_epsilon=self.dirichlet_epsilon,
            root_dirichlet_noise=self.root_dirichlet_noise,
            evaluation_mode=False,
            temperature=self.temperature,
            seed=_integer(game_seed, "game_seed"),
        )

    def manifest_mcts(self) -> dict[str, Any]:
        return {
            "type": "puct",
            "policy_target": POLICY_TARGET,
            "simulations": self.simulations,
            "c_puct": self.c_puct,
            "root_dirichlet_noise": self.root_dirichlet_noise,
            "dirichlet_alpha": self.dirichlet_alpha,
            "dirichlet_epsilon": self.dirichlet_epsilon,
            "temperature": self.temperature,
            "temperature_cutoff": self.temperature_cutoff,
            "repetition_rule": "threefold",
        }


@dataclass(frozen=True, slots=True)
class FrozenBestCheckpoint:
    """The one immutable-in-memory model used for an entire self-play run."""

    path: Path
    sha256: str
    generation: int
    model: Any
    evaluator: TorchEvaluator
    payload: Mapping[str, Any]


def load_frozen_best_checkpoint(
    checkpoint: str | Path,
    *,
    device: str = "cpu",
    autocast: bool = False,
) -> FrozenBestCheckpoint:
    """Load and validate a local checkpoint whose identity is exactly ``best``."""

    path = Path(checkpoint).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    resolved_device = _resolve_device(device)
    model, payload = load_model_from_checkpoint(
        path,
        map_location=resolved_device,
        restore_rng=False,
    )
    if payload.get("identity") != "best":
        raise CheckpointValidationError(
            "self-play requires a frozen checkpoint with identity='best'"
        )
    digest = _digest(compute_checkpoint_sha256(path))
    evaluator = TorchEvaluator(
        model,
        device=resolved_device,
        autocast=autocast,
    )
    return FrozenBestCheckpoint(
        path=path,
        sha256=digest,
        generation=int(payload["generation"]),
        model=model,
        evaluator=evaluator,
        payload=payload,
    )


def _validate_evaluator(evaluator: Any) -> None:
    """Fail before a game if the supplied object is not a policy/value evaluator."""

    if not callable(getattr(evaluator, "evaluate", None)) and not callable(evaluator):
        raise SelfPlayValidationError(
            "evaluator must provide evaluate(canonical_planes) or be callable"
        )


@dataclass(frozen=True, slots=True)
class SelfPlayGameResult:
    """One bounded MCTS self-play game and its pre-action rows."""

    rows: tuple[dict[str, Any], ...]
    winner: Optional[int]
    termination_reason: str
    plies: int
    game_id: int
    seed: int

    @property
    def samples(self) -> int:
        return len(self.rows)


@dataclass(frozen=True, slots=True)
class SelfPlayRun:
    """In-memory output of one worker before shard publication."""

    samples: dict[str, np.ndarray]
    games: tuple[SelfPlayGameResult, ...]
    termination_reasons: dict[str, int]
    config: SelfPlayConfig
    checkpoint_sha256: str

    @property
    def sample_count(self) -> int:
        return int(self.samples["planes"].shape[0])


def _empty_samples() -> dict[str, np.ndarray]:
    return {
        "planes": np.empty((0,) + CANONICAL_PLANE_SHAPE, dtype=np.float16),
        "visit_counts": np.empty((0, ACTION_SPACE_SIZE), dtype=np.uint16),
        "legal_masks": np.empty((0, ACTION_SPACE_SIZE), dtype=np.uint8),
        "values": np.empty((0,), dtype=np.int8),
        "selected": np.empty((0,), dtype=np.uint16),
        "to_play": np.empty((0,), dtype=np.uint8),
        "game_id": np.empty((0,), dtype=np.uint32),
        "ply": np.empty((0,), dtype=np.uint16),
        "state_hash": np.empty((0,), dtype=STATE_HASH_DTYPE),
    }


def _rows_to_samples(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not rows:
        raise SelfPlayValidationError("a self-play run must contain at least one row")
    samples = {
        "planes": np.stack([row["planes"] for row in rows], axis=0).astype(
            np.float16, copy=False
        ),
        "visit_counts": np.stack(
            [row["visit_counts"] for row in rows], axis=0
        ).astype(np.uint16, copy=False),
        "legal_masks": np.stack(
            [row["legal_masks"] for row in rows], axis=0
        ).astype(np.uint8, copy=False),
        "values": np.asarray([row["value"] for row in rows], dtype=np.int8),
        "selected": np.asarray(
            [row["selected"] for row in rows], dtype=np.uint16
        ),
        "to_play": np.asarray([row["to_play"] for row in rows], dtype=np.uint8),
        "game_id": np.asarray([row["game_id"] for row in rows], dtype=np.uint32),
        "ply": np.asarray([row["ply"] for row in rows], dtype=np.uint16),
        "state_hash": np.asarray(
            [row["state_hash"] for row in rows], dtype=STATE_HASH_DTYPE
        ),
    }
    return validate_sample_arrays(samples)


def _canonical_search_row(
    state: FastState,
    result: Any,
    selected_action: int,
    *,
    game_id: int,
    ply: int,
) -> dict[str, Any]:
    """Convert an absolute root search result into one canonical training row."""

    legal_mask = np.asarray(result.legal_mask, dtype=np.uint8).reshape(-1)
    visits = np.asarray(result.visit_counts, dtype=np.int64).reshape(-1)
    if legal_mask.size != ACTION_SPACE_SIZE or visits.size != ACTION_SPACE_SIZE:
        raise SelfPlayValidationError("MCTS returned an invalid action vector")
    if not state.is_legal_action(selected_action):
        raise SelfPlayValidationError("MCTS selected an illegal action")
    if int(visits[selected_action]) <= 0:
        raise SelfPlayValidationError("selected action has no root MCTS visit")
    if np.any(visits[legal_mask == 0] != 0):
        raise SelfPlayValidationError("MCTS visits contain an illegal action")
    if int(visits.sum()) <= 0:
        raise SelfPlayValidationError("MCTS produced an empty visit-count target")
    if int(visits.max()) > np.iinfo(np.uint16).max:
        raise SelfPlayValidationError("MCTS visit count exceeds storage range")

    canonical_mask = np.asarray(
        to_canonical_legal_mask(legal_mask, state.current_player), dtype=np.uint8
    )
    canonical_visits = np.asarray(
        to_canonical_visit_counts(visits, state.current_player), dtype=np.uint16
    )
    canonical_selected = int(
        to_canonical_selected(selected_action, state.current_player)
    )
    return {
        "planes": encode_canonical_planes(
            state.to_reference(), dtype=np.float16
        ),
        "visit_counts": canonical_visits,
        "legal_masks": canonical_mask,
        "value": 0,
        "selected": canonical_selected,
        "to_play": int(state.current_player),
        "game_id": _integer(game_id, "game_id"),
        "ply": _integer(ply, "ply"),
        "state_hash": state.state_hash,
    }


def _config_with_overrides(
    config: SelfPlayConfig | Mapping[str, Any] | None,
    **overrides: Any,
) -> SelfPlayConfig:
    if config is None:
        result = SelfPlayConfig()
    elif isinstance(config, SelfPlayConfig):
        result = config
    elif isinstance(config, Mapping):
        result = SelfPlayConfig(**dict(config))
    else:
        raise TypeError("config must be SelfPlayConfig, a mapping, or None")
    values = {key: value for key, value in overrides.items() if value is not None}
    if "root_dirichlet_noise" in values and "add_root_noise" not in values:
        # An explicit modern spelling must be able to override a config that
        # was constructed with the compatibility alias.
        values["add_root_noise"] = None
    if values:
        result = replace(result, **values)
    return result


def play_game(
    evaluator: Any,
    *,
    game_id: int = 0,
    seed: int = DEFAULT_SEED,
    config: SelfPlayConfig | Mapping[str, Any] | None = None,
    simulations: Optional[int] = None,
    max_plies: Optional[int] = None,
    temperature: Optional[float] = None,
    temperature_cutoff: Optional[int] = None,
    c_puct: Optional[float] = None,
    root_dirichlet_noise: Optional[bool] = None,
    dirichlet_alpha: Optional[float] = None,
    dirichlet_epsilon: Optional[float] = None,
) -> SelfPlayGameResult:
    """Play one game controlled by one evaluator and one PUCT policy.

    ``evaluator`` is used by both players.  The per-game NumPy generator in
    ``PUCTMCTS`` controls both root noise and temperature sampling, so a game
    is reproducible from ``seed`` without hidden global randomness.
    """

    _validate_evaluator(evaluator)
    game_id = _integer(game_id, "game_id")
    if game_id > np.iinfo(np.uint32).max:
        raise ValueError("game_id must fit in uint32 sample storage")
    seed = _integer(seed, "seed")
    cfg = _config_with_overrides(
        config,
        simulations=simulations,
        max_plies=max_plies,
        temperature=temperature,
        temperature_cutoff=temperature_cutoff,
        c_puct=c_puct,
        root_dirichlet_noise=root_dirichlet_noise,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
    )
    # A direct one-game call uses its explicit seed while preserving all
    # search controls from the worker config.
    mcts = PUCTMCTS(evaluator, config=cfg.mcts_config(seed))
    state = FastState.initial()
    repetitions: Counter[str] = Counter((state.state_hash,))
    rows: list[dict[str, Any]] = []
    winner: Optional[int] = None
    termination_reason = "max_plies"
    ply = 0

    while ply < cfg.max_plies and not state.is_terminal:
        result = mcts.search(state)
        move_temperature = (
            cfg.temperature if ply < cfg.temperature_cutoff else 0.0
        )
        # Zero-visit children are expected during temperature sampling; the
        # shared selector works in log space and may encounter log(0) while
        # assigning those zero weights.  Suppress only that harmless warning.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            selected_action = result.select_action(
                temperature=move_temperature,
                rng=mcts.rng,
            )
        rows.append(
            _canonical_search_row(
                state,
                result,
                selected_action,
                game_id=game_id,
                ply=ply,
            )
        )
        state = state.apply_action(selected_action)
        ply += 1

        if state.winner is not None:
            winner = int(state.winner)
            termination_reason = "win"
            break

        repetitions[state.state_hash] += 1
        if repetitions[state.state_hash] >= 3:
            termination_reason = "threefold_repetition"
            break

    for row in rows:
        row["value"] = (
            0 if winner is None else (1 if int(row["to_play"]) == winner else -1)
        )

    return SelfPlayGameResult(
        rows=tuple(rows),
        winner=winner,
        termination_reason=termination_reason,
        plies=ply,
        game_id=game_id,
        seed=seed,
    )


play_self_play_game = play_game
play_mcts_game = play_game


def generate_self_play_games(
    evaluator: Any,
    *,
    config: SelfPlayConfig | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> tuple[SelfPlayGameResult, ...]:
    """Generate this worker's disjoint game-id slice with one evaluator."""

    cfg = _config_with_overrides(config, **overrides)
    _validate_evaluator(evaluator)
    return tuple(
        play_game(
            evaluator,
            game_id=game_id,
            seed=cfg.seed + game_id,
            config=cfg,
        )
        for game_id in cfg.game_ids
    )


def generate_self_play_run(
    evaluator: Any,
    *,
    checkpoint_sha256: str,
    config: SelfPlayConfig | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> SelfPlayRun:
    """Generate and validate all rows before any file is published."""

    digest = _digest(checkpoint_sha256)
    cfg = _config_with_overrides(config, **overrides)
    games = generate_self_play_games(evaluator, config=cfg)
    rows = [row for game in games for row in game.rows]
    samples = _rows_to_samples(rows)
    reasons = dict(Counter(game.termination_reason for game in games))
    if sum(reasons.values()) != cfg.games:
        raise SelfPlayValidationError("termination reason count does not equal game count")
    return SelfPlayRun(
        samples=samples,
        games=games,
        termination_reasons=reasons,
        config=cfg,
        checkpoint_sha256=digest,
    )


def generate_self_play_samples(
    evaluator: Any,
    *,
    config: SelfPlayConfig | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, np.ndarray]:
    """Return validated MCTS visit-count samples without writing a shard."""

    # A digest is not needed for this in-memory helper.  Keep it explicit and
    # deterministic rather than inventing a fake checkpoint provenance value.
    return generate_self_play_run(
        evaluator,
        checkpoint_sha256=NO_SHARD_SHA256,
        config=config,
        **overrides,
    ).samples


def generate_self_play(
    checkpoint: str | Path | FrozenBestCheckpoint,
    *,
    config: SelfPlayConfig | Mapping[str, Any] | None = None,
    device: str = "cpu",
    autocast: bool = False,
    **overrides: Any,
) -> SelfPlayRun:
    """Load one local ``best`` checkpoint and return a complete self-play run."""

    frozen = (
        checkpoint
        if isinstance(checkpoint, FrozenBestCheckpoint)
        else load_frozen_best_checkpoint(
            checkpoint,
            device=device,
            autocast=autocast,
        )
    )
    return generate_self_play_run(
        frozen.evaluator,
        checkpoint_sha256=frozen.sha256,
        config=config,
        **overrides,
    )


run_self_play = generate_self_play


def _output_path(
    output: str | Path,
    config: SelfPlayConfig,
) -> Path:
    path = Path(output).expanduser()
    if path.suffix.lower() == ".jsonl":
        raise ValueError("local MCTS self-play writes NPZ shards, not JSONL")
    if path.suffix.lower() != ".npz":
        return path / f"g{config.generation:04d}-w{config.worker_id:04d}.npz"
    if config.workers > 1:
        stem = path.stem
        if not re.search(r"-w[0-9]+\Z", stem):
            path = path.with_name(f"{stem}-w{config.worker_id:04d}{path.suffix}")
    return path


def _default_manifest_path(shard: Path) -> Path:
    return shard.with_suffix(".manifest.json")


def _worker_manifest_path(path: str | Path, worker_id: int) -> Path:
    """Add a worker suffix without breaking ``foo.manifest.json`` naming."""

    candidate = Path(path).expanduser()
    suffix = ".manifest.json"
    if candidate.name.endswith(suffix):
        stem = candidate.name[: -len(suffix)]
        if not re.search(r"-w[0-9]+\Z", stem):
            stem = f"{stem}-w{worker_id:04d}"
        return candidate.with_name(stem + suffix)
    if not re.search(r"-w[0-9]+\Z", candidate.stem):
        return candidate.with_name(
            f"{candidate.stem}-w{worker_id:04d}{candidate.suffix}"
        )
    return candidate


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _atomic_install_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if descriptor != -1:
            os.close(descriptor)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _write_shard_transactionally(
    path: str | Path,
    samples: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stage a verified pair and publish its manifest before the NPZ.

    The final directory contains no visible file until the complete staged
    pair has passed ``write_shard``.  The manifest is installed first and the
    NPZ second: if a process is interrupted between the two final renames,
    replay discovery sees no NPZ candidate and therefore cannot ingest a
    half-written sample.  Normal exceptions remove the exact orphan too.
    """

    target = Path(path).expanduser()
    if target.suffix.lower() != ".npz":
        raise ValueError("self-play shard path must end in .npz")
    target_manifest = (
        Path(manifest_path).expanduser()
        if manifest_path is not None
        else _default_manifest_path(target)
    )
    if target.exists() or target_manifest.exists():
        raise FileExistsError(
            f"refusing to overwrite an existing shard or manifest: {target}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{target.stem}.stage-", dir=target.parent)
    )
    stage_shard = stage_dir / target.name
    stage_manifest = stage_dir / target_manifest.name
    published_manifest = False
    published_shard = False
    try:
        normalized = write_shard(
            stage_shard,
            samples,
            manifest,
            manifest_path=stage_manifest,
        )
        # Read the validated manifest before moving anything to its final
        # location.  This also makes cross-directory manifest paths safe.
        manifest_bytes = stage_manifest.read_bytes()
        if target_manifest.parent == target.parent:
            os.replace(stage_manifest, target_manifest)
            published_manifest = True
        else:
            _atomic_install_bytes(target_manifest, manifest_bytes)
            published_manifest = True
        os.replace(stage_shard, target)
        published_shard = True
        _fsync_directory(target.parent)
        if target_manifest.parent != target.parent:
            _fsync_directory(target_manifest.parent)
        return normalized
    except BaseException:
        # A previously existing pair was ruled out above, so deleting these
        # exact newly published paths cannot destroy user data.  Once both
        # paths are present the pair is valid and should survive an fsync
        # failure; otherwise remove any visible partial publication.
        if published_shard and not target_manifest.exists():
            try:
                target.unlink()
            except FileNotFoundError:
                pass
        if published_manifest and not published_shard:
            try:
                target_manifest.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _load_or_validate_source(
    checkpoint: str | Path | FrozenBestCheckpoint | None,
    evaluator: Any,
    checkpoint_sha256: Optional[str],
    *,
    device: str,
    autocast: bool,
) -> tuple[Any, str, Optional[FrozenBestCheckpoint]]:
    if checkpoint is not None and evaluator is not None:
        raise ValueError("pass checkpoint or evaluator, not both")
    if isinstance(checkpoint, FrozenBestCheckpoint):
        if checkpoint_sha256 is not None and _digest(checkpoint_sha256) != checkpoint.sha256:
            raise SelfPlayValidationError("provided checkpoint digest disagrees with loaded best")
        return checkpoint.evaluator, checkpoint.sha256, checkpoint
    if checkpoint is not None:
        frozen = load_frozen_best_checkpoint(
            checkpoint,
            device=device,
            autocast=autocast,
        )
        if checkpoint_sha256 is not None and _digest(checkpoint_sha256) != frozen.sha256:
            raise SelfPlayValidationError("provided checkpoint digest disagrees with checkpoint bytes")
        return frozen.evaluator, frozen.sha256, frozen
    if evaluator is None:
        raise ValueError("a local best checkpoint is required for self-play")
    _validate_evaluator(evaluator)
    if checkpoint_sha256 is None:
        raise ValueError(
            "checkpoint_sha256 is required when using a programmatic local evaluator"
        )
    return evaluator, _digest(checkpoint_sha256), None


def write_self_play_shard(
    output: str | Path,
    *,
    checkpoint: str | Path | FrozenBestCheckpoint | None = None,
    evaluator: Any = None,
    checkpoint_sha256: Optional[str] = None,
    manifest_path: str | Path | None = None,
    config: SelfPlayConfig | Mapping[str, Any] | None = None,
    device: str = "cpu",
    autocast: bool = False,
    generation: Optional[int] = None,
    games: Optional[int] = None,
    simulations: Optional[int] = None,
    max_plies: Optional[int] = None,
    seed: Optional[int] = None,
    temperature: Optional[float] = None,
    temperature_cutoff: Optional[int] = None,
    c_puct: Optional[float] = None,
    root_dirichlet_noise: Optional[bool] = None,
    dirichlet_alpha: Optional[float] = None,
    dirichlet_epsilon: Optional[float] = None,
    workers: Optional[int] = None,
    worker_id: Optional[int] = None,
) -> dict[str, Any]:
    """Generate and atomically publish one local MCTS self-play shard.

    Production callers pass ``checkpoint``.  The explicit evaluator/digest
    path exists for unit tests and for callers that have already loaded one
    trusted local best checkpoint; it still requires provenance and never
    permits a rule-only player.
    """

    cfg = _config_with_overrides(
        config,
        generation=generation,
        games=games,
        simulations=simulations,
        max_plies=max_plies,
        seed=seed,
        temperature=temperature,
        temperature_cutoff=temperature_cutoff,
        c_puct=c_puct,
        root_dirichlet_noise=root_dirichlet_noise,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
        workers=workers,
        worker_id=worker_id,
    )
    source, digest, frozen = _load_or_validate_source(
        checkpoint,
        evaluator,
        checkpoint_sha256,
        device=device,
        autocast=autocast,
    )
    run = generate_self_play_run(
        source,
        checkpoint_sha256=digest,
        config=cfg,
    )
    shard = _output_path(output, cfg)
    shard_manifest = manifest_path
    if shard_manifest is not None and cfg.workers > 1:
        shard_manifest = _worker_manifest_path(shard_manifest, cfg.worker_id)
    metadata = {
        "source": SELF_PLAY_SOURCE,
        "generator": "ai.self_play",
        "policy_target": POLICY_TARGET,
        "checkpoint_identity": "best",
        "checkpoint_generation": None if frozen is None else frozen.generation,
        "seed": cfg.seed,
        "game_ids": list(cfg.game_ids),
        "max_plies": cfg.max_plies,
        "workers": cfg.workers,
        "worker_id": cfg.worker_id,
        "external_services": False,
    }
    manifest = make_manifest(
        generation=cfg.generation,
        checkpoint_sha256=digest,
        mcts=cfg.manifest_mcts(),
        seed_range=cfg.seed_range,
        games=cfg.games,
        samples=run.sample_count,
        termination_reasons=run.termination_reasons,
        shard_sha256=NO_SHARD_SHA256,
        source=SELF_PLAY_SOURCE,
        metadata=metadata,
        provenance={
            "source": SELF_PLAY_SOURCE,
            "checkpoint_sha256": digest,
            "checkpoint": None if frozen is None else str(frozen.path),
            "checkpoint_identity": "best",
        },
        rules={
            "ruleset_version": RULESET_VERSION,
            "encoding_version": ENCODING_VERSION,
        },
    )
    return _write_shard_transactionally(
        shard,
        run.samples,
        manifest,
        manifest_path=shard_manifest,
    )


generate_and_write = write_self_play_shard
write_mcts_shard = write_self_play_shard
build_self_play_shard = write_self_play_shard


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate one local Quoridor PUCT self-play NPZ shard."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/replay"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--autocast", action="store_true")
    parser.add_argument("--generation", type=int, default=DEFAULT_GENERATION)
    parser.add_argument("--games", type=int, default=DEFAULT_GAMES)
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--temperature-cutoff",
        type=int,
        default=DEFAULT_TEMPERATURE_CUTOFF,
    )
    parser.add_argument("--c-puct", type=float, default=DEFAULT_C_PUCT)
    parser.add_argument("--dirichlet-alpha", type=float, default=DEFAULT_DIRICHLET_ALPHA)
    parser.add_argument("--dirichlet-epsilon", type=float, default=DEFAULT_DIRICHLET_EPSILON)
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument(
        "--root-noise",
        dest="root_dirichlet_noise",
        action="store_true",
        default=True,
    )
    noise.add_argument(
        "--no-root-noise",
        dest="root_dirichlet_noise",
        action="store_false",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--worker-id", type=int, default=DEFAULT_WORKER_ID)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = write_self_play_shard(
        args.output,
        checkpoint=args.checkpoint,
        manifest_path=args.manifest,
        device=args.device,
        autocast=args.autocast,
        generation=args.generation,
        games=args.games,
        simulations=args.simulations,
        max_plies=args.max_plies,
        seed=args.seed,
        temperature=args.temperature,
        temperature_cutoff=args.temperature_cutoff,
        c_puct=args.c_puct,
        root_dirichlet_noise=args.root_dirichlet_noise,
        dirichlet_alpha=args.dirichlet_alpha,
        dirichlet_epsilon=args.dirichlet_epsilon,
        workers=args.workers,
        worker_id=args.worker_id,
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through ``python -m``.
    raise SystemExit(main())


__all__ = [
    "DEFAULT_C_PUCT",
    "DEFAULT_DIRICHLET_ALPHA",
    "DEFAULT_DIRICHLET_EPSILON",
    "DEFAULT_GAMES",
    "DEFAULT_GENERATION",
    "DEFAULT_MAX_PLIES",
    "DEFAULT_SEED",
    "DEFAULT_SIMULATIONS",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TEMPERATURE_CUTOFF",
    "DEFAULT_WORKER_ID",
    "DEFAULT_WORKERS",
    "FrozenBestCheckpoint",
    "POLICY_TARGET",
    "SELF_PLAY_SOURCE",
    "SelfPlayConfig",
    "SelfPlayError",
    "SelfPlayGameResult",
    "SelfPlayRun",
    "SelfPlayValidationError",
    "build_arg_parser",
    "build_self_play_shard",
    "generate_and_write",
    "generate_self_play",
    "generate_self_play_games",
    "generate_self_play_run",
    "generate_self_play_samples",
    "load_frozen_best_checkpoint",
    "main",
    "play_game",
    "play_mcts_game",
    "play_self_play_game",
    "run_self_play",
    "write_mcts_shard",
    "write_self_play_shard",
]
