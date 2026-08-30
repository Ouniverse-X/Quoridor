"""Strict, deterministic replay discovery for local MCTS self-play.

The replay buffer is deliberately a *reader* of committed NPZ shards.  A
shard is admitted only after the NPZ payload, its sidecar manifest, and the
manifest's byte digest have all passed the frozen
:mod:`ai.sample_store` contract.

The storage directory can contain several worker shards for a generation::

    data/replay/g0001-w0000.npz
    data/replay/g0001-w0001.npz
    data/replay/g0002-w0000.npz

All files belonging to a generation are retained together.  The buffer then
retains the newest ``max_generations`` generations and, if necessary, takes a
seeded deterministic subset of their rows to satisfy ``max_samples``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np

from .sample_store import (
    SAMPLE_FIELDS,
    ManifestValidationError,
    SampleContractError,
    read_manifest,
    read_shard_with_manifest,
)
from .spec import ACTION_SPACE_SIZE, ENCODING_VERSION, RULESET_VERSION


SELF_PLAY_SOURCE = "local-mcts-self-play"
POLICY_TARGET = "visit-counts"
DEFAULT_MAX_GENERATIONS = 8
DEFAULT_MAX_SAMPLES = 1_000_000
DEFAULT_REPLAY_SEED = 0

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_GENERATION_PATTERNS = (
    re.compile(r"^g(?P<generation>[0-9]+)(?:[-_].*)?\.npz\Z"),
    re.compile(r"^generation[-_](?P<generation>[0-9]+)(?:[-_].*)?\.npz\Z"),
)


class ReplayBufferError(RuntimeError):
    """Base error for replay discovery and sampling failures."""


class ReplayShardValidationError(ReplayBufferError):
    """Raised when a discovered shard is not a committed L6 self-play shard."""


class ReplaySamplingError(ReplayBufferError):
    """Raised when a requested sample cannot be produced."""


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < 0 or (result == 0 and not allow_zero):
        minimum = 0 if allow_zero else 1
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _sha256(value: Any, name: str = "checkpoint_sha256") -> str:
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


def _checkpoint_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _empty_arrays() -> dict[str, np.ndarray]:
    """Return a correctly typed empty batch for an empty buffer."""

    return {
        "planes": np.empty((0, 7, 9, 9), dtype=np.float16),
        "visit_counts": np.empty((0, ACTION_SPACE_SIZE), dtype=np.uint16),
        "legal_masks": np.empty((0, ACTION_SPACE_SIZE), dtype=np.uint8),
        "values": np.empty((0,), dtype=np.int8),
        "selected": np.empty((0,), dtype=np.uint16),
        "to_play": np.empty((0,), dtype=np.uint8),
        "game_id": np.empty((0,), dtype=np.uint32),
        "ply": np.empty((0,), dtype=np.uint16),
        "state_hash": np.empty((0,), dtype="S71"),
    }


def _concat_arrays(batches: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not batches:
        return _empty_arrays()
    return {
        name: np.concatenate([np.asarray(batch[name]) for batch in batches], axis=0)
        for name in SAMPLE_FIELDS
    }


def _slice_arrays(
    arrays: Mapping[str, np.ndarray], indices: np.ndarray
) -> dict[str, np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    return {name: np.asarray(arrays[name])[indices].copy() for name in SAMPLE_FIELDS}


def _filename_generation(path: Path) -> Optional[int]:
    for pattern in _GENERATION_PATTERNS:
        match = pattern.match(path.name)
        if match is not None:
            return int(match.group("generation"))
    return None


def _validate_self_play_manifest(
    path: Path,
    manifest: Mapping[str, Any],
    *,
    expected_checkpoint_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Validate the L6-specific provenance layered on sample_store."""

    if manifest.get("source") != SELF_PLAY_SOURCE:
        raise ReplayShardValidationError(
            f"{path}: source must be {SELF_PLAY_SOURCE!r}; refusing to mix other data"
        )
    if manifest.get("ruleset_version") != RULESET_VERSION:
        raise ReplayShardValidationError(f"{path}: incompatible ruleset_version")
    if manifest.get("encoding_version") != ENCODING_VERSION:
        raise ReplayShardValidationError(f"{path}: incompatible encoding_version")
    if manifest.get("action_space_size") != ACTION_SPACE_SIZE:
        raise ReplayShardValidationError(f"{path}: incompatible action_space_size")

    mcts = manifest.get("mcts")
    if not isinstance(mcts, Mapping):
        raise ReplayShardValidationError(f"{path}: mcts metadata is missing")
    if mcts.get("type") not in {"puct", "local-puct"}:
        raise ReplayShardValidationError(f"{path}: shard is not marked as PUCT data")
    if mcts.get("policy_target") != POLICY_TARGET:
        raise ReplayShardValidationError(
            f"{path}: policy target must be MCTS visit counts"
        )
    simulations = mcts.get("simulations")
    if isinstance(simulations, bool) or not isinstance(simulations, (int, np.integer)):
        raise ReplayShardValidationError(f"{path}: mcts.simulations is invalid")
    if int(simulations) <= 0:
        raise ReplayShardValidationError(
            f"{path}: a self-play shard must contain positive MCTS simulations"
        )

    checkpoint_sha = _sha256(manifest.get("checkpoint_sha256"), "checkpoint_sha256")
    if expected_checkpoint_sha256 is not None and checkpoint_sha != expected_checkpoint_sha256:
        raise ReplayShardValidationError(
            f"{path}: checkpoint_sha256 does not match the expected checkpoint"
        )

    metadata = manifest.get("metadata")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ReplayShardValidationError(f"{path}: metadata must be an object")
    if metadata is not None and metadata.get("external_services") is not False:
        raise ReplayShardValidationError(
            f"{path}: replay data must declare external_services=false"
        )
    provenance = manifest.get("provenance")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise ReplayShardValidationError(f"{path}: provenance must be an object")

    filename_generation = _filename_generation(path)
    if filename_generation is not None and filename_generation != int(manifest["generation"]):
        raise ReplayShardValidationError(
            f"{path}: filename generation disagrees with manifest generation"
        )
    return dict(manifest)


def _validate_rows(
    path: Path,
    arrays: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
) -> None:
    """Check invariants not expressible by the generic NPZ contract."""

    count = int(arrays["planes"].shape[0])
    if count != int(manifest["samples"]):
        raise ReplayShardValidationError(f"{path}: manifest sample count mismatch")
    if count == 0:
        raise ReplayShardValidationError(f"{path}: empty self-play shards are not committed")

    visits = np.asarray(arrays["visit_counts"])
    masks = np.asarray(arrays["legal_masks"], dtype=bool)
    selected = np.asarray(arrays["selected"], dtype=np.int64)
    rows = np.arange(count)
    expected_simulations = int(manifest["mcts"]["simulations"])
    if np.any(visits.sum(axis=1, dtype=np.uint64) != expected_simulations):
        raise ReplayShardValidationError(
            f"{path}: visit counts do not sum to mcts.simulations"
        )
    if np.any(visits[~masks] != 0):
        raise ReplayShardValidationError(f"{path}: illegal actions have visit counts")
    if np.any(visits[rows, selected] <= 0):
        raise ReplayShardValidationError(
            f"{path}: selected action must have positive MCTS visits"
        )

    # The engine records a pre-action state at each ply.  A worker may contain
    # several games, so only enforce monotonicity within each game.
    game_ids = np.asarray(arrays["game_id"], dtype=np.uint32)
    plies = np.asarray(arrays["ply"], dtype=np.uint16)
    if np.unique(game_ids).size != int(manifest["games"]):
        raise ReplayShardValidationError(
            f"{path}: row game ids do not match manifest games count"
        )
    for game_id in np.unique(game_ids):
        game_rows = np.flatnonzero(game_ids == game_id)
        if game_rows.size and not np.array_equal(
            plies[game_rows], np.arange(game_rows.size, dtype=np.uint16)
        ):
            raise ReplayShardValidationError(
                f"{path}: ply values must start at zero and increase by one per game"
            )


@dataclass(frozen=True, slots=True)
class ReplayShard:
    """One verified shard and its in-memory arrays."""

    path: Path
    manifest_path: Path
    manifest: dict[str, Any]
    arrays: dict[str, np.ndarray]

    @property
    def generation(self) -> int:
        return int(self.manifest["generation"])

    @property
    def samples(self) -> int:
        return int(self.arrays["planes"].shape[0])

    @property
    def checkpoint_sha256(self) -> str:
        return str(self.manifest["checkpoint_sha256"])


def read_replay_shard(
    path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    expected_checkpoint_sha256: Optional[str] = None,
) -> ReplayShard:
    """Read and strictly validate one L6 NPZ/manifest pair."""

    shard_path = Path(path)
    if shard_path.suffix.lower() != ".npz":
        raise ReplayShardValidationError(
            f"{shard_path}: replay only accepts NPZ shards"
        )
    expected = (
        None
        if expected_checkpoint_sha256 is None
        else _sha256(expected_checkpoint_sha256, "expected_checkpoint_sha256")
    )
    resolved_manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else _resolve_replay_manifest_path(shard_path)
    )
    try:
        arrays, manifest = read_shard_with_manifest(
            shard_path,
            manifest_path=resolved_manifest_path,
        )
    except (OSError, ValueError, SampleContractError) as exc:
        raise ReplayShardValidationError(f"{shard_path}: invalid committed shard") from exc

    manifest = _validate_self_play_manifest(
        shard_path,
        manifest,
        expected_checkpoint_sha256=expected,
    )
    _validate_rows(shard_path, arrays, manifest)
    return ReplayShard(shard_path, resolved_manifest_path, manifest, arrays)


def _resolve_replay_manifest_path(shard_path: Path) -> Path:
    """Resolve a conventional or explicitly named verified sidecar."""

    primary = shard_path.with_suffix(".manifest.json")
    if primary.is_file():
        return primary
    alternate = shard_path.with_name(shard_path.name + ".manifest.json")
    if alternate.is_file():
        return alternate

    # ``write_self_play_shard`` accepts an explicit sidecar path.  Discover
    # it without trusting names by matching the manifest's digest to the
    # exact NPZ bytes.  Ambiguous matches are rejected rather than guessed.
    digest = _file_digest(shard_path)
    matches: list[Path] = []
    for candidate in sorted(shard_path.parent.glob("*.manifest.json")):
        try:
            manifest = read_manifest(candidate)
        except (OSError, ValueError, ManifestValidationError):
            continue
        if manifest.get("shard_sha256") == digest:
            matches.append(candidate)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ReplayShardValidationError(
            f"{shard_path}: multiple manifests match the shard digest"
        )
    return primary


def discover_replay_shards(
    root: str | Path,
    *,
    expected_checkpoint: str | Path | None = None,
    expected_checkpoint_sha256: str | None = None,
    recursive: bool = True,
) -> tuple[ReplayShard, ...]:
    """Discover every committed local-MCTS shard under ``root``.

    The function is intentionally strict: an NPZ-looking file that is
    present in the replay directory but malformed aborts discovery instead of
    being skipped.  Non-NPZ data paths are rejected.
    """

    root_path = Path(root)
    if root_path.suffix.lower() in {".jsonl", ".json"} and not root_path.is_dir():
        raise ReplayBufferError(
            "ReplayBuffer accepts only a directory or NPZ shard"
        )
    if not root_path.exists():
        raise FileNotFoundError(root_path)

    if expected_checkpoint is not None and expected_checkpoint_sha256 is not None:
        raise ValueError("pass expected_checkpoint or expected_checkpoint_sha256, not both")
    if expected_checkpoint is not None:
        expected_checkpoint_sha256 = _checkpoint_digest(expected_checkpoint)
    expected = (
        None
        if expected_checkpoint_sha256 is None
        else _sha256(expected_checkpoint_sha256, "expected_checkpoint_sha256")
    )

    if root_path.is_file():
        candidates = [root_path]
    elif recursive:
        candidates = sorted(root_path.rglob("*.npz"))
    else:
        candidates = sorted(root_path.glob("*.npz"))

    # Staging files created by self_play are hidden and are never committed
    # candidates.  A visible partial NPZ is intentionally not skipped.
    if root_path.is_dir():
        try:
            relative_parts = lambda path: path.relative_to(root_path).parts
        except ValueError:  # pragma: no cover - root_path is the candidate root.
            relative_parts = lambda path: path.parts
        candidates = [
            path
            for path in candidates
            if not any(part.startswith(".") for part in relative_parts(path))
        ]
    else:
        candidates = [path for path in candidates if not path.name.startswith(".")]
    shards = []
    for path in candidates:
        shards.append(
            read_replay_shard(path, expected_checkpoint_sha256=expected)
        )
    checkpoint_by_generation: dict[int, str] = {}
    game_ids_by_generation: dict[int, set[int]] = {}
    for shard in shards:
        generation = shard.generation
        previous_checkpoint = checkpoint_by_generation.setdefault(
            generation, shard.checkpoint_sha256
        )
        if previous_checkpoint != shard.checkpoint_sha256:
            raise ReplayShardValidationError(
                f"generation {generation} mixes different checkpoint digests"
            )
        seen_game_ids = game_ids_by_generation.setdefault(generation, set())
        current_game_ids = {
            int(value) for value in np.unique(shard.arrays["game_id"])
        }
        if seen_game_ids.intersection(current_game_ids):
            raise ReplayShardValidationError(
                f"generation {generation} contains duplicate game ids across shards"
            )
        seen_game_ids.update(current_game_ids)
    return tuple(
        sorted(
            shards,
            key=lambda shard: (shard.generation, str(shard.path)),
        )
    )


class ReplayBuffer:
    """A deterministic in-memory view over the newest verified generations."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        max_generations: int = DEFAULT_MAX_GENERATIONS,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        seed: int = DEFAULT_REPLAY_SEED,
        expected_checkpoint: str | Path | None = None,
        expected_checkpoint_sha256: str | None = None,
        recursive: bool = True,
        auto_load: bool = True,
    ) -> None:
        self.root = None if root is None else Path(root)
        self.max_generations = _positive_int(max_generations, "max_generations")
        self.max_samples = _positive_int(max_samples, "max_samples")
        self.seed = _positive_int(seed, "seed", allow_zero=True)
        if expected_checkpoint is not None and expected_checkpoint_sha256 is not None:
            raise ValueError("pass expected_checkpoint or expected_checkpoint_sha256, not both")
        self.expected_checkpoint = (
            None if expected_checkpoint is None else Path(expected_checkpoint)
        )
        self.expected_checkpoint_sha256 = (
            None
            if expected_checkpoint_sha256 is None
            else _sha256(expected_checkpoint_sha256, "expected_checkpoint_sha256")
        )
        self.recursive = bool(recursive)
        self._shards: tuple[ReplayShard, ...] = ()
        self._arrays = _empty_arrays()
        self._all_arrays = _empty_arrays()
        self._selected_indices = np.empty((0,), dtype=np.int64)
        if auto_load and self.root is not None:
            self.refresh()

    @classmethod
    def from_directory(cls, root: str | Path, **kwargs: Any) -> "ReplayBuffer":
        return cls(root, **kwargs)

    @classmethod
    def discover(cls, root: str | Path, **kwargs: Any) -> tuple[ReplayShard, ...]:
        """Convenience class API for strict discovery without retention."""

        return discover_replay_shards(root, **kwargs)

    def refresh(self) -> "ReplayBuffer":
        if self.root is None:
            raise ReplayBufferError("cannot refresh a buffer without a root directory")
        expected = self.expected_checkpoint_sha256
        if self.expected_checkpoint is not None:
            expected = _checkpoint_digest(self.expected_checkpoint)
        discovered = discover_replay_shards(
            self.root,
            expected_checkpoint_sha256=expected,
            recursive=self.recursive,
        )
        generations = sorted({shard.generation for shard in discovered})
        retained_generations = set(generations[-self.max_generations :])
        retained = tuple(
            shard for shard in discovered if shard.generation in retained_generations
        )
        # Discovery is sorted, so concatenation is stable across processes and
        # filesystems.  The cap uses a local RNG recreated from ``seed`` on
        # each refresh, making restart/resume selection deterministic.
        all_arrays = _concat_arrays([shard.arrays for shard in retained])
        total = int(all_arrays["planes"].shape[0])
        if total > self.max_samples:
            rng = np.random.default_rng(self.seed)
            indices = np.sort(
                rng.choice(total, size=self.max_samples, replace=False).astype(
                    np.int64,
                    copy=False,
                )
            )
            arrays = _slice_arrays(all_arrays, indices)
        else:
            indices = np.arange(total, dtype=np.int64)
            arrays = {name: value.copy() for name, value in all_arrays.items()}

        self._shards = retained
        self._all_arrays = all_arrays
        self._selected_indices = indices
        self._arrays = arrays
        return self

    def load(self, root: str | Path | None = None) -> "ReplayBuffer":
        """(Re)load committed shards, optionally changing the root."""

        if root is not None:
            self.root = Path(root)
        return self.refresh()

    @property
    def shards(self) -> tuple[ReplayShard, ...]:
        return self._shards

    @property
    def shard_paths(self) -> tuple[Path, ...]:
        return tuple(shard.path for shard in self._shards)

    @property
    def generations(self) -> tuple[int, ...]:
        return tuple(sorted({shard.generation for shard in self._shards}))

    @property
    def generation_ids(self) -> tuple[int, ...]:
        return self.generations

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        return {name: value.copy() for name, value in self._arrays.items()}

    @property
    def data(self) -> dict[str, np.ndarray]:
        return self.arrays

    @property
    def total_samples(self) -> int:
        return int(self._arrays["planes"].shape[0])

    @property
    def available_samples(self) -> int:
        return int(self._all_arrays["planes"].shape[0])

    @property
    def generation_counts(self) -> dict[int, int]:
        return {
            generation: sum(shard.samples for shard in self._shards if shard.generation == generation)
            for generation in self.generations
        }

    def __len__(self) -> int:
        return self.total_samples

    def __iter__(self):
        return iter(self._arrays["planes"])

    def sample(
        self,
        batch_size: int,
        *,
        seed: Optional[int] = None,
        replace: bool = False,
    ) -> dict[str, np.ndarray]:
        """Return a deterministic batch of verified rows.

        A fresh generator is used for every call.  Therefore supplying the
        same ``seed`` (or relying on the buffer seed) returns byte-identical
        batches across repeated calls and process restarts.
        """

        batch_size = _positive_int(batch_size, "batch_size")
        if not isinstance(replace, (bool, np.bool_)):
            raise ValueError("replace must be boolean")
        total = self.total_samples
        if total == 0:
            raise ReplaySamplingError("cannot sample from an empty replay buffer")
        if not replace and batch_size > total:
            raise ReplaySamplingError(
                f"requested {batch_size} rows but only {total} are available"
            )
        actual_seed = self.seed if seed is None else _positive_int(seed, "seed", allow_zero=True)
        rng = np.random.default_rng(actual_seed)
        indices = rng.choice(total, size=batch_size, replace=bool(replace))
        return _slice_arrays(self._arrays, np.asarray(indices, dtype=np.int64))

    get_batch = sample
    deterministic_sample = sample
    sample_batch = sample

    def rows(self) -> Iterable[dict[str, Any]]:
        """Yield copied row dictionaries for small diagnostics."""

        for index in range(self.total_samples):
            yield {
                name: self._arrays[name][index].copy()
                for name in SAMPLE_FIELDS
            }


Replay = ReplayBuffer
load_replay_shards = discover_replay_shards
discover = discover_replay_shards


__all__ = [
    "DEFAULT_MAX_GENERATIONS",
    "DEFAULT_MAX_SAMPLES",
    "DEFAULT_REPLAY_SEED",
    "POLICY_TARGET",
    "Replay",
    "ReplayBuffer",
    "ReplayBufferError",
    "ReplaySamplingError",
    "ReplayShard",
    "ReplayShardValidationError",
    "SELF_PLAY_SOURCE",
    "discover_replay_shards",
    "discover",
    "load_replay_shards",
    "read_replay_shard",
]
