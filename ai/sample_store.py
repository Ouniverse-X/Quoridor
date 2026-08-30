"""Strict local NPZ storage for Quoridor self-play samples.

One shard is a compressed NumPy archive containing only the frozen training
arrays.  A sidecar JSON manifest describes the versions and provenance and
contains the SHA-256 of the final shard.  Both files are replaced atomically.

This module intentionally has no network, API, or model-service dependency.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np

from ai.spec import (
    ACTION_SPACE_SIZE,
    ACTION_SPACE_VERSION,
    ENCODING_VERSION,
    RULESET_VERSION,
    SAMPLE_SCHEMA_VERSION,
)


# The reference engine exposes hashes as ``sha256:<64 lowercase hex>``.
# Keeping that exact ASCII representation in a NumPy S dtype avoids object
# arrays and keeps every row a fixed-width byte field.
STATE_HASH_DTYPE = np.dtype("S71")
STATE_HASH_LENGTH = 71
STATE_HASH_PATTERN = re.compile(rb"sha256:[0-9a-f]{64}\Z")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


SAMPLE_FIELDS = (
    "planes",
    "visit_counts",
    "legal_masks",
    "values",
    "selected",
    "to_play",
    "game_id",
    "ply",
    "state_hash",
)

SAMPLE_DTYPES = {
    "planes": np.dtype("float16"),
    "visit_counts": np.dtype("uint16"),
    "legal_masks": np.dtype("uint8"),
    "values": np.dtype("int8"),
    "selected": np.dtype("uint16"),
    "to_play": np.dtype("uint8"),
    "game_id": np.dtype("uint32"),
    "ply": np.dtype("uint16"),
    "state_hash": STATE_HASH_DTYPE,
}

SAMPLE_ARRAY_DTYPES = SAMPLE_DTYPES
"""Compatibility alias for callers that prefer the longer name."""


MANIFEST_FIELDS = (
    "schema_version",
    "ruleset_version",
    "action_space_version",
    "action_space_size",
    "encoding_version",
    "generation",
    "checkpoint_sha256",
    "mcts",
    "seed_range",
    "games",
    "samples",
    "termination_reasons",
    "shard_sha256",
)


class SampleContractError(ValueError):
    """Raised when sample arrays or a manifest violate the frozen contract."""


class SampleValidationError(SampleContractError):
    """Raised when a sample array has the wrong type, shape, or semantics."""


class ManifestValidationError(SampleContractError):
    """Raised when required manifest metadata is missing or malformed."""


def _path(value: str | os.PathLike[str]) -> Path:
    return Path(value)


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ManifestValidationError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ManifestValidationError(f"{name} must be >= {minimum}")
    return result


def _sha256_hex(value: Any, name: str) -> str:
    """Validate and normalize a bare or ``sha256:``-prefixed digest."""

    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ManifestValidationError(f"{name} must be an ASCII SHA-256") from exc
    if not isinstance(value, str):
        raise ManifestValidationError(f"{name} must be a SHA-256 string")
    if value.startswith("sha256:"):
        value = value[7:]
    if SHA256_PATTERN.fullmatch(value) is None:
        raise ManifestValidationError(
            f"{name} must contain 64 lowercase hexadecimal characters"
        )
    return value


def _state_hash_bytes(value: Any) -> bytes:
    if isinstance(value, np.bytes_):
        value = bytes(value)
    elif isinstance(value, bytes):
        value = bytes(value)
    elif isinstance(value, str):
        try:
            value = value.encode("ascii")
        except UnicodeEncodeError as exc:
            raise SampleValidationError("state_hash must be ASCII") from exc
    else:
        raise SampleValidationError("state_hash values must be str or bytes")

    # NumPy fixed-width fields may contain zero padding when read back.
    value = value.rstrip(b"\x00")
    if STATE_HASH_PATTERN.fullmatch(value) is None:
        raise SampleValidationError(
            "state_hash must be sha256:<64 lowercase hexadecimal characters>"
        )
    return value


def _coerce_integer_array(value: Any, name: str, dtype: np.dtype) -> np.ndarray:
    source = np.asarray(value)
    if source.dtype.kind not in "biuf":
        raise SampleValidationError(f"{name} must contain numeric values")
    if source.dtype.kind == "f":
        if not np.all(np.isfinite(source)) or np.any(source != np.trunc(source)):
            raise SampleValidationError(f"{name} must contain integral values")
    info = np.iinfo(dtype)
    if source.size and (np.min(source) < info.min or np.max(source) > info.max):
        raise SampleValidationError(f"{name} contains values outside {dtype}")
    return source.astype(dtype, copy=False)


def _coerce_samples(samples: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if not isinstance(samples, Mapping):
        raise SampleValidationError("samples must be a mapping of frozen fields")
    missing = set(SAMPLE_FIELDS) - set(samples)
    extra = set(samples) - set(SAMPLE_FIELDS)
    if missing:
        raise SampleValidationError(f"missing sample fields: {sorted(missing)}")
    if extra:
        raise SampleValidationError(f"unknown sample fields: {sorted(extra)}")

    planes = np.asarray(samples["planes"])
    if planes.dtype.kind not in "fiu":
        raise SampleValidationError("planes must contain numeric values")
    if planes.dtype.kind == "f" and not np.all(np.isfinite(planes)):
        raise SampleValidationError("planes must contain only finite values")
    planes = planes.astype(SAMPLE_DTYPES["planes"], copy=False)
    if not np.all(np.isfinite(planes)):
        raise SampleValidationError("planes overflowed or contain non-finite values")

    result = {
        "planes": planes,
        "visit_counts": _coerce_integer_array(
            samples["visit_counts"], "visit_counts", SAMPLE_DTYPES["visit_counts"]
        ),
        "legal_masks": _coerce_integer_array(
            samples["legal_masks"], "legal_masks", SAMPLE_DTYPES["legal_masks"]
        ),
        "values": _coerce_integer_array(
            samples["values"], "values", SAMPLE_DTYPES["values"]
        ),
        "selected": _coerce_integer_array(
            samples["selected"], "selected", SAMPLE_DTYPES["selected"]
        ),
        "to_play": _coerce_integer_array(
            samples["to_play"], "to_play", SAMPLE_DTYPES["to_play"]
        ),
        "game_id": _coerce_integer_array(
            samples["game_id"], "game_id", SAMPLE_DTYPES["game_id"]
        ),
        "ply": _coerce_integer_array(
            samples["ply"], "ply", SAMPLE_DTYPES["ply"]
        ),
    }

    raw_hashes = np.asarray(samples["state_hash"])
    try:
        result["state_hash"] = np.asarray(
            [_state_hash_bytes(item) for item in raw_hashes.reshape(-1)],
            dtype=STATE_HASH_DTYPE,
        ).reshape(raw_hashes.shape)
    except AttributeError:
        # This branch is only for unusually shaped scalar-like inputs; the
        # shape validator below will provide the user-facing contract error.
        raise SampleValidationError("state_hash must be a one-dimensional array")
    return result


def _validate_samples(samples: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Validate exact storage dtypes, shapes, and row-level invariants."""

    if not isinstance(samples, Mapping):
        raise SampleValidationError("samples must be a mapping of frozen fields")
    missing = set(SAMPLE_FIELDS) - set(samples)
    extra = set(samples) - set(SAMPLE_FIELDS)
    if missing:
        raise SampleValidationError(f"missing sample fields: {sorted(missing)}")
    if extra:
        raise SampleValidationError(f"unknown sample fields: {sorted(extra)}")

    arrays = {name: np.asarray(samples[name]) for name in SAMPLE_FIELDS}
    for name, expected_dtype in SAMPLE_DTYPES.items():
        if arrays[name].dtype != expected_dtype:
            raise SampleValidationError(
                f"{name} must have dtype {expected_dtype}, got {arrays[name].dtype}"
            )

    planes = arrays["planes"]
    if planes.ndim != 4 or planes.shape[1:] != (7, 9, 9):
        raise SampleValidationError("planes must have shape [N, 7, 9, 9]")
    n = int(planes.shape[0])

    for name in (
        "visit_counts",
        "legal_masks",
    ):
        if arrays[name].ndim != 2 or arrays[name].shape != (n, ACTION_SPACE_SIZE):
            raise SampleValidationError(
                f"{name} must have shape [N, {ACTION_SPACE_SIZE}]"
            )
    for name in ("values", "selected", "to_play", "game_id", "ply", "state_hash"):
        if arrays[name].ndim != 1 or arrays[name].shape != (n,):
            raise SampleValidationError(f"{name} must have shape [N]")

    if not np.all(np.isfinite(planes)):
        raise SampleValidationError("planes must contain only finite values")
    if not np.all(np.isin(arrays["legal_masks"], (0, 1))):
        raise SampleValidationError("legal_masks must contain only 0 or 1")
    if not np.all(np.isin(arrays["values"], (-1, 0, 1))):
        raise SampleValidationError("values must contain only -1, 0, or 1")
    if not np.all(np.isin(arrays["to_play"], (1, 2))):
        raise SampleValidationError("to_play must contain only player 1 or 2")
    if n:
        if np.any(arrays["selected"] >= ACTION_SPACE_SIZE):
            raise SampleValidationError("selected contains an out-of-range action")
        rows = np.arange(n)
        if not np.all(arrays["legal_masks"][rows, arrays["selected"]] == 1):
            raise SampleValidationError("selected action must be legal in legal_masks")
        if np.any(arrays["visit_counts"][arrays["legal_masks"] == 0] != 0):
            raise SampleValidationError("visit_counts for illegal actions must be zero")

    for item in arrays["state_hash"]:
        _state_hash_bytes(item)

    return arrays


def validate_sample_arrays(samples: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Coerce a batch to storage dtypes and validate its complete contract."""

    return _validate_samples(_coerce_samples(samples))


validate_samples = validate_sample_arrays


def _json_safe(value: Any, name: str) -> Any:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ManifestValidationError(f"{name} must be JSON-serializable") from exc
    return value


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_samples: int | None = None,
    expected_shard_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate and return a normalized manifest.

    Hashes are persisted as bare 64-character lowercase hexadecimal strings;
    the validator also accepts the reference engine's ``sha256:`` spelling.
    """

    if not isinstance(manifest, Mapping):
        raise ManifestValidationError("manifest must be a mapping")
    missing = set(MANIFEST_FIELDS) - set(manifest)
    if missing:
        raise ManifestValidationError(f"missing manifest fields: {sorted(missing)}")

    result = dict(manifest)
    fixed_versions = {
        "schema_version": SAMPLE_SCHEMA_VERSION,
        "ruleset_version": RULESET_VERSION,
        "action_space_version": ACTION_SPACE_VERSION,
        "action_space_size": ACTION_SPACE_SIZE,
        "encoding_version": ENCODING_VERSION,
    }
    for name, expected in fixed_versions.items():
        if result.get(name) != expected:
            raise ManifestValidationError(
                f"{name} must be the frozen value {expected!r}"
            )

    result["generation"] = _integer(result["generation"], "generation")
    result["games"] = _integer(result["games"], "games")
    result["samples"] = _integer(result["samples"], "samples")
    if expected_samples is not None and result["samples"] != expected_samples:
        raise ManifestValidationError(
            f"manifest samples={result['samples']} does not match shard N={expected_samples}"
        )

    result["checkpoint_sha256"] = _sha256_hex(
        result["checkpoint_sha256"], "checkpoint_sha256"
    )
    result["shard_sha256"] = _sha256_hex(result["shard_sha256"], "shard_sha256")
    if expected_shard_sha256 is not None:
        expected_digest = _sha256_hex(expected_shard_sha256, "expected_shard_sha256")
        if result["shard_sha256"] != expected_digest:
            raise ManifestValidationError("manifest shard_sha256 does not match shard bytes")

    if not isinstance(result["mcts"], Mapping):
        raise ManifestValidationError("mcts must be a JSON object")
    result["mcts"] = dict(result["mcts"])
    _json_safe(result["mcts"], "mcts")

    seed_range = result["seed_range"]
    if isinstance(seed_range, Mapping):
        if set(seed_range) != {"start", "end"}:
            raise ManifestValidationError("seed_range must contain start and end")
        start = _integer(seed_range["start"], "seed_range.start")
        end = _integer(seed_range["end"], "seed_range.end")
    elif isinstance(seed_range, Sequence) and not isinstance(seed_range, (str, bytes)):
        if len(seed_range) != 2:
            raise ManifestValidationError("seed_range must contain start and end")
        start = _integer(seed_range[0], "seed_range.start")
        end = _integer(seed_range[1], "seed_range.end")
    else:
        raise ManifestValidationError("seed_range must be an object or two-item sequence")
    if start > end:
        raise ManifestValidationError("seed_range.start must be <= seed_range.end")
    result["seed_range"] = {"start": start, "end": end}

    reasons = result["termination_reasons"]
    if not isinstance(reasons, Mapping):
        raise ManifestValidationError("termination_reasons must be a JSON object")
    normalized_reasons = {}
    for reason, count in reasons.items():
        if not isinstance(reason, str) or not reason:
            raise ManifestValidationError("termination reason names must be non-empty strings")
        normalized_reasons[reason] = _integer(
            count, f"termination_reasons[{reason!r}]"
        )
    if sum(normalized_reasons.values()) != result["games"]:
        raise ManifestValidationError(
            "termination_reasons counts must sum to the manifest games count"
        )
    result["termination_reasons"] = normalized_reasons

    _json_safe(result, "manifest")
    return result


def make_manifest(
    *,
    generation: int,
    checkpoint_sha256: str,
    mcts: Mapping[str, Any],
    seed_range: Mapping[str, int] | Sequence[int],
    games: int,
    samples: int,
    termination_reasons: Mapping[str, int],
    shard_sha256: str,
    **extra: Any,
) -> dict[str, Any]:
    """Build a manifest with all frozen fields populated."""

    manifest = {
        "schema_version": SAMPLE_SCHEMA_VERSION,
        "ruleset_version": RULESET_VERSION,
        "action_space_version": ACTION_SPACE_VERSION,
        "action_space_size": ACTION_SPACE_SIZE,
        "encoding_version": ENCODING_VERSION,
        "generation": generation,
        "checkpoint_sha256": checkpoint_sha256,
        "mcts": dict(mcts),
        "seed_range": seed_range,
        "games": games,
        "samples": samples,
        "termination_reasons": dict(termination_reasons),
        "shard_sha256": shard_sha256,
    }
    manifest.update(extra)
    return validate_manifest(manifest, expected_samples=samples)


build_manifest = make_manifest


def _default_manifest_path(shard_path: Path) -> Path:
    if shard_path.suffix == ".npz":
        return shard_path.with_suffix(".manifest.json")
    return shard_path.with_name(shard_path.name + ".manifest.json")


def _alternate_manifest_path(shard_path: Path) -> Path:
    return shard_path.with_name(shard_path.name + ".manifest.json")


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory fsync for durable atomic renames."""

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


def _atomic_bytes(path: Path, payload: bytes) -> None:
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


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    """Write a temporary NPZ, fsync it, and return its byte SHA-256."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".npz", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            np.savez_compressed(handle, **{name: arrays[name] for name in SAMPLE_FIELDS})
            handle.flush()
            os.fsync(handle.fileno())
        digest = _file_sha256(temporary)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
        return digest
    finally:
        if descriptor != -1:
            os.close(descriptor)
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and atomically write a manifest JSON file."""

    normalized = validate_manifest(manifest)
    payload = (
        json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    _atomic_bytes(_path(path), payload)
    return normalized


def _load_json(path: Path) -> dict[str, Any]:
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ManifestValidationError(f"duplicate manifest key: {key}")
            result[key] = value
        return result

    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle, object_pairs_hook=reject_duplicates)
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"cannot read manifest {path}") from exc
    if not isinstance(value, dict):
        raise ManifestValidationError("manifest JSON root must be an object")
    return value


def read_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and strictly validate a manifest without accessing its shard."""

    return validate_manifest(_load_json(_path(path)))


def write_shard(
    path: str | os.PathLike[str],
    samples: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    manifest_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate and atomically write an NPZ shard plus its sidecar manifest.

    If ``manifest_path`` is omitted, ``foo.npz`` receives ``foo.manifest.json``.
    The manifest's shard digest is checked against the exact bytes written.
    """

    arrays = validate_sample_arrays(samples)
    if not isinstance(manifest, Mapping):
        raise ManifestValidationError("manifest must be a mapping")
    shard_path = _path(path)
    digest = _atomic_npz(shard_path, arrays)
    candidate = dict(manifest)
    candidate["shard_sha256"] = digest
    normalized = validate_manifest(
        candidate,
        expected_samples=int(arrays["planes"].shape[0]),
        expected_shard_sha256=digest,
    )
    target_manifest_path = (
        _path(manifest_path)
        if manifest_path is not None
        else _default_manifest_path(shard_path)
    )
    write_manifest(target_manifest_path, normalized)
    return normalized


write_npz_shard = write_shard
save_shard = write_shard


def _resolve_manifest_path(
    shard_path: Path,
    manifest_path: str | os.PathLike[str] | None,
) -> Path:
    if manifest_path is not None:
        return _path(manifest_path)
    primary = _default_manifest_path(shard_path)
    if primary.exists():
        return primary
    alternate = _alternate_manifest_path(shard_path)
    if alternate.exists():
        return alternate
    return primary


def read_shard(
    path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str] | None = None,
    *,
    verify_manifest: bool = True,
) -> dict[str, np.ndarray]:
    """Read a shard with ``allow_pickle=False`` and strict validation."""

    shard_path = _path(path)
    try:
        with np.load(shard_path, allow_pickle=False) as archive:
            names = set(archive.files)
            if names != set(SAMPLE_FIELDS):
                missing = set(SAMPLE_FIELDS) - names
                extra = names - set(SAMPLE_FIELDS)
                detail = []
                if missing:
                    detail.append(f"missing={sorted(missing)}")
                if extra:
                    detail.append(f"unknown={sorted(extra)}")
                raise SampleValidationError("invalid NPZ fields: " + ", ".join(detail))
            arrays = {name: np.array(archive[name], copy=True) for name in SAMPLE_FIELDS}
    except SampleContractError:
        raise
    except (OSError, ValueError) as exc:
        raise SampleValidationError(f"cannot read shard {shard_path}") from exc

    arrays = _validate_samples(arrays)
    if verify_manifest:
        sidecar = _resolve_manifest_path(shard_path, manifest_path)
        manifest = read_manifest(sidecar)
        digest = _file_sha256(shard_path)
        validate_manifest(
            manifest,
            expected_samples=int(arrays["planes"].shape[0]),
            expected_shard_sha256=digest,
        )
    return arrays


load_shard = read_shard
read_npz_shard = read_shard


def read_shard_with_manifest(
    path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read a shard and return both arrays and its verified manifest."""

    shard_path = _path(path)
    arrays = read_shard(shard_path, manifest_path=manifest_path)
    manifest = read_manifest(_resolve_manifest_path(shard_path, manifest_path))
    # read_shard already verifies this; repeat the count check for the return
    # contract so callers cannot accidentally pair mismatched values.
    manifest = validate_manifest(
        manifest,
        expected_samples=int(arrays["planes"].shape[0]),
        expected_shard_sha256=_file_sha256(shard_path),
    )
    return arrays, manifest


__all__ = [
    "ACTION_SPACE_SIZE",
    "MANIFEST_FIELDS",
    "ManifestValidationError",
    "SAMPLE_ARRAY_DTYPES",
    "SAMPLE_DTYPES",
    "SAMPLE_FIELDS",
    "SAMPLE_SCHEMA_VERSION",
    "SampleContractError",
    "SampleValidationError",
    "STATE_HASH_DTYPE",
    "STATE_HASH_LENGTH",
    "build_manifest",
    "load_shard",
    "make_manifest",
    "read_manifest",
    "read_npz_shard",
    "read_shard",
    "read_shard_with_manifest",
    "save_shard",
    "validate_manifest",
    "validate_sample_arrays",
    "validate_samples",
    "write_manifest",
    "write_npz_shard",
    "write_shard",
]
