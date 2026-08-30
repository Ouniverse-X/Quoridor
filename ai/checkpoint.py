"""Reliable, versioned local checkpoints for Quoridor training.

This module intentionally has no network or model-service dependency.  A
checkpoint is a complete training snapshot rather than only a state dict: it
contains the model architecture, training lineage, frozen game/data
contracts, optimizer/scheduler/scaler state, global step, RNG state, and the
dataset manifest/hash used to produce the update.

Files are written to a temporary file in the destination directory, flushed
and fsynced, then atomically replaced with :func:`os.replace`.  Loading
validates every frozen version before mutating the supplied model or training
objects.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Optional

import torch
from torch import nn

try:  # NumPy is optional for checkpoint portability, but used when present.
    import numpy as np
except ImportError:  # pragma: no cover - project environments include NumPy.
    np = None  # type: ignore[assignment]

try:  # Support package and direct-script imports.
    from .model import (
        ACTION_SPACE,
        MODEL_ARCHITECTURE_VERSION,
        PolicyValueNet,
    )
    from .spec import (
        ACTION_SPACE_SIZE,
        ACTION_SPACE_VERSION,
        ALL_ACTIONS,
        BOARD_SIZE,
        ENCODING_VERSION,
        RULESET_VERSION,
        SAMPLE_SCHEMA_VERSION,
    )
except ImportError:  # pragma: no cover - direct execution compatibility.
    from model import (  # type: ignore
        ACTION_SPACE,
        MODEL_ARCHITECTURE_VERSION,
        PolicyValueNet,
    )
    from spec import (  # type: ignore
        ACTION_SPACE_SIZE,
        ACTION_SPACE_VERSION,
        ALL_ACTIONS,
        BOARD_SIZE,
        ENCODING_VERSION,
        RULESET_VERSION,
        SAMPLE_SCHEMA_VERSION,
    )


CHECKPOINT_FORMAT_VERSION = "qdr-checkpoint-v1"
CHECKPOINT_SCHEMA_VERSION = CHECKPOINT_FORMAT_VERSION
CHECKPOINT_IDENTITIES = ("best", "candidate")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class CheckpointError(RuntimeError):
    """Base error raised for malformed or unusable checkpoints."""


class CheckpointVersionError(CheckpointError):
    """Raised when a checkpoint belongs to an incompatible contract."""


class CheckpointValidationError(CheckpointError):
    """Raised when checkpoint metadata or state has invalid semantics."""


def current_contract() -> dict[str, Any]:
    """Return the versions that every current checkpoint must carry."""

    return {
        "ruleset_version": RULESET_VERSION,
        "action_space_version": ACTION_SPACE_VERSION,
        "action_space_size": ACTION_SPACE_SIZE,
        "encoding_version": ENCODING_VERSION,
        "schema_version": SAMPLE_SCHEMA_VERSION,
        "sample_schema_version": SAMPLE_SCHEMA_VERSION,
    }


def _json_copy(value: Any, name: str) -> Any:
    """Return a JSON-safe detached copy and reject non-deterministic values."""

    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return json.loads(encoded)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CheckpointValidationError(f"{name} must be JSON serializable") from exc


def _canonical_json(value: Any, name: str) -> bytes:
    detached = _json_copy(value, name)
    return json.dumps(
        detached,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _normalise_hash(value: Any, name: str) -> str:
    """Normalize a bare or ``sha256:``-prefixed hash to 64 hex characters."""

    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise CheckpointValidationError(f"{name} must be an ASCII SHA-256") from exc
    if not isinstance(value, str):
        raise CheckpointValidationError(f"{name} must be a SHA-256 string")
    if value.startswith("sha256:"):
        value = value[7:]
    if SHA256_PATTERN.fullmatch(value) is None:
        raise CheckpointValidationError(
            f"{name} must contain 64 lowercase hexadecimal characters"
        )
    return value


def dataset_manifest_hash(manifest: Mapping[str, Any]) -> str:
    """Hash a dataset manifest deterministically with SHA-256.

    The returned form matches the project's NPZ manifest convention: bare
    lowercase hexadecimal characters without a ``sha256:`` prefix.
    """

    if not isinstance(manifest, Mapping):
        raise CheckpointValidationError("dataset_manifest must be a mapping")
    return hashlib.sha256(_canonical_json(dict(manifest), "dataset_manifest")).hexdigest()


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, CPU Torch, and available CUDA RNG states."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if np is not None:
        state["numpy"] = np.random.get_state()
    if torch.cuda.is_available():
        state["torch_cuda"] = [item.clone() for item in torch.cuda.get_rng_state_all()]
    else:
        state["torch_cuda"] = []
    return state


def _require_rng_state(state: Mapping[str, Any]) -> None:
    if not isinstance(state, Mapping):
        raise CheckpointValidationError("rng_state must be a mapping")
    if "python" not in state or "torch_cpu" not in state:
        raise CheckpointValidationError("rng_state must contain python and torch_cpu states")
    if not isinstance(state["python"], tuple):
        raise CheckpointValidationError("rng_state.python must be random.getstate() output")
    if not isinstance(state["torch_cpu"], torch.Tensor):
        raise CheckpointValidationError("rng_state.torch_cpu must be a tensor")


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore RNG streams captured by :func:`capture_rng_state`."""

    _require_rng_state(state)
    try:
        random.setstate(state["python"])
        cpu_state = state["torch_cpu"]
        torch.set_rng_state(cpu_state.detach().cpu().to(dtype=torch.uint8))
        if np is not None and state.get("numpy") is not None:
            np.random.set_state(state["numpy"])
        cuda_states = state.get("torch_cuda", [])
        if torch.cuda.is_available() and cuda_states:
            if not isinstance(cuda_states, (list, tuple)):
                raise CheckpointValidationError("rng_state.torch_cuda must be a sequence")
            # A checkpoint made on a different number of GPUs is still useful
            # on the current host.  Restore the common prefix rather than
            # silently claiming that missing device streams were restored.
            available = torch.cuda.device_count()
            for device_index, device_state in enumerate(cuda_states[:available]):
                if not isinstance(device_state, torch.Tensor):
                    raise CheckpointValidationError(
                        "rng_state.torch_cuda entries must be tensors"
                    )
                torch.cuda.set_rng_state(device_state.detach().cpu(), device=device_index)
    except CheckpointValidationError:
        raise
    except (RuntimeError, TypeError, ValueError) as exc:
        raise CheckpointValidationError("could not restore RNG state") from exc


def _model_config(model: nn.Module) -> dict[str, Any]:
    getter = getattr(model, "get_config", None)
    if callable(getter):
        config = getter()
    else:
        config = getattr(model, "model_config", None)
        if callable(config):
            config = config()
    if not isinstance(config, Mapping):
        raise CheckpointValidationError(
            "model must expose get_config() or model_config for a reliable checkpoint"
        )
    return _json_copy(dict(config), "model_config")


def _validate_model_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise CheckpointValidationError("model_config must be a mapping")
    result = _json_copy(dict(config), "model_config")
    fixed = {
        "architecture_version": MODEL_ARCHITECTURE_VERSION,
        "board_size": BOARD_SIZE,
        "input_channels": 7,
        "action_space": ACTION_SPACE,
    }
    for name, expected in fixed.items():
        if result.get(name) != expected:
            raise CheckpointVersionError(
                f"model_config.{name}={result.get(name)!r} is incompatible with {expected!r}"
            )
    for name, minimum in (("channels", 1), ("num_blocks", 0)):
        value = result.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise CheckpointValidationError(
                f"model_config.{name} must be an integer >= {minimum}"
            )
    layout = result.get("policy_layout")
    expected_layout = {
        "moves": 4,
        "horizontal_walls": 64,
        "vertical_walls": 64,
        "order": list(ALL_ACTIONS),
    }
    if layout != expected_layout:
        raise CheckpointVersionError("model_config.policy_layout does not match the frozen spec")
    return result


def _validate_contract(payload: Mapping[str, Any]) -> None:
    contract = payload.get("contract")
    if contract is not None and not isinstance(contract, Mapping):
        raise CheckpointValidationError("contract must be a mapping")
    expected = current_contract()
    for name, expected_value in expected.items():
        # The top-level fields are deliberately required.  ``contract`` is a
        # duplicated readable grouping, not a way to omit a required field.
        if payload.get(name) != expected_value:
            raise CheckpointVersionError(
                f"checkpoint {name}={payload.get(name)!r} does not match "
                f"current value {expected_value!r}"
            )
        if contract is not None and contract.get(name) != expected_value:
            raise CheckpointVersionError(
                f"checkpoint contract.{name}={contract.get(name)!r} does not match "
                f"current value {expected_value!r}"
            )


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CheckpointValidationError(f"{name} must be a non-negative integer")
    return int(value)


def _validate_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise CheckpointValidationError("checkpoint payload must be a mapping")
    result = dict(payload)
    if result.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointVersionError(
            "checkpoint_format_version does not match the current checkpoint format"
        )
    if result.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointVersionError(
            "checkpoint_schema_version does not match the current checkpoint schema"
        )

    _validate_contract(result)
    result["model_config"] = _validate_model_config(result.get("model_config"))

    if "model_state_dict" not in result or not isinstance(result["model_state_dict"], Mapping):
        raise CheckpointValidationError("checkpoint must contain model_state_dict")
    for name in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"):
        if name not in result:
            raise CheckpointValidationError(f"checkpoint must contain {name}")

    result["generation"] = _nonnegative_int(result.get("generation"), "generation")
    result["global_step"] = _nonnegative_int(result.get("global_step"), "global_step")
    result["epoch"] = _nonnegative_int(result.get("epoch", 0), "epoch")

    identity = result.get("identity", result.get("role"))
    if identity not in CHECKPOINT_IDENTITIES:
        raise CheckpointValidationError(
            f"identity must be one of {CHECKPOINT_IDENTITIES}, got {identity!r}"
        )
    result["identity"] = identity
    if result.get("role", identity) != identity:
        raise CheckpointValidationError("checkpoint role and identity disagree")
    if result.get("checkpoint_identity", identity) != identity:
        raise CheckpointValidationError("checkpoint_identity and identity disagree")
    result["role"] = identity
    result["checkpoint_identity"] = identity

    parent = result.get("parent")
    if parent is not None and not isinstance(parent, str):
        raise CheckpointValidationError("parent must be a string or null")

    _require_rng_state(result.get("rng_state"))

    manifest = result.get("dataset_manifest")
    if manifest is not None and not isinstance(manifest, Mapping):
        raise CheckpointValidationError("dataset_manifest must be a mapping or null")
    if manifest is not None:
        result["dataset_manifest"] = _json_copy(dict(manifest), "dataset_manifest")
    dataset_hash = result.get("dataset_hash")
    if dataset_hash is not None:
        result["dataset_hash"] = _normalise_hash(dataset_hash, "dataset_hash")
    if manifest is not None and result.get("dataset_manifest_hash") is not None:
        expected_manifest_hash = dataset_manifest_hash(manifest)
        actual_manifest_hash = _normalise_hash(
            result["dataset_manifest_hash"], "dataset_manifest_hash"
        )
        if actual_manifest_hash != expected_manifest_hash:
            raise CheckpointValidationError(
                "dataset_manifest_hash does not match dataset_manifest"
            )
        result["dataset_manifest_hash"] = actual_manifest_hash

    if result.get("metrics") is not None:
        result["metrics"] = _json_copy(result["metrics"], "metrics")
    if result.get("extra") is not None:
        result["extra"] = _json_copy(result["extra"], "extra")
    return result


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


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            torch.save(dict(payload), handle)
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


def save_checkpoint(
    path: str | os.PathLike[str],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    *,
    generation: int = 0,
    parent: Optional[str] = None,
    identity: str = "candidate",
    global_step: int = 0,
    epoch: int = 0,
    dataset_manifest: Optional[Mapping[str, Any]] = None,
    dataset_hash: Optional[str] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    rng_state: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Atomically save and return a validated full training checkpoint.

    ``identity`` is intentionally limited to ``"best"`` and ``"candidate"``
    so promotion code cannot accidentally create an ambiguous lineage.  If a
    dataset manifest is supplied without a hash, its canonical JSON hash is
    recorded as ``dataset_manifest_hash``.  ``dataset_hash`` is the caller's
    hash for the actual training input (often a shard-list hash) and may be
    distinct from the manifest-object hash.
    """

    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.exists() and checkpoint_path.is_dir():
        raise CheckpointValidationError(f"checkpoint path is a directory: {checkpoint_path}")
    if identity not in CHECKPOINT_IDENTITIES:
        raise CheckpointValidationError(
            f"identity must be one of {CHECKPOINT_IDENTITIES}, got {identity!r}"
        )

    model_config = _validate_model_config(_model_config(model))
    contract = current_contract()
    manifest_copy = None if dataset_manifest is None else _json_copy(
        dict(dataset_manifest), "dataset_manifest"
    )
    normalized_dataset_hash = (
        None if dataset_hash is None else _normalise_hash(dataset_hash, "dataset_hash")
    )
    manifest_hash = None if manifest_copy is None else dataset_manifest_hash(manifest_copy)
    saved_rng = capture_rng_state() if rng_state is None else dict(rng_state)
    _require_rng_state(saved_rng)

    payload: dict[str, Any] = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_config": model_config,
        "model_class": f"{model.__class__.__module__}.{model.__class__.__qualname__}",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
        "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        "scaler_state_dict": None if scaler is None else scaler.state_dict(),
        "generation": _nonnegative_int(generation, "generation"),
        "parent": parent,
        "identity": identity,
        "role": identity,
        "checkpoint_identity": identity,
        "global_step": _nonnegative_int(global_step, "global_step"),
        "epoch": _nonnegative_int(epoch, "epoch"),
        "rng_state": saved_rng,
        "dataset_manifest": manifest_copy,
        "dataset_manifest_hash": manifest_hash,
        "dataset_hash": normalized_dataset_hash,
        "metrics": None if metrics is None else _json_copy(dict(metrics), "metrics"),
        "extra": None if extra is None else _json_copy(dict(extra), "extra"),
        # Keep fixed versions at top level for easy inspection and in one
        # grouped field for consumers that pass around a contract object.
        **contract,
        "contract": contract,
    }
    normalized = _validate_payload(payload)
    _atomic_torch_save(checkpoint_path, normalized)
    return normalized


def _load_torch_payload(path: Path, map_location: Any) -> Any:
    try:
        # Explicitly opt into the trusted local checkpoint format.  RNG and
        # optimizer metadata are not representable by weights_only loading.
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - compatibility with older Torch.
        return torch.load(path, map_location=map_location)


def _model_config_from_instance(model: nn.Module) -> Optional[dict[str, Any]]:
    try:
        return _validate_model_config(_model_config(model))
    except CheckpointError:
        raise
    except Exception:
        return None


def _move_optimizer_state_to_model(
    optimizer: torch.optim.Optimizer, model: nn.Module
) -> None:
    """Move restored optimizer tensors to the device of their parameters."""

    parameter_devices = {
        parameter.device for group in optimizer.param_groups for parameter in group["params"]
    }
    if len(parameter_devices) != 1:
        return
    target_device = next(iter(parameter_devices))
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(target_device)


def load_checkpoint(
    path: str | os.PathLike[str],
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    *,
    map_location: Any = "cpu",
    device: Any = None,
    restore_rng: bool = True,
    expected_generation: Optional[int] = None,
    expected_identity: Optional[str] = None,
    expected_dataset_hash: Optional[str] = None,
) -> dict[str, Any]:
    """Validate, load, and optionally restore a complete checkpoint.

    Validation happens before any supplied object is mutated.  When ``model``
    is omitted, the validated payload is returned for callers that want to
    inspect metadata or construct the network themselves.  When it is
    supplied, its architecture must exactly match the saved configuration.
    """

    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {checkpoint_path}")
    if device is not None:
        map_location = device
    try:
        raw_payload = _load_torch_payload(checkpoint_path, map_location)
        payload = _validate_payload(raw_payload)
        if expected_generation is not None and payload["generation"] != _nonnegative_int(
            expected_generation, "expected_generation"
        ):
            raise CheckpointValidationError("checkpoint generation does not match expectation")
        if expected_identity is not None and payload["identity"] != expected_identity:
            raise CheckpointValidationError("checkpoint identity does not match expectation")
        if expected_dataset_hash is not None:
            expected_hash = _normalise_hash(expected_dataset_hash, "expected_dataset_hash")
            if payload.get("dataset_hash") != expected_hash:
                raise CheckpointValidationError(
                    "checkpoint dataset_hash does not match expectation"
                )

        if model is not None:
            actual_config = _model_config_from_instance(model)
            if actual_config != payload["model_config"]:
                raise CheckpointVersionError(
                    "supplied model architecture does not match checkpoint model_config"
                )
            # Loading into a temporary state dict first means a bad state dict
            # fails before optimizer/scheduler/RNG restoration.
            model.load_state_dict(payload["model_state_dict"], strict=True)

        if optimizer is not None and payload["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
            if model is not None:
                _move_optimizer_state_to_model(optimizer, model)
        if scheduler is not None and payload["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scaler is not None and payload["scaler_state_dict"] is not None:
            scaler.load_state_dict(payload["scaler_state_dict"])
        if restore_rng:
            restore_rng_state(payload["rng_state"])
        return payload
    except FileNotFoundError:
        raise
    except CheckpointError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        raise CheckpointError(f"could not load checkpoint '{checkpoint_path}': {exc}") from exc


def load_model_from_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: Any = "cpu",
    restore_rng: bool = False,
) -> tuple[PolicyValueNet, dict[str, Any]]:
    """Construct the saved :class:`PolicyValueNet`, load it, and return both."""

    payload = load_checkpoint(path, map_location=map_location, restore_rng=restore_rng)
    model = PolicyValueNet.from_config(payload["model_config"])
    model.to(map_location)
    # The payload has already been validated; restore only model weights here
    # without replaying optimizer/RNG side effects.
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model, payload


def checkpoint_sha256(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 digest of the exact checkpoint bytes."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "CHECKPOINT_IDENTITIES",
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointError",
    "CheckpointValidationError",
    "CheckpointVersionError",
    "capture_rng_state",
    "checkpoint_sha256",
    "current_contract",
    "dataset_manifest_hash",
    "load_checkpoint",
    "load_model_from_checkpoint",
    "restore_rng_state",
    "save_checkpoint",
]
