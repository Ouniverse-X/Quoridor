"""Formal local NPZ-replay trainer for the Quoridor policy/value network.

This module accepts only the self-play data contract:

* only :mod:`ai.sample_store`-validated NPZ shards with sidecar manifests are
  accepted;
* the policy target is an MCTS visit-count distribution;
* left/right augmentation is applied to the board, target, legal mask, and
  selected action together;
* a complete candidate checkpoint is written through ai.checkpoint.

There is no network or model-service dependency in this module.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import random
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from ai.checkpoint import (
    CheckpointValidationError,
    checkpoint_sha256,
    load_checkpoint,
    save_checkpoint,
)
from ai.encoding import (
    mirror_legal_mask,
    mirror_planes,
    mirror_selected,
    mirror_visit_counts,
)
from ai.model import (
    ACTION_SPACE,
    PolicyValueNet,
    policy_value_loss_components,
)
from ai.sample_store import (
    SAMPLE_FIELDS,
    SAMPLE_SCHEMA_VERSION,
    read_shard_with_manifest,
)
from ai.spec import (
    ACTION_SPACE_VERSION,
    ENCODING_VERSION,
    RULESET_VERSION,
)


TRAINER_VERSION = "qdr-trainer-v1"
DATASET_MANIFEST_VERSION = "qdr-replay-input-v1"


class ReplayDataError(ValueError):
    """Raised when a replay source is not a valid local NPZ dataset."""


class ZeroVisitError(ReplayDataError):
    """Raised when a training row has no MCTS visit mass."""


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    minimum = 0 if allow_zero else 1
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


def _finite_positive(value: Any, name: str) -> float:
    result = _finite_nonnegative(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def seed_everything(seed: int) -> None:
    """Seed every local RNG used by the trainer."""

    seed = _positive_int(seed, "seed", allow_zero=True)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str | torch.device) -> torch.device:
    """Resolve exactly one requested device.

    The compatibility value auto selects only cuda:0 and never enumerates all
    available GPUs. Production commands should use cpu or an explicit cuda:N.
    """

    if isinstance(requested, torch.device):
        device = requested
    elif not isinstance(requested, str):
        raise ValueError("device must be a string or torch.device")
    elif requested == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        try:
            device = torch.device(requested)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"invalid device {requested!r}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {device}, but CUDA is not available")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"trainer supports cpu/cuda, got {device}")
    if device.type == "cuda" and device.index is not None:
        count = torch.cuda.device_count()
        if device.index < 0 or device.index >= count:
            raise RuntimeError(
                f"requested device {device}, but only {count} CUDA device(s) are available"
            )
    return device


def _is_manifest_path(path: Path) -> bool:
    return path.name.endswith(".manifest.json")


def _shard_from_manifest(path: Path) -> Path:
    stem = path.name[: -len(".manifest.json")]
    return path.with_name(stem + ".npz")


def _expand_source(source: Any) -> list[tuple[Path, Optional[Path]]]:
    """Expand a local path, directory, or replay-provided path collection."""

    if isinstance(source, (str, Path)):
        raw = Path(source).expanduser()
        if any(character in str(raw) for character in "*?[]"):
            parent = raw.parent if str(raw.parent) else Path(".")
            matches = sorted(parent.glob(raw.name))
            if not matches:
                raise FileNotFoundError(f"replay glob matched no files: {raw}")
            result: list[tuple[Path, Optional[Path]]] = []
            for match in matches:
                result.extend(_expand_source(match))
            return result
        if not raw.exists():
            raise FileNotFoundError(f"replay path not found: {raw}")
        if raw.is_dir():
            files = sorted(raw.rglob("*.npz"))
            if not files:
                raise ReplayDataError(f"replay directory contains no NPZ shard: {raw}")
            return [(path, None) for path in files]
        if _is_manifest_path(raw):
            return [(_shard_from_manifest(raw), raw)]
        if raw.suffix.lower() == ".npz":
            return [(raw, None)]
        if raw.suffix.lower() in {".jsonl", ".json"}:
            raise ReplayDataError(
                f"{raw} is not an NPZ replay shard"
            )
        raise ReplayDataError(
            f"unsupported replay input {raw}; expected an NPZ shard, manifest, or directory"
        )

    if isinstance(source, Mapping):
        for key in ("shards", "paths", "files"):
            if key in source:
                return _expand_source(source[key])
        raise ReplayDataError("replay mapping must contain shards, paths, or files")

    if hasattr(source, "path"):
        shard = getattr(source, "path")
        manifest = getattr(source, "manifest_path", None)
        return [
            (
                Path(shard).expanduser(),
                Path(manifest).expanduser() if manifest is not None else None,
            )
        ]

    for name in ("shards", "paths", "files", "iter_shards"):
        if hasattr(source, name):
            value = getattr(source, name)
            value = value() if callable(value) else value
            return _expand_source(value)

    if isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)):
        expanded: list[tuple[Path, Optional[Path]]] = []
        for item in source:
            if isinstance(item, Mapping):
                shard = item.get("path", item.get("shard"))
                manifest = item.get("manifest", item.get("manifest_path"))
                if shard is None:
                    raise ReplayDataError("replay shard mapping is missing path")
                expanded.append(
                    (
                        Path(shard).expanduser(),
                        Path(manifest).expanduser() if manifest is not None else None,
                    )
                )
            elif (
                isinstance(item, Sequence)
                and not isinstance(item, (str, bytes, bytearray))
                and len(item) == 2
            ):
                shard, manifest = item
                expanded.append(
                    (Path(shard).expanduser(), Path(manifest).expanduser())
                )
            else:
                expanded.extend(_expand_source(item))
        return expanded

    if hasattr(source, "__iter__") and not isinstance(source, (bytes, bytearray)):
        return _expand_source(list(source))
    raise ReplayDataError("replay source must be a path or local shard path collection")


def resolve_replay_shards(source: Any) -> tuple[tuple[Path, Optional[Path]], ...]:
    """Return a deterministic, duplicate-free list of local NPZ shards."""

    expanded = _expand_source(source)
    if not expanded:
        raise ReplayDataError("no replay shards were provided")
    result: list[tuple[Path, Optional[Path]]] = []
    seen: set[Path] = set()
    for shard, manifest in expanded:
        shard = Path(shard).expanduser()
        if shard.suffix.lower() != ".npz":
            raise ReplayDataError(f"replay entry is not an NPZ shard: {shard}")
        if not shard.is_file():
            raise FileNotFoundError(f"replay shard not found: {shard}")
        key = shard.resolve()
        if key in seen:
            raise ReplayDataError(f"duplicate replay shard: {shard}")
        seen.add(key)
        if manifest is not None:
            manifest = Path(manifest).expanduser()
            if not manifest.is_file():
                raise FileNotFoundError(f"replay manifest not found: {manifest}")
        result.append((shard, manifest))
    return tuple(result)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _dataset_hash(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(dict(manifest))).hexdigest()


def _mix64(value: int) -> int:
    """Stable integer mixer used for order-independent augmentation."""

    value = (value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return value ^ (value >> 31)


class ReplayDataset(Dataset[dict[str, Any]]):
    """Map-style dataset backed only by verified NPZ replay shards."""

    def __init__(
        self,
        source: Any,
        *,
        seed: int = 0,
        mirror: bool = True,
        mirror_probability: float = 0.5,
    ) -> None:
        self.seed = _positive_int(seed, "seed", allow_zero=True)
        if isinstance(mirror_probability, bool) or not isinstance(mirror_probability, Real):
            raise ValueError("mirror_probability must be in [0, 1]")
        self.mirror_probability = float(mirror_probability)
        if not math.isfinite(self.mirror_probability) or not 0 <= self.mirror_probability <= 1:
            raise ValueError("mirror_probability must be in [0, 1]")
        self.augment = bool(mirror)
        self.epoch = 0
        self.shard_paths = resolve_replay_shards(source)

        arrays: dict[str, list[np.ndarray]] = {name: [] for name in SAMPLE_FIELDS}
        shard_records: list[dict[str, Any]] = []
        for shard_path, manifest_path in self.shard_paths:
            shard_arrays, manifest = read_shard_with_manifest(
                shard_path, manifest_path=manifest_path
            )
            sample_count = int(shard_arrays["planes"].shape[0])
            if sample_count <= 0:
                raise ReplayDataError(f"replay shard is empty: {shard_path}")
            visits = shard_arrays["visit_counts"]
            visit_mass = visits.astype(np.uint64, copy=False).sum(axis=1)
            if np.any(visit_mass == 0):
                first = int(np.flatnonzero(visit_mass == 0)[0])
                raise ZeroVisitError(
                    f"{shard_path}: row {first} has zero MCTS visit mass"
                )
            legal_mass = shard_arrays["legal_masks"].sum(axis=1)
            if np.any(legal_mass == 0):
                first = int(np.flatnonzero(legal_mass == 0)[0])
                raise ReplayDataError(f"{shard_path}: row {first} has no legal action")
            for name in SAMPLE_FIELDS:
                arrays[name].append(shard_arrays[name])
            shard_records.append(
                {
                    "name": shard_path.name,
                    "shard_sha256": manifest["shard_sha256"],
                    "manifest": manifest,
                }
            )

        self.arrays = {
            name: np.concatenate(parts, axis=0) for name, parts in arrays.items()
        }
        self._length = int(self.arrays["planes"].shape[0])
        if self._length <= 0:
            raise ReplayDataError("replay dataset contains no samples")
        self.manifest: dict[str, Any] = {
            "format": DATASET_MANIFEST_VERSION,
            "schema_version": SAMPLE_SCHEMA_VERSION,
            "ruleset_version": RULESET_VERSION,
            "action_space_version": ACTION_SPACE_VERSION,
            "encoding_version": ENCODING_VERSION,
            "action_space_size": ACTION_SPACE,
            "shards": shard_records,
            "samples": self._length,
        }
        self.dataset_hash = _dataset_hash(self.manifest)
        self.manifest_hash = self.dataset_hash

    @property
    def num_shards(self) -> int:
        return len(self.shard_paths)

    @property
    def sample_count(self) -> int:
        return self._length

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = _positive_int(epoch, "epoch", allow_zero=True)

    def _should_mirror(self, index: int) -> bool:
        if not self.augment or self.mirror_probability <= 0:
            return False
        if self.mirror_probability >= 1:
            return True
        token = _mix64(self.seed ^ (self.epoch * 0xD1342543DE82EF95) ^ int(index))
        unit = (token & ((1 << 53) - 1)) / float(1 << 53)
        return unit < self.mirror_probability

    def __getitem__(self, index: int) -> dict[str, Any]:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("dataset index must be an integer")
        index = int(index)
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)

        planes = self.arrays["planes"][index]
        visits = self.arrays["visit_counts"][index]
        legal = self.arrays["legal_masks"][index]
        selected = int(self.arrays["selected"][index])
        mirrored = self._should_mirror(index)
        if mirrored:
            planes = mirror_planes(planes)
            visits = mirror_visit_counts(visits)
            legal = mirror_legal_mask(legal)
            selected = int(mirror_selected(selected))

        return {
            "planes": torch.from_numpy(np.ascontiguousarray(planes)),
            "visit_counts": torch.from_numpy(np.ascontiguousarray(visits)).to(
                dtype=torch.float32
            ),
            "legal_mask": torch.from_numpy(np.ascontiguousarray(legal)).to(dtype=torch.bool),
            "value": torch.tensor(float(self.arrays["values"][index]), dtype=torch.float32),
            "selected": torch.tensor(selected, dtype=torch.long),
            "to_play": torch.tensor(int(self.arrays["to_play"][index]), dtype=torch.uint8),
            "game_id": torch.tensor(int(self.arrays["game_id"][index]), dtype=torch.int64),
            "ply": torch.tensor(int(self.arrays["ply"][index]), dtype=torch.int64),
            "state_hash": bytes(self.arrays["state_hash"][index]),
            "mirrored": mirrored,
        }


NPZReplayDataset = ReplayDataset
QuoridorReplayDataset = ReplayDataset


def collate_replay_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate replay rows without dropping provenance fields."""

    if not samples:
        raise ValueError("cannot collate an empty replay batch")
    return {
        "planes": torch.stack([sample["planes"] for sample in samples], dim=0),
        "visit_counts": torch.stack([sample["visit_counts"] for sample in samples], dim=0),
        "legal_mask": torch.stack([sample["legal_mask"] for sample in samples], dim=0),
        "value": torch.stack([sample["value"] for sample in samples], dim=0),
        "selected": torch.stack([sample["selected"] for sample in samples], dim=0),
        "to_play": torch.stack([sample["to_play"] for sample in samples], dim=0),
        "game_id": torch.stack([sample["game_id"] for sample in samples], dim=0),
        "ply": torch.stack([sample["ply"] for sample in samples], dim=0),
        "state_hash": [sample["state_hash"] for sample in samples],
        "mirrored": [sample["mirrored"] for sample in samples],
    }


def make_replay_loader(
    dataset: ReplayDataset,
    *,
    batch_size: int,
    epoch: int,
    seed: int,
    num_workers: int = 0,
    device: str | torch.device = "cpu",
) -> DataLoader:
    """Create a deterministic per-epoch shuffled loader."""

    batch_size = _positive_int(batch_size, "batch_size")
    num_workers = _positive_int(num_workers, "num_workers", allow_zero=True)
    epoch = _positive_int(epoch, "epoch", allow_zero=True)
    seed = _positive_int(seed, "seed", allow_zero=True)
    dataset.set_epoch(epoch)
    generator = torch.Generator()
    generator.manual_seed(_mix64(seed + epoch * 0x9E3779B9) & ((1 << 63) - 1))
    target_device = resolve_device(device)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_replay_samples,
        pin_memory=target_device.type == "cuda",
        generator=generator,
        persistent_workers=False,
    )


def build_optimizer(
    model: nn.Module,
    *,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Build the formal AdamW optimizer."""

    learning_rate = _finite_positive(learning_rate, "learning_rate")
    weight_decay = _finite_nonnegative(weight_decay, "weight_decay")
    return torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: Optional[int] = None,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build a warmup plus cosine-decay scheduler."""

    total_steps = _positive_int(total_steps, "total_steps")
    if warmup_steps is None:
        warmup_steps = min(100, max(1, total_steps // 10))
    warmup_steps = _positive_int(warmup_steps, "warmup_steps", allow_zero=True)
    if warmup_steps > total_steps:
        raise ValueError("warmup_steps cannot exceed total_steps")
    if isinstance(min_lr_ratio, bool) or not isinstance(min_lr_ratio, Real):
        raise ValueError("min_lr_ratio must be in [0, 1]")
    min_lr_ratio = float(min_lr_ratio)
    if not math.isfinite(min_lr_ratio) or not 0 <= min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be in [0, 1]")

    def schedule(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = (step - warmup_steps) / float(total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)
    scheduler.total_steps = total_steps  # type: ignore[attr-defined]
    scheduler.warmup_steps = warmup_steps  # type: ignore[attr-defined]
    scheduler.min_lr_ratio = min_lr_ratio  # type: ignore[attr-defined]
    return scheduler


def make_grad_scaler(device: str | torch.device) -> Any:
    """Create a CUDA scaler, disabled on CPU, for complete checkpoints."""

    target = resolve_device(device)
    return torch.amp.GradScaler("cuda", enabled=target.type == "cuda")


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _batch_to_device(
    batch: Mapping[str, Any], device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    required = ("planes", "visit_counts", "legal_mask", "value")
    missing = [name for name in required if name not in batch]
    if missing:
        raise ReplayDataError(f"training batch is missing fields: {missing}")
    planes = batch["planes"].to(device=device, non_blocking=True).float()
    visits = batch["visit_counts"].to(device=device, non_blocking=True).float()
    legal_mask = batch["legal_mask"].to(device=device, non_blocking=True).bool()
    values = batch["value"].to(device=device, non_blocking=True).float()
    if visits.ndim != 2 or visits.shape[1] != ACTION_SPACE:
        raise ReplayDataError(f"visit_counts must have shape [B, {ACTION_SPACE}]")
    if legal_mask.shape != visits.shape:
        raise ReplayDataError("legal_mask and visit_counts shapes must match")
    if not bool(torch.all(torch.isfinite(visits))) or bool(torch.any(visits < 0)):
        raise ReplayDataError("visit_counts must be finite and non-negative")
    if bool(torch.any(visits.masked_select(~legal_mask) != 0)):
        raise ReplayDataError("visit_counts contains mass on an illegal action")
    if bool(torch.any(visits.sum(dim=1) <= 0)):
        raise ZeroVisitError("a training batch contains zero MCTS visit mass")
    return planes, visits, legal_mask, values


def _optimizer_step(
    model: nn.Module,
    batch: Mapping[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Any,
    *,
    device: torch.device,
    value_loss_weight: float,
    grad_clip: Optional[float],
) -> dict[str, float]:
    planes, visits, legal_mask, values = _batch_to_device(batch, device)
    optimizer.zero_grad(set_to_none=True)
    with _autocast(device):
        policy_logits, value_prediction = model(planes)
        loss, policy_loss, value_loss = policy_value_loss_components(
            policy_logits,
            value_prediction,
            target_value=values,
            legal_mask=legal_mask,
            value_loss_weight=value_loss_weight,
            visit_counts=visits,
        )
    if not bool(torch.isfinite(loss).all()):
        raise RuntimeError("encountered a non-finite loss while training")
    scaler.scale(loss).backward()
    if grad_clip is not None:
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    if scheduler is not None:
        scheduler.step()
    return {
        "loss": float(loss.detach().float().cpu()),
        "policy_loss": float(policy_loss.detach().float().cpu()),
        "value_loss": float(value_loss.detach().float().cpu()),
        "samples": float(planes.shape[0]),
    }


def train_one_epoch(
    model: nn.Module,
    data_loader: Iterable[Mapping[str, Any]],
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    device: str | torch.device = "cpu",
    value_loss_weight: float = 1.0,
    grad_clip: Optional[float] = 1.0,
) -> dict[str, float]:
    """Train one replay epoch using masked soft visit-count cross entropy."""

    target_device = resolve_device(device)
    model.to(target_device)
    model.train()
    value_loss_weight = _finite_nonnegative(value_loss_weight, "value_loss_weight")
    if grad_clip is not None:
        grad_clip = _finite_positive(grad_clip, "grad_clip")
    if scaler is None:
        scaler = make_grad_scaler(target_device)

    totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "samples": 0.0}
    for batch in data_loader:
        metrics = _optimizer_step(
            model,
            batch,
            optimizer,
            scheduler,
            scaler,
            device=target_device,
            value_loss_weight=value_loss_weight,
            grad_clip=grad_clip,
        )
        count = metrics["samples"]
        for name in ("loss", "policy_loss", "value_loss"):
            totals[name] += metrics[name] * count
        totals["samples"] += count
    if totals["samples"] <= 0:
        raise ReplayDataError("no replay samples were presented to the trainer")
    for name in ("loss", "policy_loss", "value_loss"):
        totals[name] /= totals["samples"]
    return totals


@dataclass
class TrainingResult:
    """Result returned by a formal training run."""

    model: PolicyValueNet
    history: list[dict[str, float]]
    global_step: int
    epoch: int
    checkpoint_path: Optional[Path]
    dataset_manifest: dict[str, Any]
    dataset_hash: str

    def __iter__(self) -> Iterator[Any]:
        yield self.model
        yield self.history


class Trainer:
    """Resumable candidate trainer for a verified NPZ replay dataset."""

    def __init__(
        self,
        source: Any,
        *,
        epochs: int = 10,
        max_steps: Optional[int] = None,
        batch_size: int = 1024,
        device: str | torch.device = "cpu",
        checkpoint: str | Path | None = None,
        best_checkpoint: str | Path | None = None,
        generation: Optional[int] = None,
        seed: int = 0,
        num_workers: int = 0,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        value_loss_weight: float = 1.0,
        grad_clip: Optional[float] = 1.0,
        warmup_steps: Optional[int] = None,
        min_lr_ratio: float = 0.1,
        mirror: bool = True,
        mirror_probability: float = 0.5,
        model: Optional[PolicyValueNet] = None,
        model_channels: int = 96,
        model_blocks: int = 8,
        checkpoint_interval_steps: int = 0,
    ) -> None:
        self.epochs = _positive_int(epochs, "epochs")
        self.max_steps = (
            None
            if max_steps is None
            else _positive_int(max_steps, "max_steps", allow_zero=True)
        )
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.device = resolve_device(device)
        self.checkpoint_path = None if checkpoint is None else Path(checkpoint).expanduser()
        self.best_checkpoint_path = (
            None if best_checkpoint is None else Path(best_checkpoint).expanduser()
        )
        if self.checkpoint_path is not None and self.best_checkpoint_path is not None:
            if self.checkpoint_path.resolve() == self.best_checkpoint_path.resolve():
                raise ValueError("candidate checkpoint and best checkpoint must differ")
        self.seed = _positive_int(seed, "seed", allow_zero=True)
        self.num_workers = _positive_int(num_workers, "num_workers", allow_zero=True)
        self.learning_rate = _finite_positive(learning_rate, "learning_rate")
        self.weight_decay = _finite_nonnegative(weight_decay, "weight_decay")
        self.value_loss_weight = _finite_nonnegative(
            value_loss_weight, "value_loss_weight"
        )
        self.grad_clip = None if grad_clip is None else _finite_positive(grad_clip, "grad_clip")
        self.warmup_steps = (
            None
            if warmup_steps is None
            else _positive_int(warmup_steps, "warmup_steps", allow_zero=True)
        )
        if isinstance(min_lr_ratio, bool) or not isinstance(min_lr_ratio, Real):
            raise ValueError("min_lr_ratio must be in [0, 1]")
        self.min_lr_ratio = float(min_lr_ratio)
        if not math.isfinite(self.min_lr_ratio) or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        self.checkpoint_interval_steps = _positive_int(
            checkpoint_interval_steps, "checkpoint_interval_steps", allow_zero=True
        )

        seed_everything(self.seed)
        self.dataset = (
            source
            if isinstance(source, ReplayDataset)
            else ReplayDataset(
                source,
                seed=self.seed,
                mirror=mirror,
                mirror_probability=mirror_probability,
            )
        )
        self.model: PolicyValueNet
        self.optimizer: torch.optim.Optimizer
        self.scheduler: Any
        self.scaler: Any
        self.generation = 0
        self.parent: Optional[str] = None
        self.global_step = 0
        self.completed_epochs = 0
        self.batch_in_epoch = 0
        self._last_metrics: dict[str, float] = {}

        resume_payload: Optional[dict[str, Any]] = None
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            resume_payload = load_checkpoint(
                self.checkpoint_path,
                map_location=self.device,
                restore_rng=False,
                expected_identity="candidate",
            )
            saved_hash = resume_payload.get("dataset_hash")
            if saved_hash != self.dataset.dataset_hash:
                raise CheckpointValidationError(
                    "candidate checkpoint dataset_hash does not match the supplied replay"
                )
            saved_extra = resume_payload.get("extra") or {}
            saved_config = saved_extra.get("training_config", {})
            schedule_total = int(
                saved_extra.get("schedule_total_steps", self._planned_total_steps(self.epochs))
            )
            if schedule_total <= 0:
                raise CheckpointValidationError("checkpoint schedule_total_steps must be positive")
            self.model = (
                model if model is not None else PolicyValueNet.from_config(resume_payload["model_config"])
            ).to(self.device)
            self.optimizer = build_optimizer(
                self.model,
                learning_rate=float(saved_config.get("learning_rate", self.learning_rate)),
                weight_decay=float(saved_config.get("weight_decay", self.weight_decay)),
            )
            self.scheduler = build_scheduler(
                self.optimizer,
                total_steps=schedule_total,
                warmup_steps=saved_config.get("warmup_steps", self.warmup_steps),
                min_lr_ratio=float(saved_config.get("min_lr_ratio", self.min_lr_ratio)),
            )
            self.scaler = make_grad_scaler(self.device)
            loaded = load_checkpoint(
                self.checkpoint_path,
                self.model,
                self.optimizer,
                self.scheduler,
                self.scaler,
                map_location=self.device,
                restore_rng=True,
                expected_identity="candidate",
                expected_dataset_hash=self.dataset.dataset_hash,
            )
            self.generation = int(loaded["generation"])
            self.parent = loaded.get("parent")
            self.global_step = int(loaded["global_step"])
            self.completed_epochs = int(loaded.get("epoch", 0))
            self.batch_in_epoch = int(saved_extra.get("batch_in_epoch", 0))
            self._schedule_total_steps = schedule_total
            self._validate_resume_position()
        else:
            if model is not None:
                self.model = model.to(self.device)
            elif self.best_checkpoint_path is not None:
                best_payload = load_checkpoint(
                    self.best_checkpoint_path,
                    map_location=self.device,
                    restore_rng=False,
                    expected_identity="best",
                )
                self.model = PolicyValueNet.from_config(best_payload["model_config"]).to(
                    self.device
                )
                self.model.load_state_dict(best_payload["model_state_dict"], strict=True)
                self.generation = (
                    int(best_payload["generation"]) + 1
                    if generation is None
                    else _positive_int(generation, "generation", allow_zero=True)
                )
                self.parent = checkpoint_sha256(self.best_checkpoint_path)
            else:
                self.model = PolicyValueNet(
                    channels=_positive_int(model_channels, "model_channels"),
                    num_blocks=_positive_int(model_blocks, "model_blocks", allow_zero=True),
                ).to(self.device)
                self.generation = (
                    0
                    if generation is None
                    else _positive_int(generation, "generation", allow_zero=True)
                )
            self.optimizer = build_optimizer(
                self.model,
                learning_rate=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            self._schedule_total_steps = self._planned_total_steps(self.epochs)
            self.scheduler = build_scheduler(
                self.optimizer,
                total_steps=self._schedule_total_steps,
                warmup_steps=self.warmup_steps,
                min_lr_ratio=self.min_lr_ratio,
            )
            self.scaler = make_grad_scaler(self.device)

        if generation is not None and resume_payload is not None:
            expected = _positive_int(generation, "generation", allow_zero=True)
            if expected != self.generation:
                raise CheckpointValidationError(
                    f"resume generation {self.generation} does not match requested {expected}"
                )

    def _planned_total_steps(self, epochs: int) -> int:
        batches = math.ceil(len(self.dataset) / self.batch_size)
        if self.max_steps is not None:
            return max(1, self.max_steps)
        return max(1, _positive_int(epochs, "epochs") * batches)

    def _validate_resume_position(self) -> None:
        batches = math.ceil(len(self.dataset) / self.batch_size)
        if self.batch_in_epoch < 0 or self.batch_in_epoch > batches:
            raise CheckpointValidationError(
                f"checkpoint batch_in_epoch={self.batch_in_epoch} is outside [0, {batches}]"
            )

    def _training_config(self) -> dict[str, Any]:
        return {
            "trainer_version": TRAINER_VERSION,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "value_loss_weight": self.value_loss_weight,
            "grad_clip": self.grad_clip,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
        }

    def _checkpoint_extra(self) -> dict[str, Any]:
        return {
            "trainer_version": TRAINER_VERSION,
            "training_config": self._training_config(),
            "schedule_total_steps": int(self._schedule_total_steps),
            "batch_in_epoch": int(self.batch_in_epoch),
            "dataset_shards": int(self.dataset.num_shards),
            "parent_checkpoint_sha256": self.parent,
        }

    def save(self, metrics: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, Any]]:
        """Write the current candidate checkpoint, if configured."""

        if self.checkpoint_path is None:
            return None
        return save_checkpoint(
            self.checkpoint_path,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            generation=self.generation,
            parent=self.parent,
            identity="candidate",
            global_step=self.global_step,
            epoch=self.completed_epochs,
            dataset_manifest=self.dataset.manifest,
            dataset_hash=self.dataset.dataset_hash,
            metrics=dict(metrics or self._last_metrics),
            extra=self._checkpoint_extra(),
        )

    def fit(self) -> TrainingResult:
        """Run until the requested epoch/step target and save the candidate."""

        self.model.train()
        target_epoch = self.completed_epochs + self.epochs
        target_step = self.max_steps
        history: list[dict[str, float]] = []
        total_batches = math.ceil(len(self.dataset) / self.batch_size)

        while self.completed_epochs < target_epoch:
            if target_step is not None and self.global_step >= target_step:
                break
            epoch = self.completed_epochs
            loader = make_replay_loader(
                self.dataset,
                batch_size=self.batch_size,
                epoch=epoch,
                seed=self.seed,
                num_workers=self.num_workers,
                device=self.device,
            )
            sums = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "samples": 0.0}
            consumed_any = False
            for batch_index, batch in enumerate(loader):
                if batch_index < self.batch_in_epoch:
                    continue
                if target_step is not None and self.global_step >= target_step:
                    break
                metrics = _optimizer_step(
                    self.model,
                    batch,
                    self.optimizer,
                    self.scheduler,
                    self.scaler,
                    device=self.device,
                    value_loss_weight=self.value_loss_weight,
                    grad_clip=self.grad_clip,
                )
                consumed_any = True
                count = metrics["samples"]
                for name in ("loss", "policy_loss", "value_loss"):
                    sums[name] += metrics[name] * count
                sums["samples"] += count
                self.global_step += 1
                self.batch_in_epoch = batch_index + 1
                self._last_metrics = dict(metrics)
                if (
                    self.checkpoint_interval_steps > 0
                    and self.global_step % self.checkpoint_interval_steps == 0
                ):
                    self.save(metrics)

            if self.batch_in_epoch >= total_batches:
                self.completed_epochs += 1
                self.batch_in_epoch = 0
                if sums["samples"] > 0:
                    history.append(
                        {
                            "epoch": float(self.completed_epochs),
                            "loss": sums["loss"] / sums["samples"],
                            "policy_loss": sums["policy_loss"] / sums["samples"],
                            "value_loss": sums["value_loss"] / sums["samples"],
                            "samples": sums["samples"],
                            "global_step": float(self.global_step),
                        }
                    )
            elif not consumed_any:
                raise ReplayDataError("trainer made no progress in a replay epoch")

            if target_step is not None and self.global_step >= target_step:
                break

        self.save(self._last_metrics)
        return TrainingResult(
            model=self.model,
            history=history,
            global_step=self.global_step,
            epoch=self.completed_epochs,
            checkpoint_path=self.checkpoint_path,
            dataset_manifest=self.dataset.manifest,
            dataset_hash=self.dataset.dataset_hash,
        )


ReplayTrainer = Trainer


def run_replay_training(source: Any, **kwargs: Any) -> TrainingResult:
    """Construct Trainer, run it, and return the full result."""

    return Trainer(source, **kwargs).fit()


__all__ = [
    "ACTION_SPACE",
    "DATASET_MANIFEST_VERSION",
    "NPZReplayDataset",
    "QuoridorReplayDataset",
    "ReplayDataError",
    "ReplayDataset",
    "ReplayTrainer",
    "TRAINER_VERSION",
    "Trainer",
    "TrainingResult",
    "ZeroVisitError",
    "build_optimizer",
    "build_scheduler",
    "collate_replay_samples",
    "make_grad_scaler",
    "make_replay_loader",
    "resolve_device",
    "resolve_replay_shards",
    "run_replay_training",
    "seed_everything",
    "train_one_epoch",
]
