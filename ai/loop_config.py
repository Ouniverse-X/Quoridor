"""Validated configuration for the local multi-generation training loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping, TypeVar


LOOP_CONFIG_VERSION = "qdr-loop-config-v1"


class LoopConfigError(ValueError):
    """Raised when a loop configuration is incomplete or inconsistent."""


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LoopConfigError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LoopConfigError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise LoopConfigError(f"{name} must be a finite number")
    if minimum is not None and result < minimum:
        raise LoopConfigError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise LoopConfigError(f"{name} must be <= {maximum}")
    return result


@dataclass(frozen=True, slots=True)
class PathSettings:
    best_checkpoint: str = "checkpoints/best.pt"
    candidate_dir: str = "checkpoints/candidates"
    replay_dir: str = "data/replay"
    bootstrap_dir: str = "data/bootstrap"
    log_dir: str = "logs/training"
    state_file: str = "logs/training/state.json"

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, str) or not value.strip():
                raise LoopConfigError(f"paths.{field.name} must be a non-empty path")


@dataclass(frozen=True, slots=True)
class BootstrapSettings:
    enabled: bool = True
    games: int = 64
    max_plies: int = 256
    seed: int = 7
    strategy: str = "heuristic"
    max_wall_candidates: int = 24
    train_epochs: int = 10
    train_steps: int = 500
    batch_size: int = 1024
    model_channels: int = 64
    model_blocks: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise LoopConfigError("bootstrap.enabled must be boolean")
        for name, minimum in (
            ("games", 1),
            ("max_plies", 1),
            ("seed", 0),
            ("max_wall_candidates", 1),
            ("train_epochs", 1),
            ("train_steps", 0),
            ("batch_size", 1),
            ("model_channels", 1),
            ("model_blocks", 0),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), f"bootstrap.{name}", minimum=minimum))
        if self.strategy not in {"random", "shortest", "heuristic"}:
            raise LoopConfigError("bootstrap.strategy must be random, shortest, or heuristic")


@dataclass(frozen=True, slots=True)
class SelfPlaySettings:
    games: int = 64
    simulations: int = 128
    max_plies: int = 256
    seed: int = 1000
    temperature: float = 1.0
    temperature_cutoff: int = 30
    c_puct: float = 1.5
    root_dirichlet_noise: bool = True
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    workers: int = 1

    def __post_init__(self) -> None:
        for name, minimum in (
            ("games", 1),
            ("simulations", 1),
            ("max_plies", 1),
            ("seed", 0),
            ("temperature_cutoff", 0),
            ("workers", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), f"self_play.{name}", minimum=minimum))
        if self.games % self.workers:
            raise LoopConfigError("self_play.games must be divisible by self_play.workers")
        for name, minimum, maximum in (
            ("temperature", 0.0, None),
            ("c_puct", 0.0, None),
            ("dirichlet_alpha", 0.0, None),
            ("dirichlet_epsilon", 0.0, 1.0),
        ):
            object.__setattr__(self, name, _number(getattr(self, name), f"self_play.{name}", minimum=minimum, maximum=maximum))
        if self.dirichlet_alpha <= 0:
            raise LoopConfigError("self_play.dirichlet_alpha must be positive")
        if not isinstance(self.root_dirichlet_noise, bool):
            raise LoopConfigError("self_play.root_dirichlet_noise must be boolean")


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    epochs: int = 10
    max_steps: int = 500
    batch_size: int = 1024
    num_workers: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    value_loss_weight: float = 1.0
    grad_clip: float = 1.0
    warmup_steps: int | None = None
    min_lr_ratio: float = 0.1
    mirror_probability: float = 0.5
    checkpoint_interval_steps: int = 0

    def __post_init__(self) -> None:
        for name, minimum in (
            ("epochs", 1),
            ("max_steps", 0),
            ("batch_size", 1),
            ("num_workers", 0),
            ("checkpoint_interval_steps", 0),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), f"training.{name}", minimum=minimum))
        if self.warmup_steps is not None:
            object.__setattr__(self, "warmup_steps", _integer(self.warmup_steps, "training.warmup_steps", minimum=0))
        for name, minimum, maximum in (
            ("learning_rate", 0.0, None),
            ("weight_decay", 0.0, None),
            ("value_loss_weight", 0.0, None),
            ("grad_clip", 0.0, None),
            ("min_lr_ratio", 0.0, 1.0),
            ("mirror_probability", 0.0, 1.0),
        ):
            object.__setattr__(self, name, _number(getattr(self, name), f"training.{name}", minimum=minimum, maximum=maximum))
        if self.learning_rate <= 0 or self.grad_clip <= 0:
            raise LoopConfigError("training.learning_rate and training.grad_clip must be positive")


@dataclass(frozen=True, slots=True)
class ArenaSettings:
    games: int = 40
    simulations: int = 128
    max_plies: int = 512
    seed: int = 2000
    bootstrap_resamples: int = 2000
    confidence: float = 0.95

    def __post_init__(self) -> None:
        for name, minimum in (
            ("games", 2),
            ("simulations", 1),
            ("max_plies", 1),
            ("seed", 0),
            ("bootstrap_resamples", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), f"arena.{name}", minimum=minimum))
        if self.games % 2:
            raise LoopConfigError("arena.games must be even")
        object.__setattr__(self, "confidence", _number(self.confidence, "arena.confidence", minimum=0.0, maximum=1.0))
        if not 0 < self.confidence < 1:
            raise LoopConfigError("arena.confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class PromotionSettings:
    min_score_rate: float = 0.55
    min_ci_lower: float = 0.50
    min_games: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_score_rate", _number(self.min_score_rate, "promotion.min_score_rate", minimum=0.0, maximum=1.0))
        object.__setattr__(self, "min_ci_lower", _number(self.min_ci_lower, "promotion.min_ci_lower", minimum=0.0, maximum=1.0))
        if self.min_games is not None:
            object.__setattr__(self, "min_games", _integer(self.min_games, "promotion.min_games", minimum=1))


@dataclass(frozen=True, slots=True)
class LoopConfig:
    schema_version: str = LOOP_CONFIG_VERSION
    generations: int = 5
    device: str = "cuda:1"
    autocast: bool = True
    replay_max_generations: int = 10
    replay_max_samples: int = 1_000_000
    paths: PathSettings = PathSettings()
    bootstrap: BootstrapSettings = BootstrapSettings()
    self_play: SelfPlaySettings = SelfPlaySettings()
    training: TrainingSettings = TrainingSettings()
    arena: ArenaSettings = ArenaSettings()
    promotion: PromotionSettings = PromotionSettings()

    def __post_init__(self) -> None:
        if self.schema_version != LOOP_CONFIG_VERSION:
            raise LoopConfigError(f"schema_version must be {LOOP_CONFIG_VERSION!r}")
        object.__setattr__(self, "generations", _integer(self.generations, "generations", minimum=1))
        object.__setattr__(self, "replay_max_generations", _integer(self.replay_max_generations, "replay_max_generations", minimum=1))
        object.__setattr__(self, "replay_max_samples", _integer(self.replay_max_samples, "replay_max_samples", minimum=1))
        if not isinstance(self.device, str) or not self.device.strip() or self.device == "auto":
            raise LoopConfigError("device must explicitly name cpu or cuda:N")
        if not isinstance(self.autocast, bool):
            raise LoopConfigError("autocast must be boolean")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _load_section(cls: type[T], raw: Any, name: str) -> T:
    if raw is None:
        return cls()  # type: ignore[call-arg]
    if not isinstance(raw, Mapping):
        raise LoopConfigError(f"{name} must be a JSON object")
    allowed = {field.name for field in fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise LoopConfigError(f"unknown {name} fields: {sorted(unknown)}")
    return cls(**dict(raw))  # type: ignore[arg-type]


def config_from_dict(raw: Mapping[str, Any]) -> LoopConfig:
    """Build a strict configuration and reject misspelled fields."""

    if not isinstance(raw, Mapping):
        raise LoopConfigError("configuration root must be a JSON object")
    nested = {
        "paths": PathSettings,
        "bootstrap": BootstrapSettings,
        "self_play": SelfPlaySettings,
        "training": TrainingSettings,
        "arena": ArenaSettings,
        "promotion": PromotionSettings,
    }
    allowed = {field.name for field in fields(LoopConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise LoopConfigError(f"unknown configuration fields: {sorted(unknown)}")
    values = dict(raw)
    for name, cls in nested.items():
        values[name] = _load_section(cls, raw.get(name), name)
    return LoopConfig(**values)


def load_loop_config(path: str | Path) -> LoopConfig:
    config_path = Path(path).expanduser()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise LoopConfigError(f"cannot read configuration {config_path}: {exc}") from exc
    return config_from_dict(raw)


__all__ = [
    "ArenaSettings",
    "BootstrapSettings",
    "LOOP_CONFIG_VERSION",
    "LoopConfig",
    "LoopConfigError",
    "PathSettings",
    "PromotionSettings",
    "SelfPlaySettings",
    "TrainingSettings",
    "config_from_dict",
    "load_loop_config",
]
