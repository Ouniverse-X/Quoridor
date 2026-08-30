"""Local arena gating and atomic candidate-to-best promotion.

This module has no service or network dependency.  A candidate is promoted
only after an already-completed :class:`ai.arena.ArenaSummary` satisfies the
formal score and paired-bootstrap gates.  All validation and staging happens
before the existing ``best`` checkpoint is replaced.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional

import torch

from .arena import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_CONFIDENCE,
    DEFAULT_GAMES,
    DEFAULT_MAX_PLIES,
    DEFAULT_SIMULATIONS,
    ArenaSummary,
    run_arena,
)
from .checkpoint import checkpoint_sha256, load_checkpoint


PROMOTION_SCHEMA_VERSION = "qdr-promotion-v1"
DEFAULT_MIN_SCORE_RATE = 0.55
DEFAULT_MIN_CI_LOWER = 0.50


class PromotionError(RuntimeError):
    """Raised when a valid promotion cannot be staged or committed."""


class PromotionConfigurationError(ValueError, PromotionError):
    """Raised for invalid promotion thresholds or paths."""


def _finite_rate(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PromotionConfigurationError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise PromotionConfigurationError(f"{name} must be in [0, 1]")
    return value


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    """Arena gates; defaults are the formal production thresholds."""

    min_score_rate: float = DEFAULT_MIN_SCORE_RATE
    min_ci_lower: float = DEFAULT_MIN_CI_LOWER
    min_games: Optional[int] = None
    confidence: float = DEFAULT_CONFIDENCE

    def __post_init__(self) -> None:
        score = _finite_rate(self.min_score_rate, "min_score_rate")
        lower = _finite_rate(self.min_ci_lower, "min_ci_lower")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise PromotionConfigurationError("confidence must be a finite number")
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
            raise PromotionConfigurationError("confidence must be between 0 and 1")
        if self.min_games is not None:
            if isinstance(self.min_games, bool) or not isinstance(self.min_games, int):
                raise PromotionConfigurationError("min_games must be an integer or null")
            if self.min_games <= 0:
                raise PromotionConfigurationError("min_games must be positive")
        object.__setattr__(self, "min_score_rate", score)
        object.__setattr__(self, "min_ci_lower", lower)
        object.__setattr__(self, "confidence", confidence)

    def check(self, summary: ArenaSummary | Mapping[str, Any]) -> tuple[bool, str]:
        """Return whether a summary passes all gates and a readable reason."""

        score, ci_lower, games = _summary_metrics(summary)
        if self.min_games is not None and games < self.min_games:
            return False, f"games {games} < required {self.min_games}"
        if score < self.min_score_rate:
            return False, f"score_rate {score:.6f} < {self.min_score_rate:.6f}"
        # The formal lower-bound gate is strict: exactly 50% is not enough.
        if ci_lower <= self.min_ci_lower:
            return False, f"paired_ci_lower {ci_lower:.6f} <= {self.min_ci_lower:.6f}"
        return True, "all promotion gates passed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_score_rate": self.min_score_rate,
            "min_ci_lower": self.min_ci_lower,
            "min_games": self.min_games,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Result of a gated promotion attempt."""

    promoted: bool
    reason: str
    candidate: str
    best: str
    candidate_generation: Optional[int] = None
    best_generation_before: Optional[int] = None
    parent: Optional[str] = None
    candidate_sha256: Optional[str] = None
    best_sha256_before: Optional[str] = None
    best_sha256_after: Optional[str] = None
    manifest: Optional[str] = None
    promotion_record: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "reason": self.reason,
            "candidate": self.candidate,
            "best": self.best,
            "candidate_generation": self.candidate_generation,
            "best_generation_before": self.best_generation_before,
            "parent": self.parent,
            "candidate_sha256": self.candidate_sha256,
            "best_sha256_before": self.best_sha256_before,
            "best_sha256_after": self.best_sha256_after,
            "manifest": self.manifest,
            "promotion_record": self.promotion_record,
        }


def _summary_metrics(summary: ArenaSummary | Mapping[str, Any]) -> tuple[float, float, int]:
    if isinstance(summary, ArenaSummary):
        return float(summary.score_rate), float(summary.ci_lower), int(summary.games)
    if not isinstance(summary, Mapping):
        raise PromotionConfigurationError("summary must be an ArenaSummary or mapping")
    try:
        score = float(summary["score_rate"])
        games = int(summary["games"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PromotionConfigurationError("summary needs score_rate and games") from exc
    ci = summary.get("paired_ci_lower", summary.get("ci_lower"))
    if ci is None and isinstance(summary.get("paired_bootstrap_ci"), Mapping):
        ci = summary["paired_bootstrap_ci"].get("lower")
    if ci is None:
        raise PromotionConfigurationError("summary needs paired_ci_lower")
    ci_lower = float(ci)
    if (
        games <= 0
        or not math.isfinite(score)
        or not math.isfinite(ci_lower)
        or not 0.0 <= score <= 1.0
        or not 0.0 <= ci_lower <= 1.0
    ):
        raise PromotionConfigurationError("summary metrics are invalid")
    return score, ci_lower, games


def _default_sidecar(path: Path, suffix: str) -> Path:
    return path.with_suffix(suffix)


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _manifest_source_bytes(
    source: Any,
    *,
    candidate_path: Path,
    candidate_payload: Mapping[str, Any],
    candidate_digest: str,
) -> tuple[bytes, str]:
    """Read an explicit/sidecar/embedded manifest without changing it."""

    if source is None:
        sidecar = _default_sidecar(candidate_path, ".manifest.json")
        if sidecar.is_file():
            return sidecar.read_bytes(), str(sidecar)
        embedded = candidate_payload.get("dataset_manifest")
        if isinstance(embedded, Mapping):
            return _json_bytes(dict(embedded)), "embedded:dataset_manifest"
        generated = {
            "schema_version": PROMOTION_SCHEMA_VERSION,
            "source": "checkpoint",
            "checkpoint_sha256": candidate_digest,
            "generation": candidate_payload.get("generation"),
        }
        return _json_bytes(generated), "generated:checkpoint"
    if isinstance(source, (str, os.PathLike, Path)):
        source_path = Path(source).expanduser()
        if not source_path.is_file():
            raise PromotionError(f"candidate manifest not found: {source_path}")
        return source_path.read_bytes(), str(source_path)
    if isinstance(source, Mapping):
        return _json_bytes(dict(source)), "mapping"
    if isinstance(source, bytes):
        return source, "bytes"
    raise PromotionConfigurationError("candidate_manifest must be a path, mapping, bytes, or null")


def _stage_bytes(destination: Path, data: bytes) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".promote.tmp", dir=destination.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor != -1:
            os.close(descriptor)
    return temporary


def _stage_torch_payload(destination: Path, payload: Mapping[str, Any]) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".promote.tmp", dir=destination.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor != -1:
            os.close(descriptor)
    return temporary


def _stage_backup(path: Path) -> Path:
    """Copy an existing destination to a same-directory rollback file."""

    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".backup.tmp", dir=path.parent
    )
    temporary = Path(name)
    os.close(descriptor)
    try:
        with path.open("rb") as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _cleanup(path: Optional[Path]) -> None:
    if path is not None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _commit_atomically(staged: Mapping[Path, Path]) -> None:
    """Replace all destinations and roll back old bytes if a commit fails."""

    backups: dict[Path, Optional[Path]] = {}
    replaced: list[Path] = []
    try:
        for target in staged:
            backups[target] = _stage_backup(target) if target.is_file() else None
        for target, temporary in staged.items():
            os.replace(temporary, target)
            replaced.append(target)
    except Exception as exc:
        rollback_error: Optional[BaseException] = None
        for target in reversed(replaced):
            backup = backups.get(target)
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
                    backups[target] = None
            except BaseException as rollback_exc:  # pragma: no cover - filesystem failure.
                rollback_error = rollback_exc
        if rollback_error is not None:
            raise PromotionError("promotion commit failed and rollback also failed") from rollback_error
        raise PromotionError("promotion commit failed; existing best was restored") from exc
    finally:
        for backup in backups.values():
            _cleanup(backup)
        for temporary in staged.values():
            _cleanup(temporary)


def _promoted_payload(
    candidate_payload: Mapping[str, Any],
    *,
    candidate_digest: str,
    best_digest_before: str,
    summary: ArenaSummary | Mapping[str, Any],
    policy: PromotionPolicy,
) -> dict[str, Any]:
    payload = dict(candidate_payload)
    # The lineage field is copied exactly from candidate.  Only the identity
    # changes because the destination now represents the current best.
    payload["identity"] = "best"
    payload["role"] = "best"
    payload["checkpoint_identity"] = "best"
    extra = dict(payload.get("extra") or {})
    extra["promotion"] = {
        "schema_version": PROMOTION_SCHEMA_VERSION,
        "candidate_sha256": candidate_digest,
        "best_sha256_before": best_digest_before,
        "parent": payload.get("parent"),
        "arena": _summary_for_record(summary),
        "policy": policy.to_dict(),
    }
    payload["extra"] = extra
    return payload


def _summary_for_record(summary: ArenaSummary | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(summary, ArenaSummary):
        return summary.to_dict(include_games=False)
    return dict(summary)


def promote_candidate(
    candidate: str | os.PathLike[str],
    best: str | os.PathLike[str],
    summary: ArenaSummary | Mapping[str, Any],
    *,
    policy: Optional[PromotionPolicy] = None,
    candidate_manifest: Any = None,
    best_manifest: Optional[str | os.PathLike[str]] = None,
    promotion_record: Optional[str | os.PathLike[str]] = None,
    record_path: Optional[str | os.PathLike[str]] = None,
) -> PromotionDecision:
    """Gate and atomically promote a candidate checkpoint.

    A rejected summary returns a non-promoted decision without reading or
    modifying the destination.  For an eligible summary, both checkpoints
    are validated before any destination replacement.  The promoted payload
    retains the candidate's ``parent`` and records source/destination SHA-256
    values in both the checkpoint metadata and a sidecar promotion record.
    """

    policy = policy or PromotionPolicy()
    candidate_path = Path(candidate).expanduser()
    best_path = Path(best).expanduser()
    if candidate_path.resolve() == best_path.resolve():
        raise PromotionConfigurationError("candidate and best must be different paths")
    accepted, reason = policy.check(summary)
    base_decision = dict(
        promoted=False,
        reason=reason,
        candidate=str(candidate_path),
        best=str(best_path),
    )
    if not accepted:
        return PromotionDecision(**base_decision)

    if not candidate_path.is_file():
        raise PromotionError(f"candidate checkpoint not found: {candidate_path}")
    if not best_path.is_file():
        raise PromotionError(f"best checkpoint not found: {best_path}")

    # Validate both source files before creating any destination sidecar.
    candidate_payload = load_checkpoint(
        candidate_path,
        map_location="cpu",
        restore_rng=False,
        expected_identity="candidate",
    )
    best_payload = load_checkpoint(
        best_path,
        map_location="cpu",
        restore_rng=False,
        expected_identity="best",
    )
    candidate_digest = checkpoint_sha256(candidate_path)
    best_digest_before = checkpoint_sha256(best_path)
    manifest_bytes, manifest_source = _manifest_source_bytes(
        candidate_manifest,
        candidate_path=candidate_path,
        candidate_payload=candidate_payload,
        candidate_digest=candidate_digest,
    )
    manifest_path = (
        Path(best_manifest).expanduser()
        if best_manifest is not None
        else _default_sidecar(best_path, ".manifest.json")
    )
    if record_path is not None and promotion_record is not None:
        if Path(record_path).expanduser().resolve() != Path(promotion_record).expanduser().resolve():
            raise PromotionConfigurationError("record_path and promotion_record disagree")
    record_destination = (
        Path(record_path).expanduser()
        if record_path is not None
        else Path(promotion_record).expanduser()
        if promotion_record is not None
        else _default_sidecar(best_path, ".promotion.json")
    )
    for destination in (best_path, manifest_path, record_destination):
        if destination.resolve() == candidate_path.resolve():
            raise PromotionConfigurationError("promotion outputs may not overwrite candidate")
    if len({path.resolve() for path in (best_path, manifest_path, record_destination)}) != 3:
        raise PromotionConfigurationError("best, manifest, and record paths must be distinct")

    promoted_payload = _promoted_payload(
        candidate_payload,
        candidate_digest=candidate_digest,
        best_digest_before=best_digest_before,
        summary=summary,
        policy=policy,
    )
    staged_checkpoint = _stage_torch_payload(best_path, promoted_payload)
    staged_manifest: Optional[Path] = None
    staged_record: Optional[Path] = None
    try:
        # Validate the exact bytes that are about to replace best.  This also
        # confirms that changing the identity did not break the checkpoint
        # contract.
        load_checkpoint(
            staged_checkpoint,
            map_location="cpu",
            restore_rng=False,
            expected_identity="best",
            expected_generation=int(candidate_payload["generation"]),
        )
        promoted_digest = checkpoint_sha256(staged_checkpoint)
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        record = {
            "schema_version": PROMOTION_SCHEMA_VERSION,
            "promoted": True,
            "candidate": str(candidate_path),
            "best": str(best_path),
            "candidate_generation": candidate_payload["generation"],
            "best_generation_before": best_payload["generation"],
            "parent": candidate_payload.get("parent"),
            "candidate_sha256": candidate_digest,
            "best_sha256_before": best_digest_before,
            "best_sha256_after": promoted_digest,
            "manifest_source": manifest_source,
            "manifest_sha256": manifest_digest,
            "arena": _summary_for_record(summary),
            "policy": policy.to_dict(),
        }
        staged_manifest = _stage_bytes(manifest_path, manifest_bytes)
        staged_record = _stage_bytes(record_destination, _json_bytes(record))
        _commit_atomically(
            {
                best_path: staged_checkpoint,
                manifest_path: staged_manifest,
                record_destination: staged_record,
            }
        )
        # Verify destination bytes after the atomic commit and return the
        # digest that the record promised.
        final_digest = checkpoint_sha256(best_path)
        if final_digest != promoted_digest:
            raise PromotionError("promoted best SHA-256 does not match staged bytes")
        return PromotionDecision(
            promoted=True,
            reason="all promotion gates passed",
            candidate=str(candidate_path),
            best=str(best_path),
            candidate_generation=int(candidate_payload["generation"]),
            best_generation_before=int(best_payload["generation"]),
            parent=candidate_payload.get("parent"),
            candidate_sha256=candidate_digest,
            best_sha256_before=best_digest_before,
            best_sha256_after=final_digest,
            manifest=str(manifest_path),
            promotion_record=str(record_destination),
        )
    finally:
        # _commit_atomically removes staged files on its normal and failure
        # paths.  These calls cover validation/staging failures before commit.
        _cleanup(staged_checkpoint)
        _cleanup(staged_manifest)
        _cleanup(staged_record)


def promote_if_eligible(*args: Any, **kwargs: Any) -> PromotionDecision:
    """Compatibility alias with an explicit gating-oriented name."""

    return promote_candidate(*args, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local Quoridor arena and promote candidate")
    parser.add_argument("--candidate", required=True, help="candidate checkpoint path")
    parser.add_argument("--best", required=True, help="best checkpoint path")
    parser.add_argument("--device", required=True, help="explicit device, e.g. cpu or cuda:1")
    parser.add_argument("--games", required=True, type=int, help="even number of paired games")
    parser.add_argument("--simulations", required=True, type=int, help="PUCT simulations per move")
    parser.add_argument("--seed", required=True, type=int, help="fixed arena seed")
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--min-score-rate", type=float, default=DEFAULT_MIN_SCORE_RATE)
    parser.add_argument("--min-ci-lower", type=float, default=DEFAULT_MIN_CI_LOWER)
    parser.add_argument("--min-games", type=int, default=None)
    parser.add_argument("--candidate-manifest", default=None)
    parser.add_argument("--best-manifest", default=None)
    parser.add_argument("--promotion-record", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_arena(
        args.candidate,
        args.best,
        games=args.games,
        simulations=args.simulations,
        device=args.device,
        seed=args.seed,
        max_plies=args.max_plies,
        bootstrap_resamples=args.bootstrap_resamples,
        confidence=args.confidence,
    )
    decision = promote_candidate(
        args.candidate,
        args.best,
        summary,
        policy=PromotionPolicy(
            min_score_rate=args.min_score_rate,
            min_ci_lower=args.min_ci_lower,
            min_games=args.min_games,
            confidence=args.confidence,
        ),
        candidate_manifest=args.candidate_manifest,
        best_manifest=args.best_manifest,
        promotion_record=args.promotion_record,
    )
    print(
        json.dumps(
            {"arena": summary.to_dict(include_games=False), "promotion": decision.to_dict()},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_MIN_CI_LOWER",
    "DEFAULT_MIN_SCORE_RATE",
    "PROMOTION_SCHEMA_VERSION",
    "PromotionConfigurationError",
    "PromotionDecision",
    "PromotionError",
    "PromotionPolicy",
    "build_parser",
    "main",
    "promote_candidate",
    "promote_if_eligible",
]
