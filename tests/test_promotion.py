"""Tests for local arena gating and atomic checkpoint promotion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ai.promotion as promotion_module
from ai.arena import ArenaSummary, GameResult
from ai.checkpoint import checkpoint_sha256, load_checkpoint, save_checkpoint
from ai.model import PolicyValueNet
from ai.promotion import PromotionError, PromotionPolicy, promote_candidate


def _summary(*scores: float) -> ArenaSummary:
    results = []
    for index, score in enumerate(scores):
        results.append(
            GameResult(
                game_index=index,
                pair_index=index // 2,
                game_in_pair=index % 2,
                first_player=1,
                candidate_player=1 if index % 2 == 0 else 2,
                best_player=2 if index % 2 == 0 else 1,
                winner=1 if score == 1.0 else 2 if score == 0.0 else None,
                candidate_score=score,
                plies=1,
                termination_reason="winner" if score != 0.5 else "threefold_repetition",
                opening_seed=101,
            )
        )
    return ArenaSummary.from_results(
        results,
        seed=11,
        simulations=4,
        device="cpu",
        bootstrap_resamples=256,
    )


def _write_checkpoint(path, *, identity: str, generation: int, parent=None):
    model = PolicyValueNet(channels=2, num_blocks=0)
    return save_checkpoint(
        path,
        model,
        generation=generation,
        parent=parent,
        identity=identity,
        metrics={"fixture": True},
    )


def test_rejected_promotion_does_not_modify_best_or_write_outputs(tmp_path):
    candidate = tmp_path / "candidate.pt"
    best = tmp_path / "best.pt"
    _write_checkpoint(candidate, identity="candidate", generation=1, parent="best-g0000")
    _write_checkpoint(best, identity="best", generation=0)
    manifest = tmp_path / "best.manifest.json"
    manifest.write_text('{"old": true}\n', encoding="utf-8")
    before = best.read_bytes()
    before_hash = checkpoint_sha256(best)

    decision = promote_candidate(
        candidate,
        best,
        _summary(0.0, 0.0),
        best_manifest=manifest,
    )

    assert decision.promoted is False
    assert best.read_bytes() == before
    assert checkpoint_sha256(best) == before_hash
    assert manifest.read_text(encoding="utf-8") == '{"old": true}\n'
    assert not (tmp_path / "best.promotion.json").exists()


def test_successful_promotion_is_atomic_and_retains_parent_and_hashes(tmp_path):
    candidate = tmp_path / "candidate.pt"
    best = tmp_path / "best.pt"
    candidate_payload = _write_checkpoint(
        candidate,
        identity="candidate",
        generation=1,
        parent="best-sha256-parent",
    )
    _write_checkpoint(best, identity="best", generation=0)
    candidate_manifest = tmp_path / "candidate.manifest.json"
    candidate_manifest.write_text('{"generation": 1, "source": "test"}\n', encoding="utf-8")
    best_manifest = tmp_path / "best.manifest.json"
    record = tmp_path / "promotion.json"

    decision = promote_candidate(
        candidate,
        best,
        _summary(1.0, 1.0),
        candidate_manifest=candidate_manifest,
        best_manifest=best_manifest,
        promotion_record=record,
    )

    assert decision.promoted is True
    promoted = load_checkpoint(
        best,
        map_location="cpu",
        restore_rng=False,
        expected_identity="best",
        expected_generation=1,
    )
    assert promoted["parent"] == candidate_payload["parent"] == "best-sha256-parent"
    assert decision.candidate_sha256 == checkpoint_sha256(candidate)
    assert decision.best_sha256_after == checkpoint_sha256(best)
    assert best_manifest.read_bytes() == candidate_manifest.read_bytes()
    record_payload = json.loads(record.read_text(encoding="utf-8"))
    assert record_payload["candidate_sha256"] == decision.candidate_sha256
    assert record_payload["best_sha256_after"] == decision.best_sha256_after
    assert record_payload["parent"] == "best-sha256-parent"
    assert not list(tmp_path.glob("*.promote.tmp"))
    assert not list(tmp_path.glob("*.backup.tmp"))


def test_commit_error_rolls_back_best_bytes(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate.pt"
    best = tmp_path / "best.pt"
    _write_checkpoint(candidate, identity="candidate", generation=1, parent="parent")
    _write_checkpoint(best, identity="best", generation=0)
    before = best.read_bytes()
    record = tmp_path / "promotion.json"
    original_replace = promotion_module.os.replace
    failed = {"value": False}

    def fail_record_once(source, destination):
        if Path(destination).resolve() == record.resolve() and not failed["value"]:
            failed["value"] = True
            raise OSError("simulated record publish failure")
        return original_replace(source, destination)

    monkeypatch.setattr(promotion_module.os, "replace", fail_record_once)
    with pytest.raises(PromotionError, match="promotion commit failed"):
        promote_candidate(candidate, best, _summary(1.0, 1.0), promotion_record=record)
    assert best.read_bytes() == before
    assert not record.exists()
    assert not list(tmp_path.glob("*.promote.tmp"))
    assert not list(tmp_path.glob("*.backup.tmp"))


def test_default_policy_requires_strict_ci_lower_bound_above_fifty_percent():
    policy = PromotionPolicy()
    assert policy.min_score_rate == pytest.approx(0.55)
    assert policy.min_ci_lower == pytest.approx(0.50)
    accepted, _ = policy.check({"score_rate": 0.80, "paired_ci_lower": 0.50, "games": 200})
    assert accepted is False
