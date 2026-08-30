"""Tests for local, same-network PUCT self-play."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from ai.checkpoint import save_checkpoint
from ai.model import PolicyValueNet
from ai.replay_buffer import ReplayBuffer
from ai.self_play import (
    SelfPlayConfig,
    SelfPlayValidationError,
    generate_self_play_run,
    load_frozen_best_checkpoint,
    play_game,
    write_self_play_shard,
)


class UniformEvaluator:
    """A deterministic local evaluator whose root visits are not one-hot."""

    def evaluate(self, canonical_planes: np.ndarray):
        assert np.asarray(canonical_planes).shape == (7, 9, 9)
        return np.zeros(132, dtype=np.float64), 0.0


class ForwardEvaluator:
    """Prefer canonical forward movement for a quick deterministic win."""

    def evaluate(self, canonical_planes: np.ndarray):
        logits = np.full(132, -8.0, dtype=np.float64)
        logits[0] = 8.0  # canonical M:U for whichever side is to play
        return logits, 0.0


def test_self_play_uses_visit_distribution_and_is_reproducible():
    config = SelfPlayConfig(
        games=1,
        simulations=8,
        max_plies=6,
        seed=17,
        temperature=1.0,
        temperature_cutoff=3,
        root_dirichlet_noise=False,
    )
    first = generate_self_play_run(
        UniformEvaluator(), checkpoint_sha256="a" * 64, config=config
    )
    second = generate_self_play_run(
        UniformEvaluator(), checkpoint_sha256="a" * 64, config=config
    )

    for name in first.samples:
        np.testing.assert_array_equal(first.samples[name], second.samples[name])
    visits = first.samples["visit_counts"]
    assert visits.shape == (6, 132)
    assert np.all(visits.sum(axis=1) == config.simulations)
    assert any(np.count_nonzero(row) > 1 for row in visits)
    assert np.all(visits[first.samples["legal_masks"] == 0] == 0)
    rows = np.arange(len(first.samples["selected"]))
    assert np.all(
        first.samples["legal_masks"][rows, first.samples["selected"]] == 1
    )


def test_terminal_values_are_from_each_sample_to_play_perspective():
    result = play_game(
        ForwardEvaluator(),
        simulations=1,
        max_plies=32,
        seed=3,
        temperature=0.0,
        temperature_cutoff=0,
        root_dirichlet_noise=False,
    )

    assert result.winner == 1
    assert result.termination_reason == "win"
    values = [row["value"] for row in result.rows]
    to_play = [row["to_play"] for row in result.rows]
    assert values
    assert all(value == (1 if player == result.winner else -1) for value, player in zip(values, to_play))


def test_best_checkpoint_is_loaded_once_and_written_with_exact_digest(tmp_path):
    checkpoint = tmp_path / "best.pt"
    model = PolicyValueNet(channels=2, num_blocks=0)
    save_checkpoint(checkpoint, model, identity="best", generation=0)
    expected_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    frozen = load_frozen_best_checkpoint(checkpoint, device="cpu")
    assert frozen.sha256 == expected_digest
    assert frozen.payload["identity"] == "best"

    shard = tmp_path / "replay"
    manifest = write_self_play_shard(
        shard,
        checkpoint=checkpoint,
        device="cpu",
        config=SelfPlayConfig(
            generation=1,
            games=1,
            simulations=1,
            max_plies=2,
            seed=4,
            root_dirichlet_noise=False,
        ),
    )
    assert manifest["source"] == "local-mcts-self-play"
    assert manifest["mcts"]["policy_target"] == "visit-counts"
    assert manifest["checkpoint_sha256"] == expected_digest
    replay = ReplayBuffer(shard)
    assert replay.generations == (1,)
    assert replay.total_samples == 2


def test_candidate_checkpoint_is_rejected_for_production_self_play(tmp_path):
    checkpoint = tmp_path / "candidate.pt"
    save_checkpoint(
        checkpoint,
        PolicyValueNet(channels=2, num_blocks=0),
        identity="candidate",
        generation=1,
    )
    with pytest.raises(Exception, match="identity='best'"):
        load_frozen_best_checkpoint(checkpoint)


def test_transaction_failure_does_not_publish_a_pair(tmp_path, monkeypatch):
    import ai.self_play as self_play

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic write failure")

    monkeypatch.setattr(self_play, "write_shard", fail)
    output = tmp_path / "replay"
    with pytest.raises(RuntimeError, match="synthetic"):
        write_self_play_shard(
            output,
            evaluator=UniformEvaluator(),
            checkpoint_sha256="b" * 64,
            config=SelfPlayConfig(
                games=1,
                simulations=2,
                max_plies=1,
                root_dirichlet_noise=False,
            ),
        )
    assert not list(tmp_path.rglob("*.npz"))
    assert not list(tmp_path.rglob("*.manifest.json"))
