"""Tests for strict generation-aware replay retention and sampling."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ai.replay_buffer import (
    ReplayBuffer,
    ReplayBufferError,
    ReplayShardValidationError,
    discover_replay_shards,
)
from ai.self_play import SelfPlayConfig, write_self_play_shard


class UniformEvaluator:
    def evaluate(self, canonical_planes: np.ndarray):
        return np.zeros(132, dtype=np.float64), 0.0


def _write_generation(root, generation: int, *, games: int = 1, worker_id: int = 0):
    return write_self_play_shard(
        root,
        evaluator=UniformEvaluator(),
        checkpoint_sha256=("a" if generation == 1 else "b") * 64,
        config=SelfPlayConfig(
            generation=generation,
            games=games,
            simulations=3,
            max_plies=2,
            seed=11,
            root_dirichlet_noise=False,
            workers=2,
            worker_id=worker_id,
        ),
    )


def test_replay_discovers_workers_keeps_recent_generations_and_samples_deterministically(
    tmp_path,
):
    root = tmp_path / "replay"
    _write_generation(root, 1, worker_id=0)
    _write_generation(root, 1, worker_id=1)
    _write_generation(root, 2, worker_id=0)

    replay = ReplayBuffer(root, max_generations=1, max_samples=3, seed=91)
    assert replay.generations == (2,)
    assert replay.available_samples == 2
    assert replay.total_samples == 2
    first = replay.sample(2)
    second = replay.sample(2)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])

    all_generations = ReplayBuffer(root, max_generations=2, max_samples=100)
    assert all_generations.generations == (1, 2)
    assert all_generations.generation_counts == {1: 4, 2: 2}


def test_corrupt_or_wrong_source_shard_is_rejected(tmp_path):
    root = tmp_path / "replay"
    _write_generation(root, 1)
    manifest_path = root / "g0001-w0000.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source"] = "local-bootstrap"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ReplayShardValidationError):
        ReplayBuffer(root)


def test_corrupt_npz_digest_and_non_npz_sources_are_rejected(tmp_path):
    root = tmp_path / "replay"
    _write_generation(root, 1)
    shard = root / "g0001-w0000.npz"
    shard.write_bytes(shard.read_bytes() + b"corruption")
    with pytest.raises(ReplayShardValidationError):
        discover_replay_shards(root)

    wrong_format = tmp_path / "samples.jsonl"
    wrong_format.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ReplayBufferError, match="only a directory or NPZ shard"):
        ReplayBuffer(wrong_format)


def test_expected_checkpoint_hash_filters_mismatched_generation(tmp_path):
    root = tmp_path / "replay"
    _write_generation(root, 1)
    with pytest.raises(ReplayShardValidationError):
        ReplayBuffer(root, expected_checkpoint_sha256="c" * 64)
