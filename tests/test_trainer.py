import hashlib

import numpy as np
import pytest
import torch

from ai.checkpoint import load_checkpoint, save_checkpoint
from ai.encoding import (
    mirror_legal_mask,
    mirror_planes,
    mirror_selected,
    mirror_visit_counts,
)
from ai.model import PolicyValueNet
from ai.sample_store import STATE_HASH_DTYPE, make_manifest, write_shard
from ai.trainer import (
    ReplayDataError,
    ReplayDataset,
    ZeroVisitError,
    run_replay_training,
)
from ai.quoridor_engine import GameState


def _samples(count: int = 4, *, zero_visits: bool = False) -> dict[str, np.ndarray]:
    state_hash = GameState.initial().state_hash
    planes = np.zeros((count, 7, 9, 9), dtype=np.float16)
    visits = np.zeros((count, 132), dtype=np.uint16)
    legal = np.ones((count, 132), dtype=np.uint8)
    selected = np.arange(count, dtype=np.uint16)
    values = np.asarray([1 if index % 2 else -1 for index in range(count)], dtype=np.int8)
    for index in range(count):
        planes[index, 0, 1, index + 1] = index + 1
        visits[index, index] = 3
        visits[index, (index + 20) % 132] = 1
    if zero_visits:
        visits[0] = 0
    return {
        "planes": planes,
        "visit_counts": visits,
        "legal_masks": legal,
        "values": values,
        "selected": selected,
        "to_play": np.ones(count, dtype=np.uint8),
        "game_id": np.zeros(count, dtype=np.uint32),
        "ply": np.arange(count, dtype=np.uint16),
        "state_hash": np.asarray([state_hash] * count, dtype=STATE_HASH_DTYPE),
    }


def _write_shard(path, *, zero_visits: bool = False, count: int = 4):
    samples = _samples(count, zero_visits=zero_visits)
    manifest = make_manifest(
        generation=0,
        checkpoint_sha256="0" * 64,
        mcts={"simulations": 4, "policy_target": "visit-counts"},
        seed_range={"start": 0, "end": 0},
        games=1,
        samples=count,
        termination_reasons={"max_plies": 1},
        shard_sha256="0" * 64,
    )
    write_shard(path, samples, manifest)
    return samples


def test_replay_dataset_requires_verified_npz_and_mirror_is_consistent(tmp_path):
    shard = tmp_path / "g0000.npz"
    _write_shard(shard)

    base = ReplayDataset(shard, seed=19, mirror=False)
    mirrored = ReplayDataset(shard, seed=19, mirror=True, mirror_probability=1.0)
    first = base[0]
    transformed = mirrored[0]

    np.testing.assert_array_equal(
        transformed["planes"].numpy(), mirror_planes(first["planes"].numpy())
    )
    np.testing.assert_array_equal(
        transformed["visit_counts"].numpy(), mirror_visit_counts(first["visit_counts"].numpy())
    )
    np.testing.assert_array_equal(
        transformed["legal_mask"].numpy(), mirror_legal_mask(first["legal_mask"].numpy())
    )
    assert int(transformed["selected"]) == mirror_selected(int(first["selected"]))

    same_a = ReplayDataset(shard, seed=23, mirror=True)
    same_b = ReplayDataset(shard, seed=23, mirror=True)
    for epoch in (0, 1, 2):
        same_a.set_epoch(epoch)
        same_b.set_epoch(epoch)
        for index in range(len(same_a)):
            assert same_a[index]["mirrored"] == same_b[index]["mirrored"]
            assert torch.equal(same_a[index]["planes"], same_b[index]["planes"])
            assert torch.equal(same_a[index]["visit_counts"], same_b[index]["visit_counts"])
            assert torch.equal(same_a[index]["legal_mask"], same_b[index]["legal_mask"])

    wrong_format = tmp_path / "old.jsonl"
    wrong_format.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ReplayDataError, match="not an NPZ replay shard"):
        ReplayDataset(wrong_format)


def test_zero_visit_rows_are_rejected_before_training(tmp_path):
    shard = tmp_path / "bad.npz"
    _write_shard(shard, zero_visits=True)
    with pytest.raises(ZeroVisitError, match="zero MCTS visit mass"):
        ReplayDataset(shard)


def test_formal_training_saves_full_candidate_checkpoint_and_max_steps(tmp_path):
    shard = tmp_path / "g0000.npz"
    _write_shard(shard, count=4)
    checkpoint = tmp_path / "candidate.pt"

    result = run_replay_training(
        shard,
        epochs=5,
        max_steps=2,
        batch_size=2,
        device="cpu",
        checkpoint=checkpoint,
        seed=7,
        mirror=False,
        model_channels=4,
        model_blocks=0,
        warmup_steps=1,
        grad_clip=0.5,
    )
    payload = load_checkpoint(checkpoint, map_location="cpu", restore_rng=False)

    assert result.global_step == 2
    assert payload["global_step"] == 2
    assert payload["identity"] == payload["role"] == "candidate"
    assert payload["dataset_hash"] == result.dataset_hash
    assert payload["dataset_manifest"]["format"] == "qdr-replay-input-v1"
    assert payload["optimizer_state_dict"]
    assert payload["scheduler_state_dict"]
    assert payload["scaler_state_dict"] == {}
    assert payload["extra"]["schedule_total_steps"] == 2
    assert isinstance(payload["extra"]["batch_in_epoch"], int)


def test_candidate_starts_from_best_and_records_lineage(tmp_path):
    shard = tmp_path / "g0000.npz"
    _write_shard(shard, count=2)
    best = tmp_path / "best.pt"
    candidate = tmp_path / "candidate.pt"
    torch.manual_seed(31)
    best_model = PolicyValueNet(channels=4, num_blocks=0)
    save_checkpoint(best, best_model, identity="best", generation=4)
    best_hash = hashlib.sha256(best.read_bytes()).hexdigest()

    result = run_replay_training(
        shard,
        epochs=1,
        max_steps=0,
        batch_size=2,
        device="cpu",
        checkpoint=candidate,
        best_checkpoint=best,
        seed=31,
        mirror=False,
    )
    payload = load_checkpoint(candidate, map_location="cpu", restore_rng=False)

    assert result.global_step == 0
    assert payload["generation"] == 5
    assert payload["parent"] == best_hash
    assert payload["extra"]["parent_checkpoint_sha256"] == best_hash
    for name, value in best_model.state_dict().items():
        assert torch.equal(value, payload["model_state_dict"][name])
