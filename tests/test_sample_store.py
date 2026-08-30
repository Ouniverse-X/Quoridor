"""Tests for strict NPZ shards and atomic manifests."""

import hashlib
import json

import numpy as np
import pytest

from ai.encoding import encode_canonical_planes
from ai.quoridor_engine import GameState
from ai.sample_store import (
    SAMPLE_FIELDS,
    STATE_HASH_DTYPE,
    ManifestValidationError,
    SampleValidationError,
    make_manifest,
    read_manifest,
    read_shard,
    read_shard_with_manifest,
    validate_sample_arrays,
    write_shard,
)


def sample_batch() -> dict[str, np.ndarray]:
    state = GameState.initial()
    n = 2
    planes = np.stack(
        [encode_canonical_planes(state), encode_canonical_planes(state)], axis=0
    ).astype(np.float16)
    legal = np.zeros((n, 132), dtype=np.uint8)
    legal[:, :3] = 1
    legal[:, 4:] = 1
    visits = np.zeros((n, 132), dtype=np.uint16)
    visits[:, 0] = 5
    visits[:, 4] = 2
    return {
        "planes": planes,
        "visit_counts": visits,
        "legal_masks": legal,
        "values": np.array([0, 1], dtype=np.int8),
        "selected": np.array([0, 4], dtype=np.uint16),
        "to_play": np.array([1, 1], dtype=np.uint8),
        "game_id": np.array([7, 7], dtype=np.uint32),
        "ply": np.array([0, 1], dtype=np.uint16),
        "state_hash": np.array([state.state_hash, state.state_hash], dtype="S71"),
    }


def manifest_for(batch: dict[str, np.ndarray]) -> dict:
    return make_manifest(
        generation=3,
        checkpoint_sha256="a" * 64,
        mcts={"simulations": 32, "cpuct": 1.5},
        seed_range={"start": 100, "end": 101},
        games=2,
        samples=len(batch["values"]),
        termination_reasons={"win": 1, "draw": 1},
        shard_sha256="0" * 64,
    )


def test_sample_contract_coerces_writer_inputs_and_has_fixed_dtypes():
    batch = sample_batch()
    batch["planes"] = batch["planes"].astype(np.float32)
    batch["state_hash"] = [GameState.initial().state_hash] * 2
    checked = validate_sample_arrays(batch)

    assert tuple(checked) == SAMPLE_FIELDS
    assert checked["planes"].dtype == np.dtype("float16")
    assert checked["visit_counts"].dtype == np.dtype("uint16")
    assert checked["legal_masks"].dtype == np.dtype("uint8")
    assert checked["values"].dtype == np.dtype("int8")
    assert checked["selected"].dtype == np.dtype("uint16")
    assert checked["to_play"].dtype == np.dtype("uint8")
    assert checked["game_id"].dtype == np.dtype("uint32")
    assert checked["ply"].dtype == np.dtype("uint16")
    assert checked["state_hash"].dtype == STATE_HASH_DTYPE


def test_write_read_and_manifest_digest_are_verified_atomically(tmp_path):
    batch = sample_batch()
    shard = tmp_path / "generation-0003.npz"
    manifest_path = tmp_path / "generation-0003.manifest.json"

    written = write_shard(shard, batch, manifest_for(batch), manifest_path=manifest_path)
    assert shard.exists()
    assert manifest_path.exists()
    assert written["samples"] == 2
    assert written["shard_sha256"] == hashlib.sha256(shard.read_bytes()).hexdigest()

    loaded, loaded_manifest = read_shard_with_manifest(shard, manifest_path)
    for name in SAMPLE_FIELDS:
        np.testing.assert_array_equal(loaded[name], validate_sample_arrays(batch)[name])
    assert loaded_manifest == written
    assert read_manifest(manifest_path) == written
    assert not list(tmp_path.glob("*.tmp"))


def test_read_rejects_wrong_dtype_extra_field_and_tampered_manifest(tmp_path):
    batch = sample_batch()
    shard = tmp_path / "bad.npz"
    manifest_path = tmp_path / "bad.manifest.json"
    write_shard(shard, batch, manifest_for(batch), manifest_path=manifest_path)

    with np.load(shard, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["extra"] = np.zeros(1, dtype=np.uint8)
    np.savez_compressed(shard, **arrays)
    with pytest.raises(SampleValidationError):
        read_shard(shard, manifest_path, verify_manifest=False)

    # Restore a valid shard, then modify only its manifest digest.
    write_shard(shard, batch, manifest_for(batch), manifest_path=manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shard_sha256"] = "b" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ManifestValidationError):
        read_shard(shard, manifest_path)


def test_sample_semantic_validation_rejects_illegal_selected_action():
    batch = sample_batch()
    batch["selected"][0] = 3
    with pytest.raises(SampleValidationError):
        validate_sample_arrays(batch)


def test_manifest_rejects_version_or_termination_mismatch():
    batch = sample_batch()
    manifest = manifest_for(batch)
    manifest["encoding_version"] = "old"
    with pytest.raises(ManifestValidationError):
        make_manifest(
            generation=manifest["generation"],
            checkpoint_sha256=manifest["checkpoint_sha256"],
            mcts=manifest["mcts"],
            seed_range=manifest["seed_range"],
            games=manifest["games"],
            samples=manifest["samples"],
            termination_reasons={"win": 1, "draw": 1},
            shard_sha256=manifest["shard_sha256"],
            encoding_version="old",
        )

    with pytest.raises(ManifestValidationError):
        make_manifest(
            generation=0,
            checkpoint_sha256="a" * 64,
            mcts={"simulations": 1},
            seed_range=(0, 0),
            games=2,
            samples=2,
            termination_reasons={"win": 1},
            shard_sha256="0" * 64,
        )
