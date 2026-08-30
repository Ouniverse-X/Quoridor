"""Tests for the versioned, resumable local checkpoint contract."""

import hashlib
import random

import numpy as np
import pytest
import torch

from ai.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointVersionError,
    capture_rng_state,
    checkpoint_sha256,
    dataset_manifest_hash,
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
)
from ai.model import PolicyValueNet
from ai.spec import (
    ACTION_SPACE_SIZE,
    ACTION_SPACE_VERSION,
    ENCODING_VERSION,
    RULESET_VERSION,
    SAMPLE_SCHEMA_VERSION,
)


class _TestScaler:
    """Small stateful stand-in that exercises scaler save/restore on CPU."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)

    def state_dict(self) -> dict[str, float]:
        return {"scale": self.scale}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.scale = float(state["scale"])


def _trained_objects() -> tuple[PolicyValueNet, torch.optim.Optimizer, object, _TestScaler]:
    model = PolicyValueNet(channels=8, num_blocks=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    scaler = _TestScaler(32.0)

    model.train()
    planes = torch.randn(2, 7, 9, 9)
    policy_logits, value = model(planes)
    target = torch.zeros(2, ACTION_SPACE_SIZE)
    target[0, 0] = 1
    target[1, 4] = 1
    loss = (
        -torch.log_softmax(policy_logits, dim=1).gather(1, target.argmax(1, keepdim=True)).mean()
        + value.square().mean()
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    scheduler.step()
    return model, optimizer, scheduler, scaler


def test_save_load_restores_model_training_state_and_rng(tmp_path) -> None:
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    model, optimizer, scheduler, scaler = _trained_objects()
    model.eval()
    probe = torch.randn(2, 7, 9, 9)
    expected_policy, expected_value = model(probe)

    manifest = {"generation": 3, "shards": ["g0003-0000.npz"]}
    data_hash = hashlib.sha256(b"g0003-0000.npz").hexdigest()
    path = tmp_path / "candidate.pt"
    payload = save_checkpoint(
        path,
        model,
        optimizer,
        scheduler,
        scaler,
        generation=3,
        parent="best-g0002",
        identity="candidate",
        global_step=123,
        epoch=7,
        dataset_manifest=manifest,
        dataset_hash=data_hash,
        metrics={"loss": 0.25},
    )

    assert path.is_file()
    assert checkpoint_sha256(path)
    assert payload["checkpoint_format_version"] == CHECKPOINT_FORMAT_VERSION
    assert payload["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert payload["generation"] == 3
    assert payload["parent"] == "best-g0002"
    assert payload["identity"] == payload["role"] == "candidate"
    assert payload["global_step"] == 123
    assert payload["dataset_manifest"] == manifest
    assert payload["dataset_manifest_hash"] == dataset_manifest_hash(manifest)
    assert payload["dataset_hash"] == data_hash
    assert payload["ruleset_version"] == RULESET_VERSION
    assert payload["action_space_version"] == ACTION_SPACE_VERSION
    assert payload["action_space_size"] == ACTION_SPACE_SIZE
    assert payload["encoding_version"] == ENCODING_VERSION
    assert payload["schema_version"] == SAMPLE_SCHEMA_VERSION

    # Advance every RNG stream, then prove load rewinds them to the state at
    # the save boundary.  The checkpoint save itself must not consume RNG.
    expected_random = random.random()
    expected_numpy = np.random.rand()
    expected_torch = torch.rand(3)
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    restored_model = PolicyValueNet(channels=8, num_blocks=1)
    restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=1e-3)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(
        restored_optimizer, step_size=2, gamma=0.5
    )
    restored_scaler = _TestScaler(1.0)
    loaded = load_checkpoint(
        path,
        restored_model,
        restored_optimizer,
        restored_scheduler,
        restored_scaler,
        map_location="cpu",
    )
    restored_model.eval()
    actual_policy, actual_value = restored_model(probe)
    assert torch.equal(expected_policy, actual_policy)
    assert torch.equal(expected_value, actual_value)
    assert loaded["global_step"] == 123
    assert restored_scheduler.last_epoch == scheduler.last_epoch
    assert restored_scaler.scale == scaler.scale
    assert restored_optimizer.state_dict()["state"]
    assert random.random() == expected_random
    assert np.random.rand() == expected_numpy
    assert torch.equal(torch.rand(3), expected_torch)


def test_checkpoint_can_construct_model_and_is_atomic(tmp_path) -> None:
    model = PolicyValueNet(channels=4, num_blocks=0)
    path = tmp_path / "nested" / "best.pt"
    save_checkpoint(path, model, identity="best", generation=0)
    restored, payload = load_model_from_checkpoint(path)

    assert restored.get_config() == model.get_config()
    assert payload["identity"] == "best"
    assert not list(path.parent.glob("*.tmp"))


def test_checkpoint_rejects_contract_or_architecture_mismatch(tmp_path) -> None:
    model = PolicyValueNet(channels=4, num_blocks=0)
    path = tmp_path / "candidate.pt"
    save_checkpoint(path, model)

    payload = torch.load(path, map_location="cpu")
    payload["encoding_version"] = "old-encoding"
    torch.save(payload, path)
    with pytest.raises(CheckpointVersionError):
        load_checkpoint(path, PolicyValueNet(channels=4, num_blocks=0))

    # Rewrite a valid checkpoint and then verify the architecture guard.
    save_checkpoint(path, model)
    with pytest.raises(CheckpointVersionError, match="architecture"):
        load_checkpoint(path, PolicyValueNet(channels=5, num_blocks=0))


def test_rng_capture_is_restorable_without_network() -> None:
    random.seed(4)
    np.random.seed(4)
    torch.manual_seed(4)
    captured = capture_rng_state()
    expected = (random.random(), float(np.random.rand()), torch.rand(2))

    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    from ai.checkpoint import restore_rng_state

    restore_rng_state(captured)
    actual = (random.random(), float(np.random.rand()), torch.rand(2))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
