import pytest
import torch

from ai.model import (
    ACTION_SPACE,
    MODEL_ARCHITECTURE_VERSION,
    PolicyValueNet,
    policy_value_loss_components,
    soft_policy_cross_entropy,
)


def test_policy_value_forward_shapes() -> None:
    model = PolicyValueNet(channels=16, num_blocks=2)
    policy_logits, value = model(torch.randn(3, 7, 9, 9))

    assert policy_logits.shape == (3, 132)
    assert value.shape == (3, 1)
    assert torch.all(value >= -1.0)
    assert torch.all(value <= 1.0)


def test_default_architecture_and_frozen_policy_layout() -> None:
    model = PolicyValueNet()
    config = model.get_config()

    assert config["architecture_version"] == MODEL_ARCHITECTURE_VERSION
    assert config["channels"] == 96
    assert config["num_blocks"] == 8
    assert config["input_channels"] == 7
    assert config["action_space"] == ACTION_SPACE == 132
    assert config["policy_layout"]["moves"] == 4
    assert config["policy_layout"]["horizontal_walls"] == 64
    assert config["policy_layout"]["vertical_walls"] == 64
    assert config["policy_layout"]["order"][:4] == ["M:U", "M:R", "M:D", "M:L"]
    assert config["policy_layout"]["order"][4] == "H:0:0"
    assert config["policy_layout"]["order"][67] == "H:7:7"
    assert config["policy_layout"]["order"][68] == "V:0:0"
    assert config["policy_layout"]["order"][-1] == "V:7:7"
    assert model.config == config


def test_mcts_visit_counts_use_masked_soft_cross_entropy() -> None:
    logits = torch.zeros(2, ACTION_SPACE, requires_grad=True)
    visits = torch.zeros(2, ACTION_SPACE)
    visits[0, 0] = 1
    visits[0, 1] = 3
    visits[1, 4] = 2
    visits[1, 5] = 2
    legal_mask = torch.ones(2, ACTION_SPACE, dtype=torch.bool)
    legal_mask[:, 2] = False
    legal_mask[:, 6] = False

    loss = soft_policy_cross_entropy(logits, visits, legal_mask)
    expected = torch.log(torch.tensor(float(ACTION_SPACE - 2)))
    assert torch.allclose(loss, expected, atol=1e-6)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_soft_policy_target_rejects_illegal_or_empty_visit_mass() -> None:
    logits = torch.zeros(1, ACTION_SPACE)
    visits = torch.zeros(1, ACTION_SPACE)
    legal_mask = torch.ones(1, ACTION_SPACE, dtype=torch.bool)
    legal_mask[0, 7] = False

    visits[0, 7] = 1
    with pytest.raises(ValueError, match="illegal action"):
        soft_policy_cross_entropy(logits, visits, legal_mask)

    visits.zero_()
    with pytest.raises(ValueError, match="positive total mass"):
        soft_policy_cross_entropy(logits, visits, legal_mask)


def test_policy_value_backward_with_legal_mask() -> None:
    model = PolicyValueNet(channels=16, num_blocks=1)
    planes = torch.randn(2, 7, 9, 9)
    visits = torch.zeros(2, 132)
    visits[0, 3] = 4
    visits[1, 11] = 4
    values = torch.tensor([1.0, -0.5], dtype=torch.float32)
    legal_mask = torch.ones(2, 132, dtype=torch.bool)
    legal_mask[0, 5] = False
    legal_mask[1, 7] = False

    policy_logits, predictions = model(planes)
    loss, policy_loss, value_loss = policy_value_loss_components(
        policy_logits,
        predictions,
        visits,
        values,
        legal_mask=legal_mask,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(policy_loss)
    assert torch.isfinite(value_loss)
    assert any(parameter.grad is not None for parameter in model.parameters())
