"""Local Quoridor policy/value network and training losses.

The model is deliberately independent from the game UI and from any model
service.  It consumes the frozen ``qdr-state-v2-canonical`` representation
and emits the frozen action order from :mod:`ai.spec`:

``M:U, M:R, M:D, M:L, H:0:0 ... H:7:7, V:0:0 ... V:7:7``.

The policy head is spatial for walls: it produces two 8x8 planes, one for
horizontal walls and one for vertical walls.  The ninth row/column of the
9x9 feature map is intentionally not an action slot.  Training targets are
the root visit counts produced by local MCTS.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral, Real
from typing import Any, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:  # Support both package imports and direct execution by older helpers.
    from .spec import (
        ACTION_SPACE_SIZE,
        ACTION_SPACE_VERSION,
        ALL_ACTIONS,
        BOARD_SIZE,
        ENCODING_VERSION,
        RULESET_VERSION,
        SAMPLE_SCHEMA_VERSION,
    )
except ImportError:  # pragma: no cover - direct-script compatibility.
    from spec import (  # type: ignore
        ACTION_SPACE_SIZE,
        ACTION_SPACE_VERSION,
        ALL_ACTIONS,
        BOARD_SIZE,
        ENCODING_VERSION,
        RULESET_VERSION,
        SAMPLE_SCHEMA_VERSION,
    )


INPUT_CHANNELS = 7
ACTION_SPACE = ACTION_SPACE_SIZE
WALL_GRID_SIZE = BOARD_SIZE - 1
MOVE_ACTION_COUNT = 4
WALL_ACTION_COUNT = 2 * WALL_GRID_SIZE * WALL_GRID_SIZE
MODEL_ARCHITECTURE_VERSION = "qdr-policy-value-v2"

if ACTION_SPACE != MOVE_ACTION_COUNT + WALL_ACTION_COUNT:  # pragma: no cover
    raise RuntimeError("the model policy layout must contain exactly 132 actions")


class ResidualBlock(nn.Module):
    """A compact residual block that preserves the 9x9 spatial lattice."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class _PolicyHead(nn.Module):
    """Produce the fixed move-plus-spatial-wall policy vector."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        # Four global movement logits.  Movement actions are first in the
        # frozen vocabulary, so this branch is concatenated first below.
        self.move_head = nn.Sequential(
            nn.Conv2d(channels, MOVE_ACTION_COUNT, kernel_size=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
        )
        # Channel 0 is H and channel 1 is V.  The first 8 rows and columns
        # are precisely the wall-anchor grid; flattening is row-major.
        self.wall_head = nn.Conv2d(channels, 2, kernel_size=1)

    def forward(self, features: Tensor) -> Tensor:
        move_logits = self.move_head(features)
        wall_logits = self.wall_head(features)[..., :WALL_GRID_SIZE, :WALL_GRID_SIZE]
        wall_logits = wall_logits.flatten(start_dim=1)
        result = torch.cat((move_logits, wall_logits), dim=1)
        if result.shape[1] != ACTION_SPACE:  # pragma: no cover - import guard.
            raise RuntimeError("policy head produced an invalid action dimension")
        return result


class PolicyValueNet(nn.Module):
    """Residual policy/value network for canonical Quoridor positions.

    The default network is 96 channels wide with 8 residual blocks.  Tests,
    CPU smoke runs, and small experiments may reduce ``channels`` and
    ``num_blocks`` without changing the input, action space, or policy order.
    ``value`` is from the current player-to-move's perspective because the
    input is already canonicalized to that player's orientation.
    """

    def __init__(
        self,
        in_channels: int = INPUT_CHANNELS,
        action_space: int = ACTION_SPACE,
        channels: int = 96,
        num_blocks: int = 8,
        input_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        if input_channels is not None:
            if in_channels != INPUT_CHANNELS and in_channels != input_channels:
                raise ValueError("in_channels and input_channels disagree")
            in_channels = input_channels

        if isinstance(in_channels, bool) or not isinstance(in_channels, Integral):
            raise ValueError("in_channels must be an integer")
        if int(in_channels) != INPUT_CHANNELS:
            raise ValueError(
                f"the frozen canonical input requires exactly {INPUT_CHANNELS} channels"
            )
        if isinstance(action_space, bool) or not isinstance(action_space, Integral):
            raise ValueError("action_space must be an integer")
        if int(action_space) != ACTION_SPACE:
            raise ValueError(
                f"the frozen Quoridor policy requires exactly {ACTION_SPACE} actions"
            )
        if isinstance(channels, bool) or not isinstance(channels, Integral) or channels <= 0:
            raise ValueError("channels must be a positive integer")
        if isinstance(num_blocks, bool) or not isinstance(num_blocks, Integral) or num_blocks < 0:
            raise ValueError("num_blocks must be a non-negative integer")

        self.in_channels = int(in_channels)
        self.input_channels = self.in_channels
        self.action_space = int(action_space)
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            *(ResidualBlock(self.channels) for _ in range(self.num_blocks))
        )
        self.policy_head = _PolicyHead(self.channels)
        self.value_head = nn.Sequential(
            nn.Conv2d(self.channels, 1, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(1),
            nn.Linear(BOARD_SIZE * BOARD_SIZE, self.channels),
            nn.ReLU(inplace=True),
            nn.Linear(self.channels, 1),
            nn.Tanh(),
        )
        self._initialize_weights()

    @property
    def move_head(self) -> nn.Module:
        """Expose the four-logit movement branch for inspection/export."""

        return self.policy_head.move_head

    @property
    def wall_head(self) -> nn.Module:
        """Expose the two-plane wall branch for inspection/export."""

        return self.policy_head.wall_head

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def get_config(self) -> dict[str, Any]:
        """Return the architecture configuration persisted in checkpoints."""

        return {
            "architecture_version": MODEL_ARCHITECTURE_VERSION,
            "board_size": BOARD_SIZE,
            "input_channels": self.in_channels,
            "action_space": self.action_space,
            "channels": self.channels,
            "num_blocks": self.num_blocks,
            "policy_layout": {
                "moves": MOVE_ACTION_COUNT,
                "horizontal_walls": WALL_GRID_SIZE * WALL_GRID_SIZE,
                "vertical_walls": WALL_GRID_SIZE * WALL_GRID_SIZE,
                "order": list(ALL_ACTIONS),
            },
        }

    @property
    def model_config(self) -> dict[str, Any]:
        """Copy-returning alias used by checkpoint code."""

        return self.get_config()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "PolicyValueNet":
        """Construct a network from a checkpoint's architecture config."""

        if not isinstance(config, Mapping):
            raise ValueError("model config must be a mapping")
        return cls(
            in_channels=config.get("input_channels", INPUT_CHANNELS),
            action_space=config.get("action_space", ACTION_SPACE),
            channels=config.get("channels", 96),
            num_blocks=config.get("num_blocks", 8),
        )

    # Descriptive aliases for callers that use either spelling.
    architecture_config = get_config
    get_architecture_config = get_config

    @property
    def config(self) -> dict[str, Any]:
        """Property alias for callers that inspect ``model.config``."""

        return self.get_config()

    def forward(self, planes: Tensor) -> tuple[Tensor, Tensor]:
        if planes.ndim == 3:
            planes = planes.unsqueeze(0)
        expected = (self.in_channels, BOARD_SIZE, BOARD_SIZE)
        if planes.ndim != 4 or tuple(planes.shape[1:]) != expected:
            raise ValueError(
                f"planes must have shape [batch, {expected[0]}, {expected[1]}, {expected[2]}] "
                f"or [{expected[0]}, {expected[1]}, {expected[2]}], got {tuple(planes.shape)}"
            )
        if not planes.is_floating_point():
            planes = planes.float()
        elif planes.dtype == torch.float64:
            # Double input does not improve this small model and would make
            # it incompatible with the float32 parameters under normal use.
            planes = planes.float()

        features = self.trunk(self.stem(planes))
        policy_logits = self.policy_head(features)
        value = self.value_head(features)
        return policy_logits, value


# A descriptive alias is convenient for callers that prefer the project name.
QuoridorPolicyValueNet = PolicyValueNet


def _normalise_logits(policy_logits: Tensor) -> Tensor:
    if not isinstance(policy_logits, Tensor):
        policy_logits = torch.as_tensor(policy_logits)
    if policy_logits.ndim == 1:
        policy_logits = policy_logits.unsqueeze(0)
    if policy_logits.ndim != 2 or policy_logits.shape[1] != ACTION_SPACE:
        raise ValueError(
            f"policy_logits must have shape [batch, {ACTION_SPACE}], got "
            f"{tuple(policy_logits.shape)}"
        )
    if not policy_logits.is_floating_point():
        policy_logits = policy_logits.float()
    if not bool(torch.isfinite(policy_logits).all()):
        raise ValueError("policy_logits must contain only finite values")
    return policy_logits


def _normalise_legal_mask(
    legal_mask: Optional[Any], *, batch_size: int, device: torch.device
) -> Tensor:
    if legal_mask is None:
        result = torch.ones((batch_size, ACTION_SPACE), dtype=torch.bool, device=device)
    else:
        try:
            result = torch.as_tensor(legal_mask, device=device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("legal_mask must be a numeric or boolean tensor") from exc
        if result.ndim == 1:
            result = result.unsqueeze(0)
        if tuple(result.shape) != (batch_size, ACTION_SPACE):
            raise ValueError(
                f"legal_mask must have shape {(batch_size, ACTION_SPACE)}, "
                f"got {tuple(result.shape)}"
            )
        if result.dtype == torch.bool:
            pass
        elif result.is_floating_point():
            if not bool(torch.isfinite(result).all()) or not bool(
                ((result == 0) | (result == 1)).all()
            ):
                raise ValueError("legal_mask entries must be finite 0/1 values")
            result = result.bool()
        else:
            if not bool(((result == 0) | (result == 1)).all()):
                raise ValueError("legal_mask entries must be 0/1 values")
            result = result.bool()
    if bool(torch.any(result.sum(dim=1) == 0)):
        raise ValueError("each sample must have at least one legal action")
    return result


def mask_policy_logits(policy_logits: Tensor, legal_mask: Optional[Any] = None) -> Tensor:
    """Set illegal policy logits to the lowest finite value for their dtype."""

    logits = _normalise_logits(policy_logits)
    mask = _normalise_legal_mask(
        legal_mask, batch_size=int(logits.shape[0]), device=logits.device
    )
    return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


def _prepare_policy_target(
    policy_logits: Tensor,
    visit_counts: Any,
    legal_mask: Optional[Any],
) -> tuple[Tensor, Tensor, Tensor]:
    """Validate and normalize one batch of MCTS visit-count targets."""

    logits = _normalise_logits(policy_logits)
    mask = _normalise_legal_mask(
        legal_mask, batch_size=int(logits.shape[0]), device=logits.device
    )

    try:
        target = torch.as_tensor(visit_counts, device=logits.device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("visit_counts must be a numeric tensor") from exc
    if target.ndim == 1:
        target = target.unsqueeze(0)
    if tuple(target.shape) != tuple(logits.shape):
        raise ValueError(
            f"visit_counts must have shape {tuple(logits.shape)}, got {tuple(target.shape)}"
        )
    target = target.float()
    if not bool(torch.isfinite(target).all()):
        raise ValueError("visit_counts must be finite")
    if bool(torch.any(target < 0)):
        raise ValueError("visit_counts cannot contain negative values")
    illegal_mass = target.masked_select(~mask)
    if illegal_mass.numel() and bool(torch.any(illegal_mass != 0)):
        raise ValueError("visit_counts contains mass on an illegal action")
    totals = target.sum(dim=1)
    if bool(torch.any(totals <= 0)):
        raise ValueError("each visit_counts row must have positive total mass")
    return logits, mask, target / totals.unsqueeze(1)


def masked_policy_cross_entropy(
    policy_logits: Tensor,
    visit_counts: Any,
    legal_mask: Optional[Any] = None,
) -> Tensor:
    """Compute legal-masked cross-entropy against MCTS visit counts."""

    logits, _mask, target = _prepare_policy_target(
        policy_logits, visit_counts, legal_mask
    )
    # Compute in float32 even under CUDA BF16 autocast.  Autocast still tracks
    # the operation and gradients flow back to the original logits.
    masked_logits = mask_policy_logits(logits, legal_mask)
    log_probs = F.log_softmax(masked_logits.float(), dim=1)
    return -(target.to(dtype=log_probs.dtype) * log_probs).sum(dim=1).mean()


def soft_policy_cross_entropy(
    policy_logits: Tensor,
    visit_counts: Any,
    legal_mask: Optional[Any] = None,
) -> Tensor:
    """Cross-entropy between masked policy logits and MCTS visit counts."""

    return masked_policy_cross_entropy(policy_logits, visit_counts, legal_mask)


# Explicit naming aliases are useful to search/MCTS callers and keep the
# contract discoverable without duplicating implementation.
masked_soft_policy_cross_entropy = soft_policy_cross_entropy
visit_policy_cross_entropy = soft_policy_cross_entropy


def _value_loss(
    value_prediction: Tensor,
    target_value: Any,
    *,
    batch_size: int,
    device: torch.device,
) -> Tensor:
    value_prediction = torch.as_tensor(value_prediction, device=device).reshape(-1)
    target_value = torch.as_tensor(target_value, device=device).reshape(-1)
    if value_prediction.numel() != batch_size:
        raise ValueError(
            f"value_prediction has {value_prediction.numel()} entries but logits have "
            f"batch size {batch_size}"
        )
    if target_value.numel() != batch_size:
        raise ValueError(
            f"target_value has {target_value.numel()} entries but logits have batch size "
            f"{batch_size}"
        )
    if not target_value.is_floating_point():
        target_value = target_value.float()
    else:
        target_value = target_value.float()
    if not bool(torch.isfinite(target_value).all()):
        raise ValueError("target_value must be finite")
    if bool(torch.any(target_value < -1.0)) or bool(torch.any(target_value > 1.0)):
        raise ValueError("target_value must be in [-1, 1]")
    # MSE in float32 is supported on both CPU and CUDA, including when the
    # caller's forward pass is inside a BF16 autocast context.
    return F.mse_loss(value_prediction.float(), target_value)


def policy_value_loss_components(
    policy_logits: Tensor,
    value_prediction: Tensor,
    visit_counts: Any,
    target_value: Optional[Any] = None,
    legal_mask: Optional[Any] = None,
    value_loss_weight: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(total, policy_loss, value_loss)`` for one training batch.

    ``visit_counts`` is normalized over legal actions, implementing the
    standard soft cross-entropy ``-sum(pi * log p)``.
    """

    if isinstance(value_loss_weight, bool) or not isinstance(value_loss_weight, Real):
        raise ValueError("value_loss_weight must be a finite non-negative number")
    if not math.isfinite(float(value_loss_weight)) or value_loss_weight < 0:
        raise ValueError("value_loss_weight must be a finite non-negative number")
    if target_value is None:
        raise ValueError("target_value is required")

    # The helper performs all policy shape and target validation.  Reuse the
    # public CE entry point so hard and soft targets cannot drift apart.
    policy_loss = masked_policy_cross_entropy(
        policy_logits,
        visit_counts,
        legal_mask,
    )
    logits = _normalise_logits(policy_logits)
    value_loss = _value_loss(
        value_prediction,
        target_value,
        batch_size=int(logits.shape[0]),
        device=logits.device,
    )
    total = policy_loss + float(value_loss_weight) * value_loss
    return total, policy_loss, value_loss


def policy_value_loss(
    policy_logits: Tensor,
    value_prediction: Tensor,
    visit_counts: Any,
    target_value: Optional[Any] = None,
    legal_mask: Optional[Any] = None,
    value_loss_weight: float = 1.0,
) -> Tensor:
    """Return masked policy loss plus weighted value MSE."""

    return policy_value_loss_components(
        policy_logits,
        value_prediction,
        visit_counts=visit_counts,
        target_value=target_value,
        legal_mask=legal_mask,
        value_loss_weight=value_loss_weight,
    )[0]


__all__ = [
    "ACTION_SPACE",
    "ACTION_SPACE_SIZE",
    "ACTION_SPACE_VERSION",
    "BOARD_SIZE",
    "ENCODING_VERSION",
    "INPUT_CHANNELS",
    "MODEL_ARCHITECTURE_VERSION",
    "MOVE_ACTION_COUNT",
    "PolicyValueNet",
    "QuoridorPolicyValueNet",
    "ResidualBlock",
    "RULESET_VERSION",
    "SAMPLE_SCHEMA_VERSION",
    "WALL_ACTION_COUNT",
    "WALL_GRID_SIZE",
    "mask_policy_logits",
    "masked_policy_cross_entropy",
    "masked_soft_policy_cross_entropy",
    "policy_value_loss",
    "policy_value_loss_components",
    "soft_policy_cross_entropy",
    "visit_policy_cross_entropy",
]
