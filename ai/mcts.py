"""Local PUCT Monte-Carlo tree search for Quoridor.

The search layer deliberately has no service or network dependency.  A
caller supplies an evaluator that receives the canonical ``(7, 9, 9)``
planes and returns policy *logits* in the canonical 132-action order together
with a value from the current node's ``to_play`` perspective.  This module
maps that policy back to absolute actions before touching :class:`FastState`.

The value convention is important for Quoridor.  A winning move leaves the
winner as ``current_player`` in the fast engine, while an ordinary move
switches ``current_player``.  Backpropagation therefore compares the actual
parent and child ``current_player`` fields instead of assuming that every
edge alternates players.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np
import torch

from .encoding import (
    encode_canonical_planes,
    from_canonical_policy,
    to_canonical_legal_mask,
)
from .fast_engine import FastState
from .spec import ACTION_SPACE_SIZE


_DEFAULT_C_PUCT = 1.5
_DEFAULT_DIRICHLET_ALPHA = 0.3
_DEFAULT_DIRICHLET_EPSILON = 0.25
_DEFAULT_TEMPERATURE = 1.0
_MOVE_ACTION_COUNT = 4


@runtime_checkable
class Evaluator(Protocol):
    """Protocol for a local policy/value evaluator.

    ``canonical_planes`` is either one ``float32`` array of shape
    ``(7, 9, 9)`` or a batch with a leading dimension.  The returned policy
    is interpreted as canonical-order logits with a final dimension of 132;
    the returned value is from the current state's ``to_play`` perspective.
    """

    def evaluate(self, canonical_planes: np.ndarray) -> tuple[Any, Any]:
        ...


# Descriptive aliases make the protocol discoverable under common names.
EvaluatorProtocol = Evaluator
PolicyValueEvaluator = Evaluator


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Normalized evaluator result used by small custom evaluators."""

    policy_logits: Any
    value: Any

    @property
    def policy(self) -> Any:
        """Compatibility alias for callers that call logits ``policy``."""

        return self.policy_logits


class EvaluationError(ValueError):
    """Raised when an evaluator violates the local policy/value contract."""


def _as_numpy(value: Any, *, name: str) -> np.ndarray:
    """Convert NumPy/Torch-compatible output without retaining autograd."""

    if isinstance(value, torch.Tensor):
        # NumPy cannot consume CPU bfloat16 directly on all supported
        # versions, so materialize evaluator outputs in float32 first.
        value = value.detach().float().cpu().numpy()
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"{name} must be a numeric array") from exc
    if array.dtype.kind not in "biufc":
        raise EvaluationError(f"{name} must be numeric")
    return array


class TorchEvaluator:
    """Evaluate a local PyTorch policy/value model on canonical planes.

    The wrapper moves the model to ``device``, switches it to evaluation mode,
    and evaluates under ``torch.no_grad()``.  Mixed precision is opt-in via
    ``autocast=True``; it never introduces a network or API dependency.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device | None = None,
        *,
        autocast: bool = False,
        use_autocast: Optional[bool] = None,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if use_autocast is not None:
            autocast = use_autocast
        if not isinstance(autocast, (bool, np.bool_)):
            raise TypeError("autocast must be a boolean")

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.autocast = bool(autocast)
        self.autocast_dtype = autocast_dtype

    def _autocast_context(self):
        if not self.autocast:
            return nullcontext()
        # CUDA and CPU both have a useful bfloat16 autocast path.  Passing no
        # dtype lets PyTorch select its platform default for other devices.
        kwargs: dict[str, Any] = {"device_type": self.device.type, "enabled": True}
        if self.autocast_dtype is not None:
            kwargs["dtype"] = self.autocast_dtype
        elif self.device.type in {"cpu", "cuda"}:
            kwargs["dtype"] = torch.bfloat16
        try:
            return torch.autocast(**kwargs)
        except (RuntimeError, TypeError):
            # Unsupported accelerator autocast should not make the local
            # evaluator unusable.  The caller explicitly made it optional.
            return nullcontext()

    def evaluate(self, canonical_planes: np.ndarray) -> tuple[np.ndarray, np.ndarray | float]:
        array = _as_numpy(canonical_planes, name="canonical_planes")
        single = array.ndim == 3
        if single:
            array = array[None, ...]
        if array.ndim != 4 or tuple(array.shape[1:]) != (7, 9, 9):
            raise ValueError(
                "canonical_planes must have shape (7, 9, 9) or (batch, 7, 9, 9)"
            )

        tensor = torch.as_tensor(array, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            with self._autocast_context():
                output = self.model(tensor)
        policy_logits, value = _unpack_evaluation(output)
        policy = _as_numpy(policy_logits, name="policy_logits")
        values = _as_numpy(value, name="value")
        if policy.ndim == 1:
            policy = policy[None, ...]
        if policy.ndim != 2 or policy.shape != (array.shape[0], ACTION_SPACE_SIZE):
            raise EvaluationError(
                f"policy_logits must have shape ({array.shape[0]}, {ACTION_SPACE_SIZE})"
            )
        values = values.reshape(-1)
        if values.size != array.shape[0]:
            raise EvaluationError(
                f"value must have {array.shape[0]} entries, got {values.size}"
            )
        if single:
            return policy[0].astype(np.float64, copy=False), float(values[0])
        return policy.astype(np.float64, copy=False), values.astype(np.float64, copy=False)

    __call__ = evaluate


def _unpack_evaluation(output: Any) -> tuple[Any, Any]:
    """Accept the tuple/dataclass/mapping forms useful for local evaluators."""

    if isinstance(output, Evaluation):
        return output.policy_logits, output.value
    if isinstance(output, Mapping):
        policy = output.get("policy_logits", output.get("policy"))
        value = output.get("value")
        if policy is None or value is None:
            raise EvaluationError(
                "mapping evaluator output needs policy_logits/policy and value"
            )
        return policy, value
    if isinstance(output, Sequence) and not isinstance(output, (str, bytes)):
        if len(output) != 2:
            raise EvaluationError("evaluator output must contain policy and value")
        return output[0], output[1]
    raise EvaluationError(
        "evaluator output must be (policy_logits, value), a mapping, or Evaluation"
    )


def _invoke_evaluator(evaluator: Any, canonical_planes: np.ndarray) -> tuple[Any, Any]:
    method = getattr(evaluator, "evaluate", None)
    if method is None:
        if not callable(evaluator):
            raise TypeError("evaluator must provide evaluate() or be callable")
        output = evaluator(canonical_planes)
    else:
        output = method(canonical_planes)
    return _unpack_evaluation(output)


def _normalise_probability_prior(
    canonical_logits: Any,
    canonical_legal_mask: np.ndarray,
) -> np.ndarray:
    """Softmax canonical logits after masking; return a normalized vector."""

    logits = _as_numpy(canonical_logits, name="policy_logits").reshape(-1)
    if logits.size != ACTION_SPACE_SIZE:
        raise EvaluationError(
            f"policy_logits must contain exactly {ACTION_SPACE_SIZE} values"
        )
    mask = np.asarray(canonical_legal_mask, dtype=bool).reshape(-1)
    if mask.size != ACTION_SPACE_SIZE or not bool(mask.any()):
        raise EvaluationError("a non-terminal state must have a legal action")

    legal_logits = logits[mask].astype(np.float64, copy=False)
    if bool(np.isnan(legal_logits).any()) or bool(np.isposinf(legal_logits).any()):
        raise EvaluationError("legal policy logits must not contain NaN or +inf")

    prior = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
    positive_infinity = np.isposinf(legal_logits)
    if bool(positive_infinity.any()):  # Defensive support for explicit one-hot logits.
        prior[mask] = positive_infinity.astype(np.float64)
    elif bool(np.isneginf(legal_logits).all()):
        prior[mask] = 1.0
    else:
        maximum = np.max(legal_logits)
        exponentials = np.exp(np.clip(legal_logits - maximum, -745.0, 0.0))
        total = float(exponentials.sum())
        if not math.isfinite(total) or total <= 0.0:
            prior[mask] = 1.0
        else:
            prior[mask] = exponentials / total
    total = float(prior.sum())
    if not math.isfinite(total) or total <= 0.0:
        prior[mask] = 1.0 / int(mask.sum())
    else:
        prior /= total
    prior[~mask] = 0.0
    return prior


def _coerce_value(value: Any) -> float:
    values = _as_numpy(value, name="value").reshape(-1)
    if values.size != 1:
        raise EvaluationError("a single-state evaluator must return one value")
    result = float(values[0])
    if not math.isfinite(result):
        raise EvaluationError("value must be finite")
    # The model contract is [-1, 1].  Clipping here keeps an imperfect custom
    # evaluator from destabilizing backup while preserving its sign and order.
    return float(np.clip(result, -1.0, 1.0))


def _terminal_value(state: FastState) -> float:
    """Return a terminal value from ``state.current_player``'s perspective."""

    winner = state.winner
    if winner is None:
        return 0.0
    return 1.0 if winner == state.current_player else -1.0


def _state_key(state: FastState) -> tuple[Any, ...]:
    """Build an insertion-order-independent key for path repetition checks."""

    return (
        state.current_player,
        state.player_positions,
        state.horizontal_mask,
        state.vertical_mask,
        state.remaining_walls,
    )


def _validate_action_vector(values: Any, *, name: str, dtype: Any = np.float64) -> np.ndarray:
    array = _as_numpy(values, name=name).reshape(-1)
    if array.size != ACTION_SPACE_SIZE:
        raise ValueError(f"{name} must contain exactly {ACTION_SPACE_SIZE} entries")
    result = array.astype(dtype, copy=False)
    if not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    return result


@dataclass(frozen=True, slots=True)
class MCTSConfig:
    """Configuration for one local PUCT search."""

    simulations: int = 128
    c_puct: float = _DEFAULT_C_PUCT
    dirichlet_alpha: float = _DEFAULT_DIRICHLET_ALPHA
    dirichlet_epsilon: float = _DEFAULT_DIRICHLET_EPSILON
    root_dirichlet_noise: bool = True
    evaluation_mode: bool = False
    temperature: float = _DEFAULT_TEMPERATURE
    seed: Optional[int] = None

    # ``add_root_noise`` is a compatibility spelling accepted by callers;
    # when supplied it wins over ``root_dirichlet_noise``.
    add_root_noise: Optional[bool] = None

    def __post_init__(self) -> None:
        if isinstance(self.simulations, bool) or not isinstance(self.simulations, Integral):
            raise ValueError("simulations must be a non-negative integer")
        if self.simulations < 0:
            raise ValueError("simulations must be a non-negative integer")
        for value, name in (
            (self.c_puct, "c_puct"),
            (self.dirichlet_alpha, "dirichlet_alpha"),
            (self.dirichlet_epsilon, "dirichlet_epsilon"),
            (self.temperature, "temperature"),
        ):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.c_puct < 0:
            raise ValueError("c_puct must be non-negative")
        if self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be positive")
        if not 0 <= self.dirichlet_epsilon <= 1:
            raise ValueError("dirichlet_epsilon must be in [0, 1]")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not isinstance(self.root_dirichlet_noise, (bool, np.bool_)):
            raise ValueError("root_dirichlet_noise must be boolean")
        if not isinstance(self.evaluation_mode, (bool, np.bool_)):
            raise ValueError("evaluation_mode must be boolean")
        if self.add_root_noise is not None and not isinstance(self.add_root_noise, (bool, np.bool_)):
            raise ValueError("add_root_noise must be boolean when supplied")

    @property
    def use_root_noise(self) -> bool:
        requested = self.root_dirichlet_noise if self.add_root_noise is None else bool(self.add_root_noise)
        return bool(requested) and not bool(self.evaluation_mode) and self.dirichlet_epsilon > 0


@dataclass(slots=True)
class MCTSNode:
    """One state in the search tree.

    ``value_sum`` and ``q_value`` are always measured from this node's
    ``state.current_player`` perspective.  The PUCT selector converts a child
    value to the parent perspective when the two ``to_play`` fields differ.
    """

    state: FastState
    parent: Optional["MCTSNode"] = None
    action_from_parent: Optional[int] = None
    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[int, "MCTSNode"] = field(default_factory=dict)
    expanded: bool = False
    initial_value: float = 0.0
    network_priors: Optional[np.ndarray] = None
    repetition_leaf: bool = False

    @property
    def to_play(self) -> int:
        return self.state.current_player

    @property
    def N(self) -> int:  # noqa: N802 - PUCT notation
        return self.visit_count

    @property
    def W(self) -> float:  # noqa: N802 - PUCT notation
        return self.value_sum

    @property
    def Q(self) -> float:  # noqa: N802 - PUCT notation
        return self.q_value

    @property
    def P(self) -> float:  # noqa: N802 - PUCT notation
        return self.prior

    @property
    def q_value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / self.visit_count

    @property
    def is_expanded(self) -> bool:
        return self.expanded

    @property
    def is_terminal(self) -> bool:
        return self.state.is_terminal

    def q_for_parent(self, parent: "MCTSNode") -> float:
        """Return this child Q converted to its parent's value perspective."""

        value = self.q_value
        return value if self.to_play == parent.to_play else -value

    def expand(
        self,
        priors: Optional[Any] = None,
        *,
        legal_actions: Optional[Sequence[int]] = None,
    ) -> tuple[int, ...]:
        """Create children only for actions legal in this node's FastState."""

        if self.expanded:
            return tuple(self.children)
        legal = tuple(
            int(action)
            for action in (
                self.state.legal_action_indices()
                if legal_actions is None
                else legal_actions
            )
        )
        actual_legal = set(int(action) for action in self.state.legal_action_indices())
        if any(action not in actual_legal for action in legal):
            raise ValueError("node expansion received an illegal action")
        if len(set(legal)) != len(legal):
            raise ValueError("node expansion received duplicate actions")

        if priors is None:
            prior_vector = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
            if legal:
                prior_vector[list(legal)] = 1.0 / len(legal)
        elif isinstance(priors, Mapping):
            prior_vector = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
            for action, prior in priors.items():
                action = int(action)
                if action not in actual_legal:
                    raise ValueError("prior mapping contains an illegal action")
                prior_vector[action] = float(prior)
        else:
            prior_vector = _validate_action_vector(priors, name="priors")
        if bool(np.any(prior_vector < 0)):
            raise ValueError("priors must be non-negative")
        prior_vector[~np.isin(np.arange(ACTION_SPACE_SIZE), legal)] = 0.0
        total = float(prior_vector.sum())
        if legal and (not math.isfinite(total) or total <= 0):
            prior_vector[list(legal)] = 1.0 / len(legal)
        elif legal:
            prior_vector /= total

        for action in legal:
            child_state = self.state.apply_action(action)
            self.children[action] = MCTSNode(
                state=child_state,
                parent=self,
                action_from_parent=action,
                prior=float(prior_vector[action]),
            )
        self.network_priors = prior_vector.copy()
        self.expanded = True
        return legal


@dataclass(slots=True)
class SearchResult:
    """Stable result object returned by :meth:`PUCTMCTS.search`."""

    root: MCTSNode
    visit_counts: np.ndarray
    legal_mask: np.ndarray
    priors: np.ndarray
    network_priors: np.ndarray
    root_value: float
    simulations: int
    temperature: float = _DEFAULT_TEMPERATURE

    @property
    def state(self) -> FastState:
        return self.root.state

    @property
    def root_visit_counts(self) -> np.ndarray:
        return self.visit_counts

    @property
    def policy(self) -> np.ndarray:
        """Visit-count policy normalized over legal actions."""

        return visit_policy(self.visit_counts, self.legal_mask, self.priors)

    @property
    def best_action(self) -> int:
        return select_action(
            self.visit_counts,
            self.legal_mask,
            temperature=0.0,
            priors=self.priors,
        )

    def select_action(
        self,
        temperature: Optional[float] = None,
        *,
        rng: Any = None,
    ) -> int:
        return select_action(
            self.visit_counts,
            self.legal_mask,
            temperature=self.temperature if temperature is None else temperature,
            priors=self.priors,
            rng=rng,
        )


def _legal_mask_for(state: FastState) -> np.ndarray:
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
    legal = tuple(int(action) for action in state.legal_action_indices())
    if legal:
        mask[list(legal)] = True
    return mask


def visit_policy(
    visit_counts: Any,
    legal_mask: Any,
    priors: Optional[Any] = None,
) -> np.ndarray:
    """Normalize root visits, falling back to priors when visits are zero."""

    counts = _validate_action_vector(visit_counts, name="visit_counts")
    mask = _as_numpy(legal_mask, name="legal_mask").reshape(-1).astype(bool)
    if mask.size != ACTION_SPACE_SIZE:
        raise ValueError(f"legal_mask must contain exactly {ACTION_SPACE_SIZE} entries")
    result = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
    if not bool(mask.any()):
        return result
    if float(counts[mask].sum()) > 0:
        result[mask] = counts[mask]
    elif priors is not None:
        prior = _validate_action_vector(priors, name="priors")
        result[mask] = np.maximum(prior[mask], 0.0)
    if float(result.sum()) <= 0:
        result[mask] = 1.0
    result /= float(result.sum())
    result[~mask] = 0.0
    return result


def _rng_random(rng: Any) -> float:
    if rng is None:
        return float(np.random.default_rng().random())
    random_method = getattr(rng, "random", None)
    if random_method is None:
        random_method = getattr(rng, "random_sample", None)
    if random_method is None:
        raise TypeError("rng must provide random()")
    value = random_method()
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    value = float(value)
    if not 0 <= value < 1:
        raise ValueError("rng.random() must return a value in [0, 1)")
    return value


def _weighted_choice(actions: Sequence[int], weights: np.ndarray, rng: Any) -> int:
    actions = tuple(int(action) for action in actions)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(actions) != len(weights):
        raise ValueError("actions and weights must have the same length")
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0:
        return actions[0]
    weights = weights / total
    if rng is not None:
        choice = getattr(rng, "choice", None)
        if choice is not None:
            try:
                selected = choice(np.asarray(actions), p=weights)
                return int(selected)
            except (TypeError, ValueError):
                pass
    threshold = _rng_random(rng) * total if rng is not None else _rng_random(None) * total
    cumulative = 0.0
    for action, weight in zip(actions, weights):
        cumulative += float(weight)
        if threshold <= cumulative:
            return action
    return actions[-1]


def select_action(
    visit_counts: Any,
    legal_mask: Any,
    *,
    temperature: float = _DEFAULT_TEMPERATURE,
    priors: Optional[Any] = None,
    rng: Any = None,
) -> int:
    """Select an action from root visits using temperature or argmax.

    ``temperature=0`` is deterministic argmax with lowest-index tie
    breaking.  Positive temperatures sample ``N(a) ** (1 / temperature)``;
    if no root visit exists, the supplied prior is used as the fallback.
    """

    if isinstance(temperature, bool) or not isinstance(temperature, Real):
        raise ValueError("temperature must be a non-negative finite number")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be a non-negative finite number")
    counts = _validate_action_vector(visit_counts, name="visit_counts")
    mask = _as_numpy(legal_mask, name="legal_mask").reshape(-1).astype(bool)
    if mask.size != ACTION_SPACE_SIZE:
        raise ValueError(f"legal_mask must contain exactly {ACTION_SPACE_SIZE} entries")
    actions = tuple(int(action) for action in np.flatnonzero(mask))
    if not actions:
        raise ValueError("cannot select an action from a terminal root")

    if priors is None:
        prior = np.ones(ACTION_SPACE_SIZE, dtype=np.float64)
    else:
        prior = _validate_action_vector(priors, name="priors")
        prior = np.maximum(prior, 0.0)

    if temperature == 0.0:
        scores = counts.copy()
        if float(scores[list(actions)].sum()) <= 0:
            scores = prior
        # np.argmax returns the first item, and actions are sorted by mask.
        return actions[int(np.argmax(scores[list(actions)]))]

    raw_counts = np.maximum(counts[list(actions)], 0.0)
    if float(raw_counts.sum()) > 0:
        # Work in log space for very small temperatures and large counts.
        exponent = 1.0 / temperature
        largest = float(raw_counts.max())
        weights = np.zeros_like(raw_counts)
        if largest > 0:
            weights = np.exp(np.clip(np.log(raw_counts / largest) * exponent, -745.0, 0.0))
    else:
        weights = prior[list(actions)]
    return _weighted_choice(actions, weights, rng)


class PUCTMCTS:
    """A deterministic-seedable PUCT search over immutable ``FastState``."""

    def __init__(
        self,
        evaluator: Evaluator | Any,
        config: Optional[MCTSConfig] = None,
        *,
        simulations: Optional[int] = None,
        c_puct: Optional[float] = None,
        dirichlet_alpha: Optional[float] = None,
        dirichlet_epsilon: Optional[float] = None,
        root_dirichlet_noise: Optional[bool] = None,
        add_root_noise: Optional[bool] = None,
        evaluation_mode: Optional[bool] = None,
        eval_mode: Optional[bool] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        rng: Any = None,
    ) -> None:
        if config is None:
            config = MCTSConfig()
        if not isinstance(config, MCTSConfig):
            raise TypeError("config must be an MCTSConfig")
        if evaluation_mode is not None and eval_mode is not None and bool(evaluation_mode) != bool(eval_mode):
            raise ValueError("evaluation_mode and eval_mode disagree")
        mode = evaluation_mode if evaluation_mode is not None else eval_mode
        values = {
            "simulations": config.simulations if simulations is None else simulations,
            "c_puct": config.c_puct if c_puct is None else c_puct,
            "dirichlet_alpha": config.dirichlet_alpha if dirichlet_alpha is None else dirichlet_alpha,
            "dirichlet_epsilon": config.dirichlet_epsilon if dirichlet_epsilon is None else dirichlet_epsilon,
            "root_dirichlet_noise": config.root_dirichlet_noise if root_dirichlet_noise is None else root_dirichlet_noise,
            "evaluation_mode": config.evaluation_mode if mode is None else mode,
            "temperature": config.temperature if temperature is None else temperature,
            "seed": config.seed if seed is None else seed,
            "add_root_noise": config.add_root_noise if add_root_noise is None else add_root_noise,
        }
        self.config = MCTSConfig(**values)
        if rng is not None and seed is not None:
            raise ValueError("pass either seed or rng, not both")
        if rng is None:
            rng = np.random.default_rng(self.config.seed)
        self.rng = rng
        self.evaluator = evaluator
        self.last_result: Optional[SearchResult] = None

    def _evaluate_node(self, node: MCTSNode) -> float:
        state = node.state
        if state.is_terminal:
            node.initial_value = _terminal_value(state)
            node.expanded = True
            node.network_priors = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
            return node.initial_value

        absolute_legal_mask = _legal_mask_for(state)
        # The reference encoder validates GameState rather than FastState;
        # conversion is intentionally kept at this boundary and never used
        # for hot legality checks.
        planes = encode_canonical_planes(state.to_reference(), dtype=np.float32)
        canonical_mask = np.asarray(
            to_canonical_legal_mask(absolute_legal_mask, state.current_player),
            dtype=bool,
        )
        policy_logits, value = _invoke_evaluator(self.evaluator, planes)
        canonical_prior = _normalise_probability_prior(policy_logits, canonical_mask)
        # ``from_canonical_policy`` is the single action-space transform.  The
        # result is absolute, so every child below can be applied directly to
        # FastState without a second coordinate conversion.
        absolute_prior = np.asarray(
            from_canonical_policy(canonical_prior, state.current_player),
            dtype=np.float64,
        )
        absolute_prior[~absolute_legal_mask] = 0.0
        total = float(absolute_prior.sum())
        if total <= 0 or not math.isfinite(total):
            absolute_prior[absolute_legal_mask] = 1.0 / int(absolute_legal_mask.sum())
        else:
            absolute_prior /= total
        node.initial_value = _coerce_value(value)
        node.expand(absolute_prior)
        return node.initial_value

    def _apply_root_noise(
        self,
        root: MCTSNode,
        *,
        enabled: Optional[bool] = None,
    ) -> None:
        if enabled is None:
            enabled = self.config.use_root_noise
        if not enabled or not root.children:
            return
        epsilon = self.config.dirichlet_epsilon
        actions = tuple(root.children)
        alpha = np.full(len(actions), self.config.dirichlet_alpha, dtype=np.float64)
        noise = np.asarray(self.rng.dirichlet(alpha), dtype=np.float64)
        network_prior = np.asarray(root.network_priors, dtype=np.float64)
        mixed = (1.0 - epsilon) * network_prior[list(actions)] + epsilon * noise
        mixed /= float(mixed.sum())
        for action, prior in zip(actions, mixed):
            root.children[action].prior = float(prior)

    def puct_score(self, parent: MCTSNode, child: MCTSNode) -> float:
        """Return the exact ``Q + c_puct P sqrt(Np)/(1+Nc)`` score."""

        if child.parent is not parent:
            raise ValueError("child is not attached to parent")
        exploration = (
            self.config.c_puct
            * child.prior
            * math.sqrt(max(0, parent.visit_count))
            / (1 + child.visit_count)
        )
        return child.q_for_parent(parent) + exploration

    def select_child(self, parent: MCTSNode) -> tuple[int, MCTSNode]:
        """Select the highest-PUCT legal child, with stable action tie-breaks."""

        if not parent.children:
            raise ValueError("cannot select a child from an unexpanded node")
        action, child = max(
            parent.children.items(),
            key=lambda item: (self.puct_score(parent, item[1]), -int(item[0])),
        )
        return int(action), child

    def _backup(self, path: Sequence[MCTSNode], leaf_value: float) -> None:
        """Back up a leaf value while respecting every actual to_play edge."""

        value = float(leaf_value)
        for index in range(len(path) - 1, -1, -1):
            node = path[index]
            if index < len(path) - 1:
                child = path[index + 1]
                if node.to_play != child.to_play:
                    value = -value
            node.visit_count += 1
            node.value_sum += value

    def _simulate(self, root: MCTSNode) -> None:
        node = root
        path: list[MCTSNode] = [root]
        path_keys = {_state_key(root.state)}

        while True:
            if node.state.is_terminal:
                leaf_value = _terminal_value(node.state)
                break
            if not node.expanded:
                leaf_value = self._evaluate_node(node)
                break
            if not node.children:
                # A non-terminal FastState should always have legal actions;
                # retain a safe draw fallback for a malformed custom state.
                leaf_value = 0.0
                break

            _action, child = self.select_child(node)
            path.append(child)
            child_key = _state_key(child.state)
            if child_key in path_keys:
                child.repetition_leaf = True
                child.initial_value = 0.0
                leaf_value = 0.0
                break
            path_keys.add(child_key)
            node = child

        self._backup(path, leaf_value)

    def search(
        self,
        state: FastState,
        *,
        simulations: Optional[int] = None,
        add_root_noise: Optional[bool] = None,
        root_dirichlet_noise: Optional[bool] = None,
    ) -> SearchResult:
        """Run PUCT from ``state`` and return absolute-action root statistics."""

        if not isinstance(state, FastState):
            raise TypeError("PUCTMCTS.search requires an ai.fast_engine.FastState")
        if add_root_noise is not None and root_dirichlet_noise is not None and bool(add_root_noise) != bool(root_dirichlet_noise):
            raise ValueError("add_root_noise and root_dirichlet_noise disagree")
        noise_override = add_root_noise if add_root_noise is not None else root_dirichlet_noise
        count = self.config.simulations if simulations is None else simulations
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError("simulations must be a non-negative integer")

        root = MCTSNode(state=state)
        root_value = self._evaluate_node(root)
        if noise_override is None:
            noise_enabled = self.config.use_root_noise
        else:
            noise_enabled = bool(noise_override) and not self.config.evaluation_mode and self.config.dirichlet_epsilon > 0
        self._apply_root_noise(root, enabled=noise_enabled)

        if not state.is_terminal:
            for _ in range(int(count)):
                self._simulate(root)

        visit_counts = np.zeros(ACTION_SPACE_SIZE, dtype=np.int64)
        priors = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
        network_priors = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
        legal_mask = _legal_mask_for(state)
        if root.children:
            for action, child in root.children.items():
                visit_counts[action] = child.visit_count
                priors[action] = child.prior
            if root.network_priors is not None:
                network_priors[:] = root.network_priors
        result = SearchResult(
            root=root,
            visit_counts=visit_counts,
            legal_mask=legal_mask,
            priors=priors,
            network_priors=network_priors,
            root_value=root.q_value if root.visit_count else root_value,
            simulations=int(root.visit_count),
            temperature=self.config.temperature,
        )
        self.last_result = result
        return result

    run = search


# Common names used by self-play callers.
MCTS = PUCTMCTS
MCTSNode = MCTSNode
MCTSResult = SearchResult


def search(
    state: FastState,
    evaluator: Evaluator | Any,
    *,
    config: Optional[MCTSConfig] = None,
    **kwargs: Any,
) -> SearchResult:
    """Functional convenience wrapper around :class:`PUCTMCTS`."""

    return PUCTMCTS(evaluator, config=config, **kwargs).search(state)


__all__ = [
    "Evaluation",
    "EvaluationError",
    "Evaluator",
    "EvaluatorProtocol",
    "MCTS",
    "MCTSConfig",
    "MCTSNode",
    "MCTSResult",
    "POLICY_VALUE_EVALUATOR",
    "PUCTMCTS",
    "PolicyValueEvaluator",
    "SearchResult",
    "TorchEvaluator",
    "puct_search",
    "search",
    "select_action",
    "visit_policy",
]


# Backward-friendly aliases are defined after ``__all__`` so they remain
# obvious in tracebacks and documentation without duplicating implementation.
POLICY_VALUE_EVALUATOR = Evaluator
puct_search = search
