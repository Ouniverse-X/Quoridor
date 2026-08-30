"""Fast, deterministic tests for the local Quoridor PUCT search."""

from __future__ import annotations

import numpy as np
import pytest

from ai.encoding import from_canonical_action_index
from ai.fast_engine import FastState
from ai.mcts import (
    MCTSNode,
    PUCTMCTS,
    TorchEvaluator,
    select_action,
)
from ai.model import PolicyValueNet


class FixedEvaluator:
    """Small evaluator that records the canonical tensors it receives."""

    def __init__(self, *, high_action: int | None = None, value: float = 0.0):
        self.high_action = high_action
        self.value = value
        self.planes: list[np.ndarray] = []

    def evaluate(self, canonical_planes: np.ndarray):
        planes = np.asarray(canonical_planes)
        assert planes.shape == (7, 9, 9)
        self.planes.append(planes.copy())
        logits = np.zeros(132, dtype=np.float64)
        if self.high_action is not None:
            logits[self.high_action] = 8.0
        return logits, self.value


def test_puct_expands_only_fast_state_legal_actions_and_masks_priors():
    evaluator = FixedEvaluator()
    state = FastState.initial()
    result = PUCTMCTS(
        evaluator,
        simulations=12,
        root_dirichlet_noise=False,
        seed=7,
    ).search(state)

    legal = set(state.legal_action_indices())
    assert set(result.root.children) == legal
    assert result.legal_mask.shape == (132,)
    assert result.legal_mask.sum() == len(legal) == 131
    assert result.visit_counts.shape == (132,)
    assert int(result.visit_counts.sum()) == 12
    assert result.root.visit_count == 12
    assert np.all(result.visit_counts[~result.legal_mask] == 0)
    assert np.all(result.priors[~result.legal_mask] == 0)
    assert np.isclose(result.priors.sum(), 1.0)


def test_one_step_winning_move_is_seen_as_positive_terminal_value():
    state = FastState(
        current_player=1,
        player_positions=((4, 1), (0, 7)),
        remaining_walls=(10, 10),
    )
    evaluator = FixedEvaluator()
    result = PUCTMCTS(
        evaluator,
        simulations=1,
        root_dirichlet_noise=False,
    ).search(state)

    winning_child = result.root.children[0]  # M:U reaches row 0 immediately.
    assert winning_child.state.is_terminal
    assert winning_child.state.winner == 1
    assert winning_child.visit_count == 1
    assert winning_child.q_value == pytest.approx(1.0)
    assert result.root.q_value == pytest.approx(1.0)
    # The terminal child is adjudicated by the engine, not re-evaluated.
    assert len(evaluator.planes) == 1


def test_value_is_flipped_only_when_parent_and_child_to_play_differ():
    evaluator = FixedEvaluator(value=1.0)
    result = PUCTMCTS(
        evaluator,
        simulations=1,
        root_dirichlet_noise=False,
    ).search(FastState.initial())

    child = result.root.children[0]
    assert child.state.current_player == 2
    assert child.q_value == pytest.approx(1.0)
    assert result.root.q_value == pytest.approx(-1.0)

    terminal_for_other_player = FastState(
        current_player=2,
        player_positions=((4, 0), (0, 7)),
        remaining_walls=(10, 10),
    )
    terminal_result = PUCTMCTS(
        FixedEvaluator(value=1.0),
        simulations=8,
        root_dirichlet_noise=False,
    ).search(terminal_for_other_player)
    assert terminal_result.root_value == pytest.approx(-1.0)
    assert terminal_result.root.visit_count == 0


def test_p2_canonical_policy_is_mapped_back_to_absolute_action():
    state = FastState(
        current_player=2,
        player_positions=((4, 8), (4, 1)),
        remaining_walls=(10, 10),
    )
    canonical_action = 2  # M:D in canonical coordinates.
    absolute_action = from_canonical_action_index(canonical_action, 2)
    assert absolute_action == 0  # P2's canonical 180-degree rotation maps D -> U.

    evaluator = FixedEvaluator(high_action=canonical_action)
    result = PUCTMCTS(
        evaluator,
        simulations=4,
        root_dirichlet_noise=False,
    ).search(state)

    assert evaluator.planes
    # P2's own pawn at absolute y=1 appears at canonical y=7.
    assert evaluator.planes[0][0, 7, 4] == 1
    assert result.network_priors[absolute_action] == pytest.approx(
        result.network_priors[result.network_priors.argmax()]
    )
    assert result.root.children[absolute_action].prior > result.root.children[1].prior
    assert absolute_action in result.root.children


def test_root_noise_is_seeded_and_evaluation_mode_disables_it():
    first = PUCTMCTS(FixedEvaluator(), simulations=10, seed=91).search(FastState.initial())
    second = PUCTMCTS(FixedEvaluator(), simulations=10, seed=91).search(FastState.initial())
    np.testing.assert_array_equal(first.visit_counts, second.visit_counts)
    np.testing.assert_allclose(first.priors, second.priors)

    evaluation = PUCTMCTS(
        FixedEvaluator(),
        simulations=0,
        seed=91,
        evaluation_mode=True,
    ).search(FastState.initial())
    np.testing.assert_allclose(evaluation.priors, evaluation.network_priors)


def test_repeat_on_current_search_path_returns_draw_value_without_looping():
    root = MCTSNode(FastState.initial())

    def preferred(node: MCTSNode, action: int) -> MCTSNode:
        priors = np.zeros(132, dtype=np.float64)
        priors[action] = 1.0
        node.visit_count = 1
        node.expand(priors)
        return node.children[action]

    p2_after_first = preferred(root, 0)  # P1 U
    p1_after_second = preferred(p2_after_first, 2)  # P2 D
    p2_after_third = preferred(p1_after_second, 2)  # P1 D
    repeated_root = preferred(p2_after_third, 0)  # P2 U -> initial state
    assert repeated_root.state == root.state

    mcts = PUCTMCTS(FixedEvaluator(), simulations=0, root_dirichlet_noise=False)
    mcts._simulate(root)

    assert repeated_root.repetition_leaf
    assert repeated_root.visit_count == 1
    assert repeated_root.q_value == pytest.approx(0.0)


def test_temperature_sampling_and_zero_temperature_argmax_are_seedable():
    counts = np.zeros(132, dtype=np.int64)
    counts[3] = 5
    counts[11] = 2
    mask = np.zeros(132, dtype=bool)
    mask[[3, 11]] = True

    assert select_action(counts, mask, temperature=0.0) == 3
    first = [
        select_action(counts, mask, temperature=1.0, rng=np.random.default_rng(5))
        for _ in range(1)
    ]
    second = [
        select_action(counts, mask, temperature=1.0, rng=np.random.default_rng(5))
        for _ in range(1)
    ]
    assert first == second
    assert first[0] in {3, 11}


def test_torch_evaluator_uses_local_no_grad_and_supports_cpu_autocast():
    model = PolicyValueNet(channels=4, num_blocks=0)
    evaluator = TorchEvaluator(model, device="cpu", autocast=True)
    policy, value = evaluator.evaluate(np.zeros((7, 9, 9), dtype=np.float32))

    assert policy.shape == (132,)
    assert np.isfinite(policy).all()
    assert np.asarray(value).shape == ()
