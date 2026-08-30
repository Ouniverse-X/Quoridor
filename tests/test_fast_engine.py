"""Differential and contract tests for the MCTS-oriented fast engine."""

from __future__ import annotations

import random

import pytest

from ai.fast_engine import FastGameState
from ai.quoridor_engine import GameState, Wall
from ai.spec import ACTION_SPACE_SIZE, ACTION_TO_INDEX, ALL_ACTIONS


def _assert_same_state(
    reference: GameState, fast: FastGameState, *, round_trip: bool = False
) -> None:
    """Compare semantic fields without relying on the fast internals."""

    assert fast.current_player == reference.current_player
    assert fast.player_positions == reference.player_positions
    assert fast.remaining_walls == reference.remaining_walls
    assert fast.winner == reference.winner
    assert fast.has_path(1) == reference.has_path(1)
    assert fast.has_path(2) == reference.has_path(2)
    if round_trip:
        assert fast.to_reference() == reference


def _random_reachable_states(count: int = 32) -> list[FastGameState]:
    """Create deterministic, valid positions using only fast legal moves."""

    rng = random.Random(0x51A7E)
    states: list[FastGameState] = []
    while len(states) < count:
        state = FastGameState.initial()
        for _ in range(6):
            if state.is_terminal or len(states) >= count:
                break
            states.append(state)
            legal = state.legal_action_indices()
            assert legal
            wall_actions = [index for index in legal if index >= 4]
            # Make the fixtures include wall-heavy and pawn-heavy positions.
            if wall_actions and rng.random() < 0.42:
                action = rng.choice(wall_actions)
            else:
                action = rng.choice(legal)
            state = state.apply_action(action)
    return states


def test_initial_position_matches_reference_for_all_actions_and_successors():
    reference = GameState.initial()
    fast = FastGameState.from_reference(reference)

    assert len(fast.legal_actions()) == 131
    assert fast.legal_actions() == reference.legal_actions()
    assert fast.legal_action_indices() == tuple(
        ALL_ACTIONS.index(action) for action in reference.legal_actions()
    )

    for action in reference.legal_actions():
        _assert_same_state(
            reference.apply_action(action), fast.apply_action(action), round_trip=True
        )


def test_many_deterministic_reachable_states_match_reference_legality():
    for fast in _random_reachable_states():
        reference = fast.to_reference()
        _assert_same_state(reference, fast)
        reference_actions = reference.legal_actions()
        reference_moves = tuple(action for action in reference_actions if action.startswith("M:"))
        reference_walls = tuple(action for action in reference_actions if not action.startswith("M:"))
        assert fast.legal_actions() == reference_actions
        assert fast.legal_wall_actions() == reference_walls
        assert fast.legal_moves() == reference_moves
        assert fast.legal_action_indices() == tuple(
            ALL_ACTIONS.index(action) for action in reference_actions
        )


@pytest.mark.parametrize("fixture_index", (0, 6, 15, 23, 31))
def test_every_legal_action_has_the_same_successor(fixture_index: int):
    fast = _random_reachable_states(32)[fixture_index]
    reference = fast.to_reference()

    for action in reference.legal_actions():
        reference_child = reference.apply_action(action)
        fast_child = fast.apply_action(action)
        _assert_same_state(reference_child, fast_child)
        assert fast_child.walls == reference_child.walls


def test_integer_actions_and_reference_round_trip_preserve_wall_order():
    actions = ("H:4:2", "M:D", "V:1:5", "M:U", "H:0:7")
    reference = GameState.initial().apply_actions(actions)
    fast = FastGameState.from_reference(reference)

    assert fast.to_reference() == reference
    assert fast.to_dict() == reference.to_dict()
    assert FastGameState.from_dict(reference.to_dict()).to_reference() == reference

    for action in reference.legal_actions():
        if action.startswith("M:"):
            # Exercise the fixed integer action form on a legal move.
            assert fast.apply_action(ACTION_TO_INDEX[action]).to_reference() == reference.apply_action(action)
            break


def test_fast_state_is_immutable_and_does_not_mutate_parent():
    state = FastGameState.initial()
    with pytest.raises(AttributeError):
        state._p1 = 0
    with pytest.raises(AttributeError):
        state.current_player = 2

    child = state.apply_action("M:U")
    assert state.player_positions == ((4, 8), (4, 0))
    assert child.player_positions == ((4, 7), (4, 0))
    assert child.copy() is child


def test_straight_jump_and_wall_geometry_match_reference():
    reference = GameState(
        current_player=1,
        player_positions=((4, 4), (4, 3)),
        walls=(),
        remaining_walls=(10, 10),
    )
    fast = FastGameState.from_reference(reference)

    assert fast.destination_for_move(1, "U") == (4, 2)
    assert fast.legal_actions() == reference.legal_actions()

    blocked_reference = GameState(
        current_player=1,
        player_positions=((4, 4), (4, 3)),
        walls=(Wall.from_action("H:4:2"),),
        remaining_walls=(9, 10),
    )
    blocked_fast = FastGameState.from_reference(blocked_reference)
    assert blocked_fast.destination_for_move(1, "U") is None
    assert blocked_fast.legal_actions() == blocked_reference.legal_actions()
    assert blocked_fast.edge_blocked((4, 2), (4, 3))
    assert not blocked_fast.edge_blocked((4, 4), (4, 3))


def test_invalid_wall_layout_is_rejected_without_constructing_a_search_state():
    with pytest.raises(ValueError):
        FastGameState(
            walls=("H:2:2", "H:3:2"),
            remaining_walls=(8, 10),
        )
    with pytest.raises(ValueError):
        FastGameState(
            walls=("H:2:2", "V:2:2"),
            remaining_walls=(8, 10),
        )


def test_action_space_is_fixed_and_terminal_states_have_no_actions():
    assert ACTION_SPACE_SIZE == 132
    won_reference = GameState(
        current_player=1,
        player_positions=((4, 1), (0, 0)),
        remaining_walls=(10, 10),
    ).apply_action("M:U")
    won_fast = FastGameState.from_reference(won_reference)

    assert won_fast.winner == 1
    assert won_fast.legal_actions() == ()
    assert won_fast.legal_action_indices() == ()
    assert not won_fast.is_legal_action("M:R")
