"""Tests for the frozen Quoridor interchange contract."""

import pytest

from ai import spec
from ai.quoridor_engine import (
    ACTION_SPACE_SIZE,
    ACTION_SPACE_VERSION,
    ENCODING_VERSION,
    GameState,
    RULESET_VERSION,
    SAMPLE_SCHEMA_VERSION,
    StateValidationError,
    Wall,
    canonical_state_hash,
    canonical_state_json,
    validate_state,
)


def test_contract_versions_and_action_space_are_centralized():
    assert RULESET_VERSION == spec.RULESET_VERSION == "straight-jump-v1"
    assert ACTION_SPACE_VERSION == spec.ACTION_SPACE_VERSION
    assert ENCODING_VERSION == spec.ENCODING_VERSION
    assert SAMPLE_SCHEMA_VERSION == spec.SAMPLE_SCHEMA_VERSION
    assert ACTION_SPACE_SIZE == spec.ACTION_SPACE_SIZE == 132


def test_initial_action_count_remains_131():
    state = GameState.initial()
    assert len(state.legal_actions()) == 131
    assert state.legal_actions()[:3] == ("M:U", "M:R", "M:L")


def test_canonical_hash_ignores_wall_insertion_order():
    walls = (
        Wall.from_action("V:3:4"),
        Wall.from_action("H:1:2"),
        Wall.from_action("V:6:0"),
    )
    first = GameState(walls=walls, remaining_walls=(7, 10))
    second = GameState(walls=tuple(reversed(walls)), remaining_walls=(7, 10))

    assert canonical_state_hash(first) == canonical_state_hash(second)
    assert first.state_hash == second.canonical_hash
    assert canonical_state_json(first) == canonical_state_json(second)
    assert first.canonical_dict() == second.canonical_dict()


def test_state_validation_rejects_inconsistent_resources_and_types():
    with pytest.raises(ValueError):
        GameState(current_player=1.0)
    with pytest.raises(ValueError):
        GameState(walls=None)
    with pytest.raises(ValueError):
        GameState(
            walls=(Wall.from_action("H:0:0"),),
            remaining_walls=(10, 10),
        )
    with pytest.raises(ValueError):
        GameState(
            player_positions=((0, 0), (1, 8)),
            remaining_walls=(10, 10),
        )


def test_validate_state_can_require_both_reachability_paths():
    with pytest.raises(StateValidationError):
        GameState(
            walls=(
                Wall.from_action("V:4:7"),
                Wall.from_action("V:5:6"),
                Wall.from_action("H:4:6"),
                Wall.from_action("H:1:0"),
                Wall.from_action("V:3:7"),
            ),
            remaining_walls=(5, 10),
        )

    state = GameState.initial()
    assert validate_state(state) is state
