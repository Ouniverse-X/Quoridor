"""Rule and interface tests for the deterministic Quoridor engine."""

import json
from dataclasses import FrozenInstanceError

import pytest

from ai.quoridor_engine import (
    ACTION_SPACE_SIZE,
    ALL_ACTIONS,
    GameState,
    IllegalActionError,
    Wall,
    action_to_index,
    index_to_action,
    _has_path,
    wall_blocks_edge,
)


def make_state(
    *,
    current_player=1,
    p1=(4, 8),
    p2=(4, 0),
    walls=(),
    remaining=None,
):
    wall_objects = tuple(Wall.from_action(action) for action in walls)
    if remaining is None:
        # Synthetic fixtures still obey the frozen total wall-budget
        # invariant; assign all fixture walls to player 1 by default.
        remaining = (10 - len(wall_objects), 10)
    return GameState(
        current_player=current_player,
        player_positions=(p1, p2),
        walls=wall_objects,
        remaining_walls=remaining,
    )


def test_initial_state_and_immutability():
    state = GameState.initial()

    assert state.current_player == 1
    assert state.player_positions == ((4, 8), (4, 0))
    assert state.remaining_walls == (10, 10)
    assert state.walls == ()
    assert state.winner is None
    assert state.has_path(1)
    assert state.has_path(2)
    assert state.currentPlayer == state.current_player
    assert state.playerPositions == state.player_positions
    assert state.remainingWalls == state.remaining_walls

    with pytest.raises(FrozenInstanceError):
        state.current_player = 2


def test_adjacent_moves_and_turn_switch():
    state = GameState.initial()

    assert state.legal_moves() == ("M:U", "M:R", "M:L")
    next_state = state.apply_action("M:U")

    assert next_state.player_positions == ((4, 7), (4, 0))
    assert next_state.current_player == 2
    assert state.player_positions == ((4, 8), (4, 0))
    assert state.current_player == 1


def test_walls_block_the_two_edges_they_span():
    horizontal = Wall.from_action("H:2:3")
    vertical = Wall.from_action("V:2:3")

    assert wall_blocks_edge(horizontal, (2, 3), (2, 4))
    assert wall_blocks_edge(horizontal, (3, 4), (3, 3))
    assert not wall_blocks_edge(horizontal, (4, 3), (4, 4))
    assert not wall_blocks_edge(horizontal, (2, 3), (3, 3))

    assert wall_blocks_edge(vertical, (2, 3), (3, 3))
    assert wall_blocks_edge(vertical, (3, 4), (2, 4))
    assert not wall_blocks_edge(vertical, (2, 5), (3, 5))
    assert not wall_blocks_edge(vertical, (2, 3), (2, 4))

    blocked = make_state(p1=(4, 4), p2=(0, 0), walls=("H:4:3",))
    assert blocked.edge_blocked((4, 4), (4, 3))
    assert "M:U" not in blocked.legal_moves()


def test_straight_jump_is_legal():
    state = make_state(current_player=1, p1=(4, 4), p2=(4, 3))

    assert state.destination_for_move(1, "U") == (4, 2)
    assert "M:U" in state.legal_moves()
    jumped = state.apply_action("M:U")
    assert jumped.player_positions == ((4, 2), (4, 3))
    assert jumped.current_player == 2


def test_no_diagonal_jump_when_straight_jump_is_unavailable():
    at_edge = make_state(current_player=1, p1=(4, 1), p2=(4, 0))
    assert at_edge.destination_for_move(1, "U") is None
    assert not at_edge.is_legal_action("M:U")
    with pytest.raises(IllegalActionError):
        at_edge.apply_action("M:U")

    behind_wall = make_state(
        current_player=1,
        p1=(4, 2),
        p2=(4, 1),
        walls=("H:4:0",),
    )
    assert behind_wall.destination_for_move(1, "U") is None
    # Diagonal action strings are not part of the action language at all.
    assert not behind_wall.is_legal_action("M:UL")
    assert not any(action in behind_wall.legal_moves() for action in ("M:UL", "M:UR"))


def test_wall_placement_is_copy_on_write_and_consumes_one_wall():
    state = GameState.initial()
    next_state = state.apply_action("H:0:0")

    assert state.walls == ()
    assert state.remaining_walls == (10, 10)
    assert state.current_player == 1
    assert next_state.walls == (Wall.from_action("H:0:0"),)
    assert next_state.remaining_walls == (9, 10)
    assert next_state.current_player == 2
    assert next_state.has_path(1)
    assert next_state.has_path(2)


def test_wall_overlap_and_crossing_are_rejected():
    state = make_state(walls=("H:2:2",))

    assert not state.is_legal_wall("H:2:2")
    assert not state.is_legal_wall("H:3:2")  # one unit of parallel overlap
    assert not state.is_legal_wall("V:2:2")  # perpendicular crossing
    assert state.is_legal_wall("H:2:3")  # separated parallel wall
    assert state.is_legal_wall("V:3:2")  # endpoint touch is not a crossing

    with pytest.raises(ValueError):
        GameState(walls=(Wall.from_action("H:2:2"), Wall.from_action("H:3:2")))


def test_wall_boundaries_and_malformed_actions_are_rejected():
    state = GameState.initial()

    for action in ("H:8:0", "H:0:8", "V:8:0", "V:0:8"):
        assert not state.is_legal_action(action)
    for action in ("M:X", "H:-1:0", "V:0:-1", "H:01:0", "H:0:0:0"):
        assert not state.is_legal_action(action)
        with pytest.raises(IllegalActionError):
            state.apply_action(action)

    with pytest.raises(ValueError):
        Wall(0, 0, 2, 0, "H")
    with pytest.raises(ValueError):
        Wall(0, 0, 0, 2, "V")


def test_bfs_detects_a_wall_enclosed_region():
    # A legal wall slot layout can enclose the starting pawn in a small
    # pocket even though a single nine-cell-wide straight barrier cannot be
    # tiled by non-overlapping two-cell walls.
    walls = tuple(
        Wall.from_action(action)
        for action in (
            "V:4:7",
            "V:5:6",
            "H:4:6",
            "H:1:0",
            "V:3:7",
        )
    )

    assert not _has_path((4, 8), 1, walls)
    assert _has_path((4, 0), 2, walls)


def test_wall_that_would_remove_the_last_path_is_illegal():
    almost_closed = make_state(
        walls=("V:4:7", "V:5:6", "H:4:6", "H:1:0"),
    )

    assert almost_closed.has_path(1)
    assert almost_closed.has_path(2)
    assert not almost_closed.is_legal_wall("V:3:7")
    with pytest.raises(IllegalActionError):
        almost_closed.apply_action("V:3:7")
    assert almost_closed.walls == tuple(
        Wall.from_action(action)
        for action in ("V:4:7", "V:5:6", "H:4:6", "H:1:0")
    )


def test_wall_count_zero_disables_wall_actions():
    state = make_state(
        walls=(
            "H:0:0",
            "H:2:0",
            "H:4:0",
            "H:6:0",
            "H:0:2",
            "H:2:2",
            "H:4:2",
            "H:6:2",
            "H:0:4",
            "H:2:4",
        ),
        remaining=(0, 10),
    )

    assert state.legal_wall_actions() == ()
    assert not state.is_legal_action("H:0:0")
    assert "M:U" in state.legal_actions()


def test_reaching_goal_row_sets_winner_and_ends_game():
    p1_state = make_state(current_player=1, p1=(4, 1), p2=(0, 0))
    p1_won = p1_state.apply_action("M:U")
    assert p1_won.player_positions[0] == (4, 0)
    assert p1_won.winner == 1
    assert p1_won.is_terminal
    assert p1_won.current_player == 1  # terminal state keeps the winning turn
    assert p1_won.legal_actions() == ()
    with pytest.raises(IllegalActionError):
        p1_won.apply_action("M:R")

    p2_state = make_state(current_player=2, p1=(0, 1), p2=(4, 7))
    p2_won = p2_state.apply_action("M:D")
    assert p2_won.winner == 2
    assert p2_won.is_terminal


def test_action_mapping_is_fixed_and_bijective():
    assert ACTION_SPACE_SIZE == 132
    assert len(ALL_ACTIONS) == 132
    assert len(set(ALL_ACTIONS)) == 132
    assert ALL_ACTIONS[:4] == ("M:U", "M:R", "M:D", "M:L")
    assert index_to_action(0) == "M:U"
    assert index_to_action(3) == "M:L"
    assert index_to_action(4) == "H:0:0"
    assert index_to_action(5) == "H:1:0"
    assert index_to_action(12) == "H:0:1"
    assert index_to_action(67) == "H:7:7"
    assert index_to_action(68) == "V:0:0"
    assert index_to_action(131) == "V:7:7"

    for index, action in enumerate(ALL_ACTIONS):
        assert action_to_index(action) == index
        assert index_to_action(index) == action

    with pytest.raises(ValueError):
        action_to_index("H:8:0")
    with pytest.raises(ValueError):
        index_to_action(-1)
    with pytest.raises(ValueError):
        index_to_action(132)


def test_numeric_action_indices_can_be_applied():
    state = GameState.initial()
    assert state.apply_action(action_to_index("M:U")).player_positions == ((4, 7), (4, 0))


def test_serialization_round_trip_is_json_safe():
    state = GameState.initial().apply_actions(("H:0:0", "M:D", "V:3:3"))
    encoded = state.to_dict()
    restored = GameState.from_dict(json.loads(json.dumps(encoded)))

    assert restored == state
    assert restored.to_dict() == encoded
    assert encoded["walls"][0] == {
        "x1": 0,
        "y1": 0,
        "x2": 1,
        "y2": 0,
        "orientation": "H",
    }


def test_camel_case_serialization_input_is_supported():
    state = GameState.from_dict(
        {
            "currentPlayer": 2,
            "playerPositions": {"1": {"x": 2, "y": 6}, "2": {"x": 6, "y": 2}},
            "walls": [
                {"x1": 1, "y1": 1, "x2": 2, "y2": 1, "orientation": "H"},
            ],
            "remainingWalls": {"1": 9, "2": 10},
        }
    )

    assert state.current_player == 2
    assert state.player_positions == ((2, 6), (6, 2))
    assert state.walls == (Wall.from_action("H:1:1"),)
    assert state.remaining_walls == (9, 10)


def test_encode_planes_shape_dtype_and_contents():
    state = make_state(
        current_player=2,
        p1=(1, 7),
        p2=(7, 1),
        walls=("H:2:3", "V:5:6"),
        remaining=(9, 9),
    )
    planes = state.encode_planes()

    assert planes.shape == (7, 9, 9)
    assert str(planes.dtype) == "float32"
    assert planes[0, 7, 1] == 1.0
    assert planes[1, 1, 7] == 1.0
    assert planes[2, 3, 2] == 1.0
    assert planes[3, 6, 5] == 1.0
    assert planes[4].max() == 0.0
    assert planes[5].min() == pytest.approx(0.9)
    assert planes[6].max() == pytest.approx(0.9)
    assert planes[2, 8, 8] == 0.0
    assert planes[3, 8, 8] == 0.0


def test_legal_action_list_is_deterministic_and_index_aligned():
    state = GameState.initial()
    actions = state.legal_actions()

    assert actions[:3] == ("M:U", "M:R", "M:L")
    assert all(state.is_legal_action(action) for action in actions)
    assert actions == tuple(action for action in ALL_ACTIONS if state.is_legal_action(action))
