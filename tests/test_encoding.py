"""Tests for the canonical state/action and mirror transformations."""

import numpy as np

from ai.encoding import (
    CANONICAL_PLANE_SHAPE,
    encode_canonical_planes,
    from_canonical_action,
    from_canonical_policy,
    from_canonical_selected,
    mirror_action,
    mirror_legal_mask,
    mirror_planes,
    mirror_policy,
    mirror_selected,
    mirror_visit_counts,
    to_canonical_action,
    to_canonical_policy,
    to_canonical_selected,
    to_canonical_visit_counts,
)
from ai.quoridor_engine import GameState, Wall, action_to_index


def related_states() -> tuple[GameState, GameState]:
    first = GameState(
        current_player=1,
        player_positions=((2, 7), (6, 1)),
        walls=(Wall.from_action("H:1:2"), Wall.from_action("V:3:4")),
        remaining_walls=(8, 10),
    )
    # This is the same position viewed after changing the player-to-move
    # perspective: P2's absolute pawn is the rotated P1 pawn and vice versa.
    second = GameState(
        current_player=2,
        player_positions=((2, 7), (6, 1)),
        walls=(Wall.from_action("H:6:5"), Wall.from_action("V:4:3")),
        remaining_walls=(10, 8),
    )
    return first, second


def test_canonical_planes_use_current_player_perspective_and_seven_planes():
    first, second = related_states()

    first_planes = encode_canonical_planes(first)
    second_planes = encode_canonical_planes(second)

    assert first_planes.shape == CANONICAL_PLANE_SHAPE == (7, 9, 9)
    assert first_planes.dtype == np.float32
    np.testing.assert_array_equal(first_planes, second_planes)
    assert first_planes[0, 7, 2] == 1  # own pawn
    assert first_planes[1, 1, 6] == 1  # opponent pawn
    assert first_planes[2, 2, 1] == 1  # H wall anchor
    assert first_planes[3, 4, 3] == 1  # V wall anchor
    assert np.all(first_planes[4] == 0.8)
    assert np.all(first_planes[5] == 1.0)
    assert np.all(first_planes[6] == 1.0)


def test_all_132_actions_round_trip_for_both_player_perspectives():
    for player in (1, 2):
        for index in range(132):
            canonical = to_canonical_action(index, player)
            assert action_to_index(from_canonical_action(canonical, player)) == index
            assert to_canonical_action(from_canonical_action(canonical, player), player) == canonical


def test_player_two_action_rotation_has_expected_direction_and_wall_mapping():
    assert to_canonical_action("M:U", 2) == "M:D"
    assert to_canonical_action("M:R", 2) == "M:L"
    assert to_canonical_action("M:D", 2) == "M:U"
    assert to_canonical_action("M:L", 2) == "M:R"
    assert to_canonical_action("H:0:0", 2) == "H:7:7"
    assert to_canonical_action("V:2:3", 2) == "V:5:4"


def test_policy_visit_mask_and_selected_actions_round_trip():
    absolute = np.arange(132, dtype=np.int64)
    canonical = to_canonical_policy(absolute, 2)
    np.testing.assert_array_equal(from_canonical_policy(canonical, 2), absolute)

    visits = np.arange(132, dtype=np.uint16)
    canonical_visits = to_canonical_visit_counts(visits, 2)
    np.testing.assert_array_equal(
        from_canonical_policy(canonical_visits, 2), visits
    )

    mask = (np.arange(132) % 3 == 0).astype(np.uint8)
    canonical_mask = to_canonical_policy(mask, 2)
    np.testing.assert_array_equal(from_canonical_policy(canonical_mask, 2), mask)

    for selected in range(132):
        assert from_canonical_selected(
            to_canonical_selected(selected, 2), 2
        ) == selected


def test_left_right_mirror_is_involutive_for_all_action_payloads():
    for index in range(132):
        assert mirror_action_index_round_trip(index)

    policy = np.arange(132, dtype=np.float32)
    np.testing.assert_array_equal(mirror_policy(mirror_policy(policy)), policy)
    visits = np.arange(132, dtype=np.uint16)
    np.testing.assert_array_equal(mirror_visit_counts(mirror_visit_counts(visits)), visits)
    mask = (np.arange(132) % 2).astype(np.uint8)
    np.testing.assert_array_equal(mirror_legal_mask(mirror_legal_mask(mask)), mask)
    for index in range(132):
        assert mirror_selected(mirror_selected(index)) == index


def mirror_action_index_round_trip(index: int) -> bool:
    from ai.encoding import mirror_action_index

    return mirror_action_index(mirror_action_index(index)) == index


def test_left_right_mirror_preserves_wall_padding_and_round_trips_planes():
    first, _ = related_states()
    planes = encode_canonical_planes(first)
    mirrored = mirror_planes(planes)
    assert mirrored[2, 2, 6] == 1
    assert mirrored[3, 4, 4] == 1
    assert np.all(mirrored[2, :, 8] == 0)
    assert np.all(mirrored[3, :, 8] == 0)
    np.testing.assert_array_equal(mirror_planes(mirrored), planes)
