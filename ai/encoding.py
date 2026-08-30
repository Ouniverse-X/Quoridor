"""Canonical state and action encoding for local Quoridor training.

The model always sees a position from the point of view of the player whose
turn it is.  Player 1 already uses that orientation.  For player 2 the board
is rotated by 180 degrees and the two pawns/wall inventories are swapped.

The module deliberately contains only deterministic, local transformations.
It does not import the network client or perform any I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from ai.quoridor_engine import (
    ACTION_SPACE_SIZE,
    GameState,
    Wall,
    action_to_index,
    index_to_action,
    parse_action,
    validate_state,
)
from ai.spec import (
    BOARD_SIZE,
    ENCODING_VERSION,
    WALL_GRID_SIZE,
    WALLS_PER_PLAYER,
)


CANONICAL_PLANES = 7
CANONICAL_PLANE_SHAPE = (CANONICAL_PLANES, BOARD_SIZE, BOARD_SIZE)
"""The frozen ``(7, 9, 9)`` canonical input shape."""


PLANE_OWN_PAWN = 0
PLANE_OPPONENT_PAWN = 1
PLANE_HORIZONTAL_WALLS = 2
PLANE_VERTICAL_WALLS = 3
PLANE_OWN_WALLS = 4
PLANE_OPPONENT_WALLS = 5
PLANE_CONSTANT = 6


_ROTATED_MOVE = {"U": "D", "R": "L", "D": "U", "L": "R"}
_MIRRORED_MOVE = {"U": "U", "R": "L", "D": "D", "L": "R"}


def _coerce_player(value: Any) -> int:
    """Resolve a player number, accepting a state for caller convenience."""

    if isinstance(value, GameState):
        return value.current_player
    if isinstance(value, Mapping):
        for key in ("current_player", "currentPlayer"):
            if key in value:
                value = value[key]
                break
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("current_player must be 1 or 2")
    player = int(value)
    if player not in (1, 2):
        raise ValueError("current_player must be 1 or 2")
    return player


def _normalise_action(action: str | int) -> str:
    if isinstance(action, bool):
        raise ValueError("action must be a string or an action index")
    if isinstance(action, Integral):
        return index_to_action(int(action))
    if not isinstance(action, str):
        raise ValueError("action must be a string or an action index")
    # action_to_index enforces both the frozen syntax and the frozen range.
    return index_to_action(action_to_index(action))


def rotate_position(position: tuple[int, int] | list[int]) -> tuple[int, int]:
    """Rotate a board-cell coordinate by 180 degrees."""

    if len(position) != 2:
        raise ValueError("position must contain two coordinates")
    x, y = int(position[0]), int(position[1])
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        raise ValueError("position is outside the board")
    return (BOARD_SIZE - 1 - x, BOARD_SIZE - 1 - y)


def mirror_position(position: tuple[int, int] | list[int]) -> tuple[int, int]:
    """Mirror a board-cell coordinate from left to right."""

    if len(position) != 2:
        raise ValueError("position must contain two coordinates")
    x, y = int(position[0]), int(position[1])
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        raise ValueError("position is outside the board")
    return (BOARD_SIZE - 1 - x, y)


def rotate_wall(wall: Wall | str) -> Wall:
    """Rotate a wall slot by 180 degrees, preserving its orientation.

    A wall is represented by its 8x8 anchor slot, therefore its anchor maps
    as ``(x, y) -> (7-x, 7-y)``.  Endpoint transformation followed by the
    ``Wall`` normalisation gives exactly the same result for both H and V.
    """

    wall = Wall.from_action(wall) if isinstance(wall, str) else wall
    if not isinstance(wall, Wall):
        raise TypeError("wall must be a Wall or wall action")
    return Wall.from_action(
        f"{wall.orientation}:{WALL_GRID_SIZE - 1 - wall.x1}:"
        f"{WALL_GRID_SIZE - 1 - wall.y1}"
    )


def mirror_wall(wall: Wall | str) -> Wall:
    """Mirror a wall slot from left to right, preserving its orientation."""

    wall = Wall.from_action(wall) if isinstance(wall, str) else wall
    if not isinstance(wall, Wall):
        raise TypeError("wall must be a Wall or wall action")
    return Wall.from_action(
        f"{wall.orientation}:{WALL_GRID_SIZE - 1 - wall.x1}:{wall.y1}"
    )


def _transform_action(
    action: str | int,
    current_player: int | GameState | Mapping[str, Any],
    *,
    rotate: bool,
) -> str:
    action = _normalise_action(action)
    player = _coerce_player(current_player)
    if not rotate or player == 1:
        return action

    parsed = parse_action(action)
    if parsed[0] == "M":
        return f"M:{_ROTATED_MOVE[str(parsed[1])] }"
    orientation, x, y = parsed
    assert isinstance(x, int) and isinstance(y, int)
    return f"{orientation}:{WALL_GRID_SIZE - 1 - x}:{WALL_GRID_SIZE - 1 - y}"


def to_canonical_action(
    action: str | int,
    current_player: int | GameState | Mapping[str, Any],
) -> str:
    """Convert an absolute action to the current-player action space."""

    return _transform_action(action, current_player, rotate=True)


def from_canonical_action(
    action: str | int,
    current_player: int | GameState | Mapping[str, Any],
) -> str:
    """Convert a canonical action back to absolute coordinates.

    The 180-degree transform is an involution, so the implementation is the
    same as :func:`to_canonical_action`.
    """

    return _transform_action(action, current_player, rotate=True)


def to_canonical_action_index(
    action: str | int,
    current_player: int | GameState | Mapping[str, Any],
) -> int:
    """Return the canonical index for an absolute action."""

    return action_to_index(to_canonical_action(action, current_player))


def from_canonical_action_index(
    action: str | int,
    current_player: int | GameState | Mapping[str, Any],
) -> int:
    """Return the absolute index for a canonical action."""

    return action_to_index(from_canonical_action(action, current_player))


def mirror_action(action: str | int) -> str:
    """Mirror an action from left to right in the same coordinate system."""

    action = _normalise_action(action)
    parsed = parse_action(action)
    if parsed[0] == "M":
        return f"M:{_MIRRORED_MOVE[str(parsed[1])] }"
    orientation, x, y = parsed
    assert isinstance(x, int) and isinstance(y, int)
    return f"{orientation}:{WALL_GRID_SIZE - 1 - x}:{y}"


def mirror_action_index(action: str | int) -> int:
    """Return the fixed action index after a left-right mirror."""

    return action_to_index(mirror_action(action))


def _remap_action_axis(
    values: Any,
    mapper: list[int],
    *,
    name: str,
) -> np.ndarray:
    """Remap the final action axis without changing its dtype or batch shape."""

    array = np.asarray(values)
    if array.ndim == 0 or array.shape[-1] != ACTION_SPACE_SIZE:
        raise ValueError(f"{name} must have a final dimension of {ACTION_SPACE_SIZE}")
    if array.dtype.kind == "O":
        raise TypeError(f"{name} must not have object dtype")
    result = np.empty_like(array)
    for source, target in enumerate(mapper):
        result[..., target] = array[..., source]
    return result


def _absolute_to_canonical_map(current_player: int | GameState | Mapping[str, Any]) -> list[int]:
    return [to_canonical_action_index(index, current_player) for index in range(ACTION_SPACE_SIZE)]


def _canonical_to_absolute_map(current_player: int | GameState | Mapping[str, Any]) -> list[int]:
    return [from_canonical_action_index(index, current_player) for index in range(ACTION_SPACE_SIZE)]


def to_canonical_policy(
    policy: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> np.ndarray:
    """Remap an absolute policy/logit/visit vector to canonical indices."""

    return _remap_action_axis(
        policy,
        _absolute_to_canonical_map(current_player),
        name="policy",
    )


def from_canonical_policy(
    policy: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> np.ndarray:
    """Remap a canonical policy/logit/visit vector to absolute indices."""

    return _remap_action_axis(
        policy,
        _canonical_to_absolute_map(current_player),
        name="policy",
    )


def to_canonical_visit_counts(
    visit_counts: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> np.ndarray:
    """Convert absolute MCTS visit counts to canonical action indices."""

    return _remap_action_axis(
        visit_counts,
        _absolute_to_canonical_map(current_player),
        name="visit_counts",
    )


def from_canonical_visit_counts(
    visit_counts: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> np.ndarray:
    """Convert canonical MCTS visit counts to absolute action indices."""

    return _remap_action_axis(
        visit_counts,
        _canonical_to_absolute_map(current_player),
        name="visit_counts",
    )


def to_canonical_legal_mask(
    legal_mask: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> np.ndarray:
    """Convert an absolute legal-action mask to canonical indices."""

    return _remap_action_axis(
        legal_mask,
        _absolute_to_canonical_map(current_player),
        name="legal_mask",
    )


def from_canonical_legal_mask(
    legal_mask: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> np.ndarray:
    """Convert a canonical legal-action mask to absolute indices."""

    return _remap_action_axis(
        legal_mask,
        _canonical_to_absolute_map(current_player),
        name="legal_mask",
    )


def _transform_selected(
    selected: Any,
    transform,
    *,
    name: str,
) -> Any:
    array = np.asarray(selected)
    if array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise TypeError(f"{name} must contain integer action indices")
    if np.any(array < 0) or np.any(array >= ACTION_SPACE_SIZE):
        raise ValueError(f"{name} contains an out-of-range action index")
    if array.ndim == 0:
        return int(transform(int(array)))
    result = np.empty_like(array)
    for index in np.ndindex(array.shape):
        result[index] = transform(int(array[index]))
    return result


def to_canonical_selected(
    selected: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> Any:
    """Convert one or a batch of absolute selected-action indices."""

    return _transform_selected(
        selected,
        lambda index: to_canonical_action_index(index, current_player),
        name="selected",
    )


def from_canonical_selected(
    selected: Any,
    current_player: int | GameState | Mapping[str, Any],
) -> Any:
    """Convert one or a batch of canonical selected-action indices."""

    return _transform_selected(
        selected,
        lambda index: from_canonical_action_index(index, current_player),
        name="selected",
    )


def mirror_policy(policy: Any) -> np.ndarray:
    """Mirror a policy/logit/visit vector or batch across the vertical axis."""

    return _remap_action_axis(
        policy,
        [mirror_action_index(index) for index in range(ACTION_SPACE_SIZE)],
        name="policy",
    )


def mirror_visit_counts(visit_counts: Any) -> np.ndarray:
    """Mirror MCTS visit counts across the vertical axis."""

    return _remap_action_axis(
        visit_counts,
        [mirror_action_index(index) for index in range(ACTION_SPACE_SIZE)],
        name="visit_counts",
    )


def mirror_legal_mask(legal_mask: Any) -> np.ndarray:
    """Mirror a legal-action mask across the vertical axis."""

    return _remap_action_axis(
        legal_mask,
        [mirror_action_index(index) for index in range(ACTION_SPACE_SIZE)],
        name="legal_mask",
    )


def mirror_selected(selected: Any) -> Any:
    """Mirror one or a batch of selected canonical-action indices."""

    return _transform_selected(
        selected,
        mirror_action_index,
        name="selected",
    )


def mirror_planes(planes: Any) -> np.ndarray:
    """Apply the frozen left-right augmentation to canonical planes.

    Pawn planes use the 9x9 board-cell coordinate system, so ``x`` maps to
    ``8-x``.  Wall anchors use the 8x8 wall-slot system and therefore map to
    ``7-x`` while the ninth padding column remains padding.  Inventory and
    constant planes are spatially uniform by contract and are unchanged.
    """

    array = np.asarray(planes)
    if array.ndim < 3 or array.shape[-3:] != CANONICAL_PLANE_SHAPE:
        raise ValueError(
            f"planes must end with shape {CANONICAL_PLANE_SHAPE}, got {array.shape}"
        )
    if array.dtype.kind == "O":
        raise TypeError("planes must not have object dtype")

    result = np.array(array, copy=True)
    for plane in (PLANE_OWN_PAWN, PLANE_OPPONENT_PAWN):
        result[..., plane, :, :] = array[..., plane, :, ::-1]
    for plane in (PLANE_HORIZONTAL_WALLS, PLANE_VERTICAL_WALLS):
        result[..., plane, :, :WALL_GRID_SIZE] = array[
            ..., plane, :, :WALL_GRID_SIZE
        ][..., ::-1]
    return result


@dataclass(frozen=True, slots=True)
class CanonicalState:
    """The state components used to construct the canonical planes."""

    own_position: tuple[int, int]
    opponent_position: tuple[int, int]
    walls: tuple[Wall, ...]
    own_remaining_walls: int
    opponent_remaining_walls: int


def canonical_state_view(state: GameState | Mapping[str, Any]) -> CanonicalState:
    """Return the current-player-normalized view of ``state``."""

    checked = validate_state(state)
    if checked.current_player == 1:
        return CanonicalState(
            own_position=checked.player_positions[0],
            opponent_position=checked.player_positions[1],
            walls=checked.walls,
            own_remaining_walls=checked.remaining_walls[0],
            opponent_remaining_walls=checked.remaining_walls[1],
        )
    return CanonicalState(
        own_position=rotate_position(checked.player_positions[1]),
        opponent_position=rotate_position(checked.player_positions[0]),
        walls=tuple(rotate_wall(wall) for wall in checked.walls),
        own_remaining_walls=checked.remaining_walls[1],
        opponent_remaining_walls=checked.remaining_walls[0],
    )


def encode_canonical_planes(
    state: GameState | Mapping[str, Any],
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Encode a state as the frozen current-player-view ``(7, 9, 9)`` tensor.

    Plane order is: own pawn, opponent pawn, horizontal walls, vertical walls,
    own wall inventory divided by 10, opponent wall inventory divided by 10,
    and a constant-one plane.
    """

    view = canonical_state_view(state)
    result = np.zeros(CANONICAL_PLANE_SHAPE, dtype=np.dtype(dtype))
    own_x, own_y = view.own_position
    opponent_x, opponent_y = view.opponent_position
    result[PLANE_OWN_PAWN, own_y, own_x] = 1
    result[PLANE_OPPONENT_PAWN, opponent_y, opponent_x] = 1
    for wall in view.walls:
        plane = (
            PLANE_HORIZONTAL_WALLS
            if wall.orientation == "H"
            else PLANE_VERTICAL_WALLS
        )
        result[plane, wall.y1, wall.x1] = 1
    result[PLANE_OWN_WALLS, :, :] = view.own_remaining_walls / WALLS_PER_PLAYER
    result[PLANE_OPPONENT_WALLS, :, :] = (
        view.opponent_remaining_walls / WALLS_PER_PLAYER
    )
    result[PLANE_CONSTANT, :, :] = 1
    return result


# Short names make the contract convenient for model and data-loader callers.
encode_state = encode_canonical_planes
canonical_encode = encode_canonical_planes
action_to_canonical = to_canonical_action
action_from_canonical = from_canonical_action
canonicalize_action = to_canonical_action
decanonicalize_action = from_canonical_action
canonical_policy = to_canonical_policy
decanonical_policy = from_canonical_policy
canonical_visit_counts = to_canonical_visit_counts
decanonical_visit_counts = from_canonical_visit_counts
canonical_legal_mask = to_canonical_legal_mask
decanonical_legal_mask = from_canonical_legal_mask


__all__ = [
    "ACTION_SPACE_SIZE",
    "CANONICAL_PLANES",
    "CANONICAL_PLANE_SHAPE",
    "ENCODING_VERSION",
    "CanonicalState",
    "PLANE_CONSTANT",
    "PLANE_HORIZONTAL_WALLS",
    "PLANE_OPPONENT_PAWN",
    "PLANE_OPPONENT_WALLS",
    "PLANE_OWN_PAWN",
    "PLANE_OWN_WALLS",
    "PLANE_VERTICAL_WALLS",
    "action_from_canonical",
    "action_to_canonical",
    "canonical_encode",
    "canonical_legal_mask",
    "canonical_policy",
    "canonical_state_view",
    "canonical_visit_counts",
    "canonicalize_action",
    "decanonical_legal_mask",
    "decanonical_policy",
    "decanonical_visit_counts",
    "decanonicalize_action",
    "encode_canonical_planes",
    "encode_state",
    "from_canonical_action",
    "from_canonical_action_index",
    "from_canonical_legal_mask",
    "from_canonical_policy",
    "from_canonical_selected",
    "from_canonical_visit_counts",
    "mirror_action",
    "mirror_action_index",
    "mirror_legal_mask",
    "mirror_planes",
    "mirror_policy",
    "mirror_position",
    "mirror_selected",
    "mirror_visit_counts",
    "mirror_wall",
    "rotate_position",
    "rotate_wall",
    "to_canonical_action",
    "to_canonical_action_index",
    "to_canonical_legal_mask",
    "to_canonical_policy",
    "to_canonical_selected",
    "to_canonical_visit_counts",
]
