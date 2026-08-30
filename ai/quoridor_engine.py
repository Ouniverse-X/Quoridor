"""Deterministic rules engine for the 9x9 Quoridor board game.

The engine deliberately contains no randomness, I/O, or UI concerns.  It is
intended to be usable by a search agent, a self-play data generator, or a
small neural-network wrapper.

Coordinate convention
---------------------
Positions are ``(x, y)`` with ``0 <= x, y < 9``.  Player 1 starts at
``(4, 8)`` and races to row 0; player 2 starts at ``(4, 0)`` and races to
row 8.

Wall actions use the 8x8 wall-slot grid:

* ``H:x:y`` is a horizontal wall spanning columns x and x+1.  It blocks
  vertical movement across the boundary between rows y and y+1.
* ``V:x:y`` is a vertical wall spanning rows y and y+1.  It blocks horizontal
  movement across the boundary between columns x and x+1.

The two pawn actions are ordered ``M:U, M:R, M:D, M:L``.  The complete fixed
action mapping is then all H actions followed by all V actions, with x as the
fast-changing coordinate inside each row y.  Consequently the action space
has exactly 132 entries.

The engine implements straight jumps only.  The diagonal jump rule from some
physical editions of Quoridor is intentionally not implemented.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
import re
from typing import Any, Iterable, Optional, Union

from ai.spec import (
    ACTION_SPACE_SIZE,
    ACTION_SPACE_VERSION,
    ACTION_TO_INDEX,
    ALL_ACTIONS,
    BOARD_SIZE,
    ENCODING_VERSION,
    HORIZONTAL_WALL_ACTIONS,
    MOVE_ACTIONS,
    PLAYERS,
    RULESET_VERSION,
    SAMPLE_SCHEMA_VERSION,
    VERTICAL_WALL_ACTIONS,
    WALL_GRID_SIZE,
    WALLS_PER_PLAYER,
)


_DIRECTION_DELTAS = {
    "U": (0, -1),
    "R": (1, 0),
    "D": (0, 1),
    "L": (-1, 0),
}

Position = tuple[int, int]
Action = Union[str, int]


class IllegalActionError(ValueError):
    """Raised when an action is malformed or illegal in the current state."""


class StateValidationError(ValueError):
    """Raised when a state violates the frozen reference-state contract."""


def _as_int(value: Any, name: str) -> int:
    """Return a real integer, rejecting lossy or ambiguous coercions."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, Integral):
        return int(value)
    raise ValueError(f"{name} must be an integer")


def _coerce_position(value: Any, name: str = "position") -> Position:
    if isinstance(value, Mapping):
        if "x" not in value or "y" not in value:
            raise ValueError(f"{name} must contain x and y")
        x = _as_int(value["x"], f"{name}.x")
        y = _as_int(value["y"], f"{name}.y")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError(f"{name} must have two coordinates")
        x = _as_int(value[0], f"{name}.x")
        y = _as_int(value[1], f"{name}.y")
    else:
        raise ValueError(f"{name} must be a pair or an {{x, y}} mapping")

    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        raise ValueError(f"{name} is outside the {BOARD_SIZE}x{BOARD_SIZE} board")
    return (x, y)


@dataclass(frozen=True, slots=True)
class Wall:
    """A canonical wall slot.

    For H walls, ``(x1, y1)`` and ``(x2, y2)`` are ``(x, y)`` and
    ``(x+1, y)``.  For V walls they are ``(x, y)`` and ``(x, y+1)``.
    Endpoints are normalized in ``__post_init__`` so equivalent reversed
    inputs compare equal.
    """

    x1: int
    y1: int
    x2: int
    y2: int
    orientation: str

    def __post_init__(self) -> None:
        x1 = _as_int(self.x1, "wall.x1")
        y1 = _as_int(self.y1, "wall.y1")
        x2 = _as_int(self.x2, "wall.x2")
        y2 = _as_int(self.y2, "wall.y2")
        orientation = str(self.orientation).upper()

        if orientation == "H":
            if y1 != y2 or abs(x2 - x1) != 1:
                raise ValueError("an H wall must span two adjacent x coordinates")
            x1 = min(x1, x2)
            x2 = x1 + 1
        elif orientation == "V":
            if x1 != x2 or abs(y2 - y1) != 1:
                raise ValueError("a V wall must span two adjacent y coordinates")
            y1 = min(y1, y2)
            y2 = y1 + 1
        else:
            raise ValueError("wall orientation must be 'H' or 'V'")

        if not (
            0 <= x1 < WALL_GRID_SIZE
            and 0 <= y1 < WALL_GRID_SIZE
            and 0 <= x2 < BOARD_SIZE
            and 0 <= y2 < BOARD_SIZE
        ):
            raise ValueError("wall is outside the 8x8 wall-slot grid")

        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y2", y2)
        object.__setattr__(self, "orientation", orientation)

    @classmethod
    def from_action(cls, action: str) -> "Wall":
        parsed = parse_action(action)
        if parsed[0] not in ("H", "V"):
            raise ValueError(f"{action!r} is not a wall action")
        _, x, y = parsed
        if parsed[0] == "H":
            return cls(x, y, x + 1, y, "H")
        return cls(x, y, x, y + 1, "V")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Wall":
        if not isinstance(data, Mapping):
            raise ValueError("wall data must be a mapping")
        orientation = str(data.get("orientation", "")).upper()
        if "x1" not in data or "y1" not in data:
            raise ValueError("wall data must contain x1 and y1")
        x1 = _as_int(data["x1"], "wall.x1")
        y1 = _as_int(data["y1"], "wall.y1")
        if "x2" in data and "y2" in data:
            x2 = _as_int(data["x2"], "wall.x2")
            y2 = _as_int(data["y2"], "wall.y2")
        elif orientation == "H":
            x2, y2 = x1 + 1, y1
        elif orientation == "V":
            x2, y2 = x1, y1 + 1
        else:
            raise ValueError("wall data needs x2/y2 or a valid orientation")
        return cls(x1, y1, x2, y2, orientation)

    def to_action(self) -> str:
        return f"{self.orientation}:{self.x1}:{self.y1}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "orientation": self.orientation,
        }


def parse_action(action: str) -> tuple[str, Union[str, int], Optional[int]]:
    """Parse a canonical action string.

    Movement actions return ``("M", direction, None)``; wall actions return
    ``(orientation, x, y)``.  Coordinates are syntactically parsed here and
    range-checked when converted to an indexed action or a :class:`Wall`.
    """

    if not isinstance(action, str):
        raise ValueError("action must be a string")
    parts = action.split(":")
    if len(parts) == 2 and parts[0] == "M" and parts[1] in _DIRECTION_DELTAS:
        return ("M", parts[1], None)
    if (
        len(parts) == 3
        and parts[0] in ("H", "V")
        and re.fullmatch(r"[0-9]+", parts[1])
        and re.fullmatch(r"[0-9]+", parts[2])
    ):
        return (parts[0], int(parts[1]), int(parts[2]))
    raise ValueError(f"invalid action syntax: {action!r}")


def action_to_index(action: str) -> int:
    """Return the fixed 0..131 index for a canonical action string."""

    if not isinstance(action, str) or action not in ACTION_TO_INDEX:
        raise ValueError(f"action is not in the fixed action space: {action!r}")
    return ACTION_TO_INDEX[action]


def index_to_action(index: int) -> str:
    """Return the canonical action string for a fixed action index."""

    if isinstance(index, bool) or not isinstance(index, Integral):
        raise ValueError("action index must be an integer")
    index = int(index)
    if not 0 <= index < ACTION_SPACE_SIZE:
        raise ValueError(f"action index must be in [0, {ACTION_SPACE_SIZE})")
    return ALL_ACTIONS[index]


def _normalize_action(action: Action) -> str:
    if isinstance(action, bool):
        raise ValueError("action must be a string or an action index")
    if isinstance(action, Integral):
        return index_to_action(int(action))
    if not isinstance(action, str):
        raise ValueError("action must be a string or an action index")

    parsed = parse_action(action)
    if parsed[0] == "M":
        canonical = f"M:{parsed[1]}"
    else:
        canonical = f"{parsed[0]}:{parsed[1]}:{parsed[2]}"
    if canonical != action:
        raise ValueError(f"action is not canonical: {action!r}")
    # This also enforces the 0..7 wall-slot range.
    action_to_index(canonical)
    return canonical


def wall_conflicts(first: Wall, second: Wall) -> bool:
    """Return whether two valid walls overlap or geometrically cross.

    Walls that merely touch at an endpoint are allowed.  Parallel walls
    overlap when they share a unit segment.  Perpendicular walls cross when
    both segments contain the intersection in their interiors.
    """

    if not isinstance(first, Wall) or not isinstance(second, Wall):
        raise TypeError("wall_conflicts expects Wall instances")

    if first.orientation == second.orientation:
        if first.orientation == "H":
            return first.y1 == second.y1 and max(first.x1, second.x1) < min(
                first.x1 + 2, second.x1 + 2
            )
        return first.x1 == second.x1 and max(first.y1, second.y1) < min(
            first.y1 + 2, second.y1 + 2
        )

    horizontal = first if first.orientation == "H" else second
    vertical = first if first.orientation == "V" else second
    horizontal_y = horizontal.y1 + 1
    vertical_x = vertical.x1 + 1
    return (
        horizontal.x1 < vertical_x < horizontal.x1 + 2
        and vertical.y1 < horizontal_y < vertical.y1 + 2
    )


# A descriptive alias that reads naturally in callers.
walls_conflict = wall_conflicts


def _coerce_wall(value: Any) -> Wall:
    if isinstance(value, Wall):
        return value
    if isinstance(value, str):
        return Wall.from_action(value)
    if isinstance(value, Mapping):
        return Wall.from_dict(value)
    raise ValueError("wall must be a Wall, wall action, or wall mapping")


def wall_blocks_edge(wall: Wall, first: Position, second: Position) -> bool:
    """Return whether ``wall`` blocks one orthogonal board edge."""

    first = _coerce_position(first, "first")
    second = _coerce_position(second, "second")
    if abs(first[0] - second[0]) + abs(first[1] - second[1]) != 1:
        raise ValueError("edge endpoints must be orthogonally adjacent")

    if first[0] == second[0]:
        boundary_y = min(first[1], second[1])
        return (
            wall.orientation == "H"
            and wall.y1 == boundary_y
            and wall.x1 <= first[0] <= wall.x1 + 1
        )

    boundary_x = min(first[0], second[0])
    return (
        wall.orientation == "V"
        and wall.x1 == boundary_x
        and wall.y1 <= first[1] <= wall.y1 + 1
    )


def _edge_is_open(first: Position, second: Position, walls: Iterable[Wall]) -> bool:
    return not any(wall_blocks_edge(wall, first, second) for wall in walls)


def _validate_player(player: int) -> int:
    if isinstance(player, bool) or not isinstance(player, Integral):
        raise ValueError("player must be 1 or 2")
    player = int(player)
    if player not in PLAYERS:
        raise ValueError("player must be 1 or 2")
    return player


def _coerce_positions(value: Any) -> tuple[Position, Position]:
    if isinstance(value, Mapping):
        candidates = []
        for key in (1, "1", "p1", "P1", "player1", "player_1"):
            if key in value:
                candidates.append(value[key])
                break
        for key in (2, "2", "p2", "P2", "player2", "player_2"):
            if key in value:
                candidates.append(value[key])
                break
        if len(candidates) != 2:
            raise ValueError("player_positions must contain players 1 and 2")
        values = candidates
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError("player_positions must contain two positions")
        values = value
    else:
        raise ValueError("player_positions must be a two-item sequence or mapping")
    positions = (
        _coerce_position(values[0], "player 1 position"),
        _coerce_position(values[1], "player 2 position"),
    )
    if positions[0] == positions[1]:
        raise ValueError("the two players cannot occupy the same square")
    return positions


def _coerce_remaining_walls(value: Any) -> tuple[int, int]:
    if isinstance(value, Mapping):
        values = []
        for key in (1, "1", "p1", "P1", "player1", "player_1"):
            if key in value:
                values.append(value[key])
                break
        for key in (2, "2", "p2", "P2", "player2", "player_2"):
            if key in value:
                values.append(value[key])
                break
        if len(values) != 2:
            raise ValueError("remaining_walls must contain players 1 and 2")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError("remaining_walls must contain two values")
        values = value
    else:
        raise ValueError("remaining_walls must be a two-item sequence or mapping")

    remaining = tuple(_as_int(item, "remaining wall count") for item in values)
    if any(count < 0 or count > WALLS_PER_PLAYER for count in remaining):
        raise ValueError(f"remaining wall counts must be in [0, {WALLS_PER_PLAYER}]")
    return (remaining[0], remaining[1])


def _coerce_walls(value: Any) -> tuple[Wall, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("walls must be a sequence")
    walls = tuple(_coerce_wall(item) for item in value)
    for index, first in enumerate(walls):
        for second in walls[index + 1 :]:
            if wall_conflicts(first, second):
                raise ValueError("walls may not overlap or cross")
    return walls


def _has_path(start: Position, player: int, walls: Iterable[Wall]) -> bool:
    goal_row = 0 if player == 1 else BOARD_SIZE - 1
    queue = deque([start])
    visited = {start}

    while queue:
        current = queue.popleft()
        if current[1] == goal_row:
            return True
        x, y = current
        for dx, dy in _DIRECTION_DELTAS.values():
            neighbor = (x + dx, y + dy)
            if not (0 <= neighbor[0] < BOARD_SIZE and 0 <= neighbor[1] < BOARD_SIZE):
                continue
            if neighbor in visited or not _edge_is_open(current, neighbor, walls):
                continue
            visited.add(neighbor)
            queue.append(neighbor)
    return False


def _validate_state_components(
    current_player: int,
    positions: tuple[Position, Position],
    walls: tuple[Wall, ...],
    remaining_walls: tuple[int, int],
    *,
    require_paths: bool,
) -> None:
    """Validate already-normalized state components.

    The constructor performs structural, resource, and reachability
    validation so every ``GameState`` is safe to use as a reference state.
    ``require_paths=False`` is reserved for canonicalization of a temporary
    wall layout before it is committed as a state.
    """

    try:
        _validate_player(current_player)
    except ValueError as exc:
        raise StateValidationError(str(exc)) from exc

    if len(positions) != len(PLAYERS) or positions[0] == positions[1]:
        raise StateValidationError("player positions must be two distinct squares")
    if len(walls) > 2 * WALLS_PER_PLAYER:
        raise StateValidationError("a state cannot contain more than 20 walls")
    if len(remaining_walls) != len(PLAYERS):
        raise StateValidationError("remaining_walls must contain two values")

    # Wall ownership is deliberately not part of the frozen Wall record.  The
    # only ownership-independent budget invariant is therefore total walls
    # placed plus both remaining inventories equals 20.
    if len(walls) + sum(remaining_walls) != 2 * WALLS_PER_PLAYER:
        raise StateValidationError(
            "wall count is inconsistent with the two remaining inventories"
        )

    p1_at_goal = positions[0][1] == 0
    p2_at_goal = positions[1][1] == BOARD_SIZE - 1
    if p1_at_goal and p2_at_goal:
        raise StateValidationError("both players cannot have won in one state")

    if require_paths:
        if not _has_path(positions[0], 1, walls):
            raise StateValidationError("player 1 has no path to the target row")
        if not _has_path(positions[1], 2, walls):
            raise StateValidationError("player 2 has no path to the target row")


def _move_destination(
    position: Position,
    opponent: Position,
    direction: str,
    walls: Iterable[Wall],
) -> Optional[Position]:
    if direction not in _DIRECTION_DELTAS:
        raise ValueError(f"unknown direction: {direction!r}")
    dx, dy = _DIRECTION_DELTAS[direction]
    adjacent = (position[0] + dx, position[1] + dy)
    if not (0 <= adjacent[0] < BOARD_SIZE and 0 <= adjacent[1] < BOARD_SIZE):
        return None
    if not _edge_is_open(position, adjacent, walls):
        return None
    if adjacent != opponent:
        return adjacent

    # Straight jump only.  If the square immediately beyond the opponent is
    # unavailable, this direction is illegal; no diagonal alternatives are
    # generated.
    beyond = (adjacent[0] + dx, adjacent[1] + dy)
    if not (0 <= beyond[0] < BOARD_SIZE and 0 <= beyond[1] < BOARD_SIZE):
        return None
    if not _edge_is_open(adjacent, beyond, walls):
        return None
    return beyond


@dataclass(frozen=True, slots=True)
class GameState:
    """Immutable state of a Quoridor game.

    ``player_positions`` and ``remaining_walls`` are stored internally as
    tuples, and ``walls`` as a tuple of :class:`Wall` objects.  Public
    operations never mutate a state; :meth:`apply_action` returns a new one.
    """

    current_player: int = 1
    player_positions: tuple[Position, Position] = ((4, 8), (4, 0))
    walls: tuple[Wall, ...] = ()
    remaining_walls: tuple[int, int] = (WALLS_PER_PLAYER, WALLS_PER_PLAYER)

    def __post_init__(self) -> None:
        current_player = _validate_player(self.current_player)
        positions = _coerce_positions(self.player_positions)
        walls = _coerce_walls(self.walls)
        remaining_walls = _coerce_remaining_walls(self.remaining_walls)
        _validate_state_components(
            current_player,
            positions,
            walls,
            remaining_walls,
            require_paths=True,
        )
        object.__setattr__(self, "current_player", current_player)
        object.__setattr__(self, "player_positions", positions)
        object.__setattr__(self, "walls", walls)
        object.__setattr__(self, "remaining_walls", remaining_walls)

    @classmethod
    def initial(cls) -> "GameState":
        return cls()

    @property
    def winner(self) -> Optional[int]:
        """The winning player, or None while neither goal row is reached."""

        if self.player_positions[0][1] == 0:
            return 1
        if self.player_positions[1][1] == BOARD_SIZE - 1:
            return 2
        return None

    @property
    def is_terminal(self) -> bool:
        return self.winner is not None

    @property
    def game_over(self) -> bool:
        return self.is_terminal

    # CamelCase aliases make the state convenient to consume from code that
    # mirrors the browser implementation, while the canonical Python fields
    # remain snake_case.
    @property
    def currentPlayer(self) -> int:  # noqa: N802 - compatibility alias
        return self.current_player

    @property
    def playerPositions(self) -> tuple[Position, Position]:  # noqa: N802
        return self.player_positions

    @property
    def remainingWalls(self) -> tuple[int, int]:  # noqa: N802
        return self.remaining_walls

    def copy(self) -> "GameState":
        """Return an equivalent state; immutable states can safely share self."""

        return self

    clone = copy

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snake_case representation."""

        return {
            "current_player": self.current_player,
            "player_positions": [
                {"x": position[0], "y": position[1]}
                for position in self.player_positions
            ],
            "walls": [wall.to_dict() for wall in self.walls],
            "remaining_walls": list(self.remaining_walls),
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GameState":
        """Reconstruct a state from :meth:`to_dict` output.

        Both snake_case and the browser-oriented camelCase field names are
        accepted for the four state fields.  The winner is derived from pawn
        positions, so a stale serialized winner cannot corrupt the state.
        """

        if isinstance(data, GameState):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("state data must be a mapping")

        def first(*keys: str, default: Any = None) -> Any:
            for key in keys:
                if key in data:
                    return data[key]
            return default

        return cls(
            current_player=first("current_player", "currentPlayer", default=1),
            player_positions=first(
                "player_positions", "playerPositions", default=((4, 8), (4, 0))
            ),
            walls=first("walls", default=()),
            remaining_walls=first(
                "remaining_walls", "remainingWalls", default=(10, 10)
            ),
        )

    def validate(self, *, require_paths: bool = True) -> None:
        """Validate this state against the frozen reference-state contract.

        ``require_paths`` defaults to ``True`` for callers validating an
        externally supplied position.  Internal wall legality checks use the
        lower-level BFS directly because a candidate wall is evaluated before
        it becomes a state.
        """

        _validate_state_components(
            self.current_player,
            self.player_positions,
            self.walls,
            self.remaining_walls,
            require_paths=require_paths,
        )

    @property
    def state_hash(self) -> str:
        """Return the canonical SHA-256 identity of this state."""

        return canonical_state_hash(self)

    @property
    def canonical_hash(self) -> str:
        """Compatibility alias for :attr:`state_hash`."""

        return self.state_hash

    def canonical_dict(self) -> dict[str, Any]:
        """Return the insertion-order-independent state representation."""

        return canonical_state_dict(self)

    def canonical_json(self) -> str:
        """Return the canonical JSON bytes represented as a text string."""

        return canonical_state_json(self)

    def has_path(self, player: int) -> bool:
        """Return whether ``player`` can still reach its target row."""

        player = _validate_player(player)
        return _has_path(self.player_positions[player - 1], player, self.walls)

    # Alias matching the camelCase name often used in browser rule code.
    hasPath = has_path

    def edge_blocked(self, first: Position, second: Position) -> bool:
        """Return whether any wall in this state blocks an adjacent edge."""

        return any(wall_blocks_edge(wall, first, second) for wall in self.walls)

    def destination_for_move(self, player: int, direction: str) -> Optional[Position]:
        """Return the destination for a legal move, otherwise None."""

        player = _validate_player(player)
        if self.is_terminal:
            return None
        return _move_destination(
            self.player_positions[player - 1],
            self.player_positions[1 if player == 1 else 0],
            direction,
            self.walls,
        )

    def legal_moves(self, player: Optional[int] = None) -> tuple[str, ...]:
        """Return legal movement action strings in fixed direction order."""

        if player is None:
            player = self.current_player
        player = _validate_player(player)
        if self.is_terminal:
            return ()
        return tuple(
            f"M:{direction}"
            for direction in _DIRECTION_DELTAS
            if self.destination_for_move(player, direction) is not None
        )

    def _legal_wall(self, player: int, wall: Wall) -> bool:
        if self.is_terminal or self.remaining_walls[player - 1] <= 0:
            return False
        if any(wall_conflicts(wall, existing) for existing in self.walls):
            return False

        candidate_walls = self.walls + (wall,)
        return _has_path(self.player_positions[0], 1, candidate_walls) and _has_path(
            self.player_positions[1], 2, candidate_walls
        )

    def is_legal_wall(self, wall: Any, player: Optional[int] = None) -> bool:
        """Return whether a wall can be placed by the selected player."""

        if player is None:
            player = self.current_player
        try:
            player = _validate_player(player)
            wall = _coerce_wall(wall)
        except (TypeError, ValueError):
            return False
        return self._legal_wall(player, wall)

    def legal_wall_actions(self, player: Optional[int] = None) -> tuple[str, ...]:
        """Return legal wall actions in the fixed H-then-V action order."""

        if player is None:
            player = self.current_player
        player = _validate_player(player)
        if self.is_terminal or self.remaining_walls[player - 1] <= 0:
            return ()

        legal = []
        for action in HORIZONTAL_WALL_ACTIONS + VERTICAL_WALL_ACTIONS:
            wall = Wall.from_action(action)
            if self._legal_wall(player, wall):
                legal.append(action)
        return tuple(legal)

    def legal_actions(self) -> tuple[str, ...]:
        """Return all legal actions for ``current_player``.

        The order is movement actions first, followed by the fixed H/V wall
        mapping.  This is deterministic and directly usable as policy-logit
        ordering.
        """

        if self.is_terminal:
            return ()
        return self.legal_moves() + self.legal_wall_actions()

    get_legal_actions = legal_actions

    def is_legal_action(self, action: Action) -> bool:
        try:
            canonical = _normalize_action(action)
            parsed = parse_action(canonical)
        except (TypeError, ValueError):
            return False

        if self.is_terminal:
            return False
        if parsed[0] == "M":
            return self.destination_for_move(self.current_player, str(parsed[1])) is not None
        wall = Wall.from_action(canonical)
        return self._legal_wall(self.current_player, wall)

    def apply_action(self, action: Action) -> "GameState":
        """Apply one legal action and return a new immutable state.

        ``IllegalActionError`` is raised for malformed or illegal actions, and
        the original state is never changed.
        """

        try:
            canonical = _normalize_action(action)
        except (TypeError, ValueError) as exc:
            raise IllegalActionError(str(exc)) from exc

        if not self.is_legal_action(canonical):
            raise IllegalActionError(
                f"illegal action {canonical!r} for player {self.current_player}"
            )

        parsed = parse_action(canonical)
        player = self.current_player
        positions = list(self.player_positions)
        remaining = list(self.remaining_walls)

        if parsed[0] == "M":
            destination = self.destination_for_move(player, str(parsed[1]))
            # is_legal_action above guarantees a destination.
            assert destination is not None
            positions[player - 1] = destination
            next_player = player if self._would_win(player, destination) else 3 - player
            return GameState(
                current_player=next_player,
                player_positions=tuple(positions),
                walls=self.walls,
                remaining_walls=self.remaining_walls,
            )

        wall = Wall.from_action(canonical)
        remaining[player - 1] -= 1
        return GameState(
            current_player=3 - player,
            player_positions=self.player_positions,
            walls=self.walls + (wall,),
            remaining_walls=tuple(remaining),
        )

    def apply_actions(self, actions: Iterable[Action]) -> "GameState":
        """Apply a sequence of actions, returning the final state."""

        state = self
        for action in actions:
            state = state.apply_action(action)
        return state

    @staticmethod
    def _would_win(player: int, destination: Position) -> bool:
        return destination[1] == (0 if player == 1 else BOARD_SIZE - 1)

    def encode_planes(self):
        """Encode the state as a ``(7, 9, 9)`` NumPy float32 tensor.

        Plane meanings are fixed and absolute (not from the current player's
        perspective):

        0. player 1 pawn one-hot;
        1. player 2 pawn one-hot;
        2. horizontal wall anchors at ``[y, x]``;
        3. vertical wall anchors at ``[y, x]``;
        4. all ones when player 1 is to move, otherwise all zeros;
        5. player 1 remaining-wall count, normalized by 10, broadcast spatially;
        6. player 2 remaining-wall count, normalized by 10, broadcast spatially.

        Wall anchors use only the top-left 8x8 portion of their 9x9 planes;
        the final row and column remain zero padding.
        """

        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError("encode_planes requires NumPy") from exc

        planes = np.zeros((7, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        p1_x, p1_y = self.player_positions[0]
        p2_x, p2_y = self.player_positions[1]
        planes[0, p1_y, p1_x] = 1.0
        planes[1, p2_y, p2_x] = 1.0

        for wall in self.walls:
            plane = 2 if wall.orientation == "H" else 3
            planes[plane, wall.y1, wall.x1] = 1.0

        planes[4, :, :] = float(self.current_player == 1)
        planes[5, :, :] = self.remaining_walls[0] / WALLS_PER_PLAYER
        planes[6, :, :] = self.remaining_walls[1] / WALLS_PER_PLAYER
        return planes


def validate_state(
    state: GameState | Mapping[str, Any], *, require_paths: bool = True
) -> GameState:
    """Validate and return a reference state.

    Mapping inputs are decoded through :meth:`GameState.from_dict`; a
    ``GameState`` input is checked in place.  The default checks both players'
    reachability.  Set ``require_paths=False`` only for tools that need to
    inspect or hash a structurally valid temporary wall layout.
    """

    if isinstance(state, GameState):
        checked = state
    elif isinstance(state, Mapping):
        checked = GameState.from_dict(state)
    else:
        raise StateValidationError("state must be a GameState or mapping")
    checked.validate(require_paths=require_paths)
    return checked


def canonical_state_dict(state: GameState | Mapping[str, Any]) -> dict[str, Any]:
    """Return the frozen JSON-compatible representation used for hashing.

    The winner is derived from pawn positions and is intentionally omitted.
    Walls are normalized to their canonical endpoint form and sorted by
    orientation and slot, so insertion order cannot affect the result.
    """

    checked = validate_state(state, require_paths=False)
    walls = sorted(
        (wall.to_dict() for wall in checked.walls),
        key=lambda wall: (
            wall["orientation"],
            wall["x1"],
            wall["y1"],
            wall["x2"],
            wall["y2"],
        ),
    )
    return {
        "current_player": checked.current_player,
        "player_positions": [
            {"x": position[0], "y": position[1]}
            for position in checked.player_positions
        ],
        "walls": walls,
        "remaining_walls": list(checked.remaining_walls),
    }


def canonical_state_json(state: GameState | Mapping[str, Any]) -> str:
    """Serialize a state with deterministic JSON formatting."""

    return json.dumps(
        canonical_state_dict(state),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_state_hash(state: GameState | Mapping[str, Any]) -> str:
    """Return ``sha256:<64 lowercase hex digits>`` for a canonical state."""

    digest = hashlib.sha256(canonical_state_json(state).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


# Short aliases for callers that use the term state hash rather than the
# serialization-specific name.  Keep the canonical function as the public
# implementation so all consumers share exactly one algorithm.
state_hash = canonical_state_hash
state_sha256 = canonical_state_hash


def initial_state() -> GameState:
    """Convenience constructor for a fresh game."""

    return GameState.initial()


def has_path(state: GameState, player: int) -> bool:
    """Module-level wrapper for :meth:`GameState.has_path`."""

    return state.has_path(player)


def legal_actions(state: GameState) -> tuple[str, ...]:
    """Module-level wrapper for :meth:`GameState.legal_actions`."""

    return state.legal_actions()


def is_legal_action(state: GameState, action: Action) -> bool:
    """Module-level wrapper for :meth:`GameState.is_legal_action`."""

    return state.is_legal_action(action)


def apply_action(state: GameState, action: Action) -> GameState:
    """Module-level wrapper for :meth:`GameState.apply_action`."""

    return state.apply_action(action)


__all__ = [
    "ACTION_SPACE_SIZE",
    "ACTION_SPACE_VERSION",
    "ACTION_TO_INDEX",
    "ALL_ACTIONS",
    "BOARD_SIZE",
    "ENCODING_VERSION",
    "HORIZONTAL_WALL_ACTIONS",
    "IllegalActionError",
    "MOVE_ACTIONS",
    "Position",
    "RULESET_VERSION",
    "SAMPLE_SCHEMA_VERSION",
    "StateValidationError",
    "VERTICAL_WALL_ACTIONS",
    "WALLS_PER_PLAYER",
    "Wall",
    "GameState",
    "action_to_index",
    "apply_action",
    "canonical_state_dict",
    "canonical_state_hash",
    "canonical_state_json",
    "has_path",
    "index_to_action",
    "initial_state",
    "is_legal_action",
    "legal_actions",
    "parse_action",
    "state_hash",
    "state_sha256",
    "validate_state",
    "wall_blocks_edge",
    "wall_conflicts",
    "walls_conflict",
]
