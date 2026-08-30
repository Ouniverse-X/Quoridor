"""Fast, immutable Quoridor rules engine.

This module is the search-oriented counterpart of :mod:`ai.quoridor_engine`.
The reference engine intentionally favors readability and validates walls by
constructing ``Wall`` objects.  MCTS needs to inspect the same 128 wall
actions many times, so this implementation stores the 8x8 horizontal and
vertical wall grids as two 64-bit integers and checks graph edges directly.

The public action contract is unchanged:

* indices 0..3 are ``M:U``, ``M:R``, ``M:D``, ``M:L``;
* indices 4..67 are horizontal wall slots in row-major order;
* indices 68..131 are vertical wall slots in row-major order.

The rule set is ``straight-jump-v1``.  No diagonal jump is generated.
Only the constructor/conversion paths create reference ``Wall`` objects;
candidate wall checks in ``legal_action_indices`` and ``apply_action`` use
integer masks exclusively.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any, Iterable, Optional

from .quoridor_engine import (
    GameState,
    IllegalActionError,
    StateValidationError,
    Wall,
)
from .spec import (
    ACTION_SPACE_SIZE,
    ACTION_SPACE_VERSION,
    ACTION_TO_INDEX,
    ALL_ACTIONS,
    BOARD_SIZE,
    HORIZONTAL_WALL_ACTIONS,
    MOVE_ACTIONS,
    RULESET_VERSION,
    VERTICAL_WALL_ACTIONS,
    WALL_GRID_SIZE,
    WALLS_PER_PLAYER,
)


_CELL_COUNT = BOARD_SIZE * BOARD_SIZE
_WALL_SLOT_COUNT = WALL_GRID_SIZE * WALL_GRID_SIZE
_ALL_WALL_BITS = (1 << _WALL_SLOT_COUNT) - 1
_DIRECTIONS = ("U", "R", "D", "L")
_DIRECTION_DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))
_DIRECTION_TO_INDEX = {direction: index for index, direction in enumerate(_DIRECTIONS)}
_GOAL_MASKS = (
    sum(1 << x for x in range(BOARD_SIZE)),
    sum(1 << (BOARD_SIZE * (BOARD_SIZE - 1) + x) for x in range(BOARD_SIZE)),
)


def _cell_index(x: int, y: int) -> int:
    return y * BOARD_SIZE + x


def _cell_position(index: int) -> tuple[int, int]:
    return (index % BOARD_SIZE, index // BOARD_SIZE)


def _coerce_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _coerce_player(player: Any) -> int:
    player = _coerce_int(player, "player")
    if player not in (1, 2):
        raise ValueError("player must be 1 or 2")
    return player


def _coerce_position(value: Any, name: str) -> tuple[int, int]:
    if isinstance(value, Mapping):
        if "x" not in value or "y" not in value:
            raise ValueError(f"{name} must contain x and y")
        x = _coerce_int(value["x"], f"{name}.x")
        y = _coerce_int(value["y"], f"{name}.y")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError(f"{name} must contain two coordinates")
        x = _coerce_int(value[0], f"{name}.x")
        y = _coerce_int(value[1], f"{name}.y")
    else:
        raise ValueError(f"{name} must be a coordinate pair")
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        raise ValueError(f"{name} is outside the {BOARD_SIZE}x{BOARD_SIZE} board")
    return (x, y)


def _coerce_positions(value: Any) -> tuple[tuple[int, int], tuple[int, int]]:
    if isinstance(value, Mapping):
        values = []
        for keys in ((1, "1", "p1", "P1", "player1", "player_1"),
                     (2, "2", "p2", "P2", "player2", "player_2")):
            for key in keys:
                if key in value:
                    values.append(value[key])
                    break
        if len(values) != 2:
            raise ValueError("player_positions must contain players 1 and 2")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError("player_positions must contain two positions")
        values = value
    else:
        raise ValueError("player_positions must contain two positions")

    positions = (
        _coerce_position(values[0], "player 1 position"),
        _coerce_position(values[1], "player 2 position"),
    )
    if positions[0] == positions[1]:
        raise ValueError("the two players cannot occupy the same square")
    return positions


def _coerce_remaining(value: Any) -> tuple[int, int]:
    if isinstance(value, Mapping):
        values = []
        for keys in ((1, "1", "p1", "P1", "player1", "player_1"),
                     (2, "2", "p2", "P2", "player2", "player_2")):
            for key in keys:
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
        raise ValueError("remaining_walls must contain two values")

    remaining = (
        _coerce_int(values[0], "remaining_walls[0]"),
        _coerce_int(values[1], "remaining_walls[1]"),
    )
    if any(count < 0 or count > WALLS_PER_PLAYER for count in remaining):
        raise ValueError(f"remaining wall counts must be in [0, {WALLS_PER_PLAYER}]")
    return remaining


def _wall_bit(slot: int) -> int:
    return 1 << slot


def _wall_slot_from_wall(wall: Any) -> int:
    """Convert a reference wall/string/mapping to a compact slot index."""

    if isinstance(wall, Wall):
        normalized = wall
    elif isinstance(wall, str):
        normalized = Wall.from_action(wall)
    elif isinstance(wall, Mapping):
        normalized = Wall.from_dict(wall)
    else:
        raise ValueError("wall must be a Wall, wall action, or wall mapping")

    if normalized.orientation == "H":
        return normalized.y1 * WALL_GRID_SIZE + normalized.x1
    return _WALL_SLOT_COUNT + normalized.y1 * WALL_GRID_SIZE + normalized.x1


def _slot_to_action(slot: int) -> str:
    if not 0 <= slot < 2 * _WALL_SLOT_COUNT:
        raise ValueError("wall slot is outside the fixed wall space")
    if slot < _WALL_SLOT_COUNT:
        return HORIZONTAL_WALL_ACTIONS[slot]
    return VERTICAL_WALL_ACTIONS[slot - _WALL_SLOT_COUNT]


def _wall_masks_from_values(walls: Any) -> tuple[int, int, tuple[int, ...]]:
    if isinstance(walls, (str, bytes)) or not isinstance(walls, Sequence):
        raise ValueError("walls must be a sequence")

    horizontal = 0
    vertical = 0
    order = []
    for value in walls:
        slot = _wall_slot_from_wall(value)
        bit = _wall_bit(slot % _WALL_SLOT_COUNT)
        if slot < _WALL_SLOT_COUNT:
            if horizontal & bit:
                raise ValueError("walls may not contain duplicates")
            horizontal |= bit
        else:
            if vertical & bit:
                raise ValueError("walls may not contain duplicates")
            vertical |= bit
        order.append(slot)
    return horizontal, vertical, tuple(order)


def _wall_layout_is_valid(horizontal: int, vertical: int) -> bool:
    """Check all overlap/crossing constraints without constructing walls."""

    if horizontal < 0 or vertical < 0:
        return False
    if horizontal & ~_ALL_WALL_BITS or vertical & ~_ALL_WALL_BITS:
        return False

    # Two horizontal slots in one row overlap if their x coordinates differ
    # by one.  The same rule applies to vertical slots in one column.
    for y in range(WALL_GRID_SIZE):
        row = (horizontal >> (y * WALL_GRID_SIZE)) & ((1 << WALL_GRID_SIZE) - 1)
        if row & (row << 1):
            return False
    for x in range(WALL_GRID_SIZE):
        column = 0
        for y in range(WALL_GRID_SIZE):
            if vertical & _wall_bit(y * WALL_GRID_SIZE + x):
                column |= 1 << y
        if column & (column << 1):
            return False

    # H:x:y and V:x:y cross at the center of their two-cell spans.
    return not (horizontal & vertical)


def _build_move_edges() -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Precompute (neighbor, horizontal-mask, vertical-mask) for each edge."""

    all_edges = []
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            cell_edges = []
            for dx, dy in _DIRECTION_DELTAS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE):
                    cell_edges.append((-1, 0, 0))
                    continue

                horizontal = 0
                vertical = 0
                if x == nx:
                    boundary_y = min(y, ny)
                    if x < WALL_GRID_SIZE:
                        horizontal |= _wall_bit(boundary_y * WALL_GRID_SIZE + x)
                    if x > 0:
                        horizontal |= _wall_bit(boundary_y * WALL_GRID_SIZE + x - 1)
                else:
                    boundary_x = min(x, nx)
                    if y < WALL_GRID_SIZE:
                        vertical |= _wall_bit(y * WALL_GRID_SIZE + boundary_x)
                    if y > 0:
                        vertical |= _wall_bit((y - 1) * WALL_GRID_SIZE + boundary_x)
                cell_edges.append((_cell_index(nx, ny), horizontal, vertical))
            all_edges.append(tuple(cell_edges))
    return tuple(all_edges)


def _build_wall_conflicts() -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Precompute existing-wall masks that make each candidate illegal."""

    horizontal_conflicts = []
    vertical_conflicts = []
    for slot in range(_WALL_SLOT_COUNT):
        x = slot % WALL_GRID_SIZE
        y = slot // WALL_GRID_SIZE

        horizontal_mask = 0
        for other_x in (x - 1, x, x + 1):
            if 0 <= other_x < WALL_GRID_SIZE:
                horizontal_mask |= _wall_bit(y * WALL_GRID_SIZE + other_x)
        # The V slot at the same anchor crosses this H slot.
        horizontal_conflicts.append((horizontal_mask, _wall_bit(slot)))

        vertical_mask = 0
        for other_y in (y - 1, y, y + 1):
            if 0 <= other_y < WALL_GRID_SIZE:
                vertical_mask |= _wall_bit(other_y * WALL_GRID_SIZE + x)
        # The H slot at the same anchor crosses this V slot.
        vertical_conflicts.append((_wall_bit(slot), vertical_mask))
    return tuple(horizontal_conflicts), tuple(vertical_conflicts)


_MOVE_EDGES = _build_move_edges()
_HORIZONTAL_CONFLICTS, _VERTICAL_CONFLICTS = _build_wall_conflicts()


def _edge_open(cell: int, direction: int, horizontal: int, vertical: int) -> bool:
    neighbor, horizontal_mask, vertical_mask = _MOVE_EDGES[cell][direction]
    return neighbor >= 0 and not (
        (horizontal & horizontal_mask) or (vertical & vertical_mask)
    )


def _has_path(start: int, player: int, horizontal: int, vertical: int) -> bool:
    """Fast BFS over integer cells and precomputed wall-edge masks."""

    goal_mask = _GOAL_MASKS[player - 1]
    queue = [start]
    head = 0
    visited = _wall_bit(start)  # The board has 81 cells; Python ints are fine.

    while head < len(queue):
        cell = queue[head]
        head += 1
        if _wall_bit(cell) & goal_mask:
            return True
        for direction in range(4):
            neighbor, horizontal_mask, vertical_mask = _MOVE_EDGES[cell][direction]
            if neighbor < 0:
                continue
            neighbor_bit = _wall_bit(neighbor)
            if visited & neighbor_bit:
                continue
            if (horizontal & horizontal_mask) or (vertical & vertical_mask):
                continue
            visited |= neighbor_bit
            queue.append(neighbor)
    return False


def _validate_raw_state(
    current_player: int,
    p1: int,
    p2: int,
    horizontal: int,
    vertical: int,
    remaining: tuple[int, int],
    wall_order: tuple[int, ...],
    *,
    require_paths: bool,
) -> None:
    try:
        _coerce_player(current_player)
    except ValueError as exc:
        raise StateValidationError(str(exc)) from exc

    if not (0 <= p1 < _CELL_COUNT and 0 <= p2 < _CELL_COUNT):
        raise StateValidationError("player positions are outside the board")
    if p1 == p2:
        raise StateValidationError("the two players cannot occupy the same square")
    if len(remaining) != 2 or any(
        count < 0 or count > WALLS_PER_PLAYER for count in remaining
    ):
        raise StateValidationError(
            f"remaining wall counts must be in [0, {WALLS_PER_PLAYER}]"
        )

    placed = horizontal.bit_count() + vertical.bit_count()
    if placed + sum(remaining) != 2 * WALLS_PER_PLAYER:
        raise StateValidationError(
            "wall count is inconsistent with the two remaining inventories"
        )
    if len(wall_order) != placed or len(set(wall_order)) != len(wall_order):
        raise StateValidationError("wall order does not match the wall masks")
    if any(slot < 0 or slot >= 2 * _WALL_SLOT_COUNT for slot in wall_order):
        raise StateValidationError("wall order contains an invalid slot")
    expected_order_mask_h = 0
    expected_order_mask_v = 0
    for slot in wall_order:
        if slot < _WALL_SLOT_COUNT:
            expected_order_mask_h |= _wall_bit(slot)
        else:
            expected_order_mask_v |= _wall_bit(slot - _WALL_SLOT_COUNT)
    if expected_order_mask_h != horizontal or expected_order_mask_v != vertical:
        raise StateValidationError("wall order does not match the wall masks")
    if not _wall_layout_is_valid(horizontal, vertical):
        raise StateValidationError("walls may not overlap or cross")

    p1_y = p1 // BOARD_SIZE
    p2_y = p2 // BOARD_SIZE
    if p1_y == 0 and p2_y == BOARD_SIZE - 1:
        raise StateValidationError("both players cannot have won in one state")
    if require_paths and (
        not _has_path(p1, 1, horizontal, vertical)
        or not _has_path(p2, 2, horizontal, vertical)
    ):
        raise StateValidationError("a player has no path to the target row")


class FastGameState:
    """Immutable bit-mask representation of a reference ``GameState``.

    Public properties intentionally mirror the reference engine.  The hot
    fields are private integers: ``_p1``, ``_p2``, ``_horizontal`` and
    ``_vertical``.  ``_wall_order`` stores compact slot ids only to make a
    round trip preserve the reference wall insertion order; it is not used
    by move, path, or wall legality checks.
    """

    __slots__ = (
        "_current_player",
        "_p1",
        "_p2",
        "_horizontal",
        "_vertical",
        "_remaining",
        "_wall_order",
    )

    def __init__(
        self,
        current_player: int = 1,
        player_positions: Any = ((4, 8), (4, 0)),
        walls: Any = (),
        remaining_walls: Any = (WALLS_PER_PLAYER, WALLS_PER_PLAYER),
    ) -> None:
        current_player = _coerce_player(current_player)
        positions = _coerce_positions(player_positions)
        horizontal, vertical, wall_order = _wall_masks_from_values(walls)
        remaining = _coerce_remaining(remaining_walls)
        _validate_raw_state(
            current_player,
            _cell_index(*positions[0]),
            _cell_index(*positions[1]),
            horizontal,
            vertical,
            remaining,
            wall_order,
            require_paths=True,
        )
        object.__setattr__(self, "_current_player", current_player)
        object.__setattr__(self, "_p1", _cell_index(*positions[0]))
        object.__setattr__(self, "_p2", _cell_index(*positions[1]))
        object.__setattr__(self, "_horizontal", horizontal)
        object.__setattr__(self, "_vertical", vertical)
        object.__setattr__(self, "_remaining", remaining)
        object.__setattr__(self, "_wall_order", wall_order)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FastGameState is immutable")

    @classmethod
    def _from_raw(
        cls,
        current_player: int,
        p1: int,
        p2: int,
        horizontal: int,
        vertical: int,
        remaining: tuple[int, int],
        wall_order: tuple[int, ...],
    ) -> "FastGameState":
        """Create a child from already validated masks without re-running BFS."""

        state = object.__new__(cls)
        object.__setattr__(state, "_current_player", current_player)
        object.__setattr__(state, "_p1", p1)
        object.__setattr__(state, "_p2", p2)
        object.__setattr__(state, "_horizontal", horizontal)
        object.__setattr__(state, "_vertical", vertical)
        object.__setattr__(state, "_remaining", remaining)
        object.__setattr__(state, "_wall_order", wall_order)
        return state

    @classmethod
    def initial(cls) -> "FastGameState":
        return cls()

    @classmethod
    def from_reference(cls, state: GameState | Mapping[str, Any]) -> "FastGameState":
        """Build a fast state from a reference state or its JSON mapping."""

        if isinstance(state, FastGameState):
            return state
        if isinstance(state, GameState):
            reference = state
        elif isinstance(state, Mapping):
            reference = GameState.from_dict(state)
        else:
            raise ValueError("state must be a GameState, FastGameState, or mapping")
        return cls(
            current_player=reference.current_player,
            player_positions=reference.player_positions,
            walls=reference.walls,
            remaining_walls=reference.remaining_walls,
        )

    from_game_state = from_reference

    def to_reference(self) -> GameState:
        """Return an equivalent reference state, preserving wall order."""

        return GameState(
            current_player=self._current_player,
            player_positions=self.player_positions,
            walls=tuple(Wall.from_action(_slot_to_action(slot)) for slot in self._wall_order),
            remaining_walls=self._remaining,
        )

    to_game_state = to_reference

    @property
    def current_player(self) -> int:
        return self._current_player

    @property
    def currentPlayer(self) -> int:  # noqa: N802 - browser compatibility alias
        return self.current_player

    @property
    def player_positions(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return (_cell_position(self._p1), _cell_position(self._p2))

    @property
    def playerPositions(self) -> tuple[tuple[int, int], tuple[int, int]]:  # noqa: N802
        return self.player_positions

    @property
    def remaining_walls(self) -> tuple[int, int]:
        return self._remaining

    @property
    def remainingWalls(self) -> tuple[int, int]:  # noqa: N802
        return self.remaining_walls

    @property
    def horizontal_mask(self) -> int:
        return self._horizontal

    @property
    def vertical_mask(self) -> int:
        return self._vertical

    @property
    def wall_masks(self) -> tuple[int, int]:
        return (self._horizontal, self._vertical)

    @property
    def walls(self) -> tuple[Wall, ...]:
        """Materialize reference walls on demand (never used in hot checks)."""

        return tuple(Wall.from_action(_slot_to_action(slot)) for slot in self._wall_order)

    @property
    def winner(self) -> Optional[int]:
        if self._p1 // BOARD_SIZE == 0:
            return 1
        if self._p2 // BOARD_SIZE == BOARD_SIZE - 1:
            return 2
        return None

    @property
    def is_terminal(self) -> bool:
        return self.winner is not None

    @property
    def game_over(self) -> bool:
        return self.is_terminal

    def copy(self) -> "FastGameState":
        return self

    clone = copy

    def __hash__(self) -> int:
        return hash(
            (
                self._current_player,
                self._p1,
                self._p2,
                self._horizontal,
                self._vertical,
                self._remaining,
                self._wall_order,
            )
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FastGameState):
            return NotImplemented
        return (
            self._current_player == other._current_player
            and self._p1 == other._p1
            and self._p2 == other._p2
            and self._horizontal == other._horizontal
            and self._vertical == other._vertical
            and self._remaining == other._remaining
            and self._wall_order == other._wall_order
        )

    def to_dict(self) -> dict[str, Any]:
        return self.to_reference().to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FastGameState":
        return cls.from_reference(data)

    @property
    def state_hash(self) -> str:
        return self.to_reference().state_hash

    @property
    def canonical_hash(self) -> str:
        return self.state_hash

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_reference().canonical_dict()

    def canonical_json(self) -> str:
        return self.to_reference().canonical_json()

    def validate(self, *, require_paths: bool = True) -> None:
        _validate_raw_state(
            self._current_player,
            self._p1,
            self._p2,
            self._horizontal,
            self._vertical,
            self._remaining,
            self._wall_order,
            require_paths=require_paths,
        )

    def has_path(self, player: int) -> bool:
        player = _coerce_player(player)
        return _has_path(
            self._p1 if player == 1 else self._p2,
            player,
            self._horizontal,
            self._vertical,
        )

    hasPath = has_path

    def edge_blocked(self, first: tuple[int, int], second: tuple[int, int]) -> bool:
        first = _coerce_position(first, "first")
        second = _coerce_position(second, "second")
        first_index = _cell_index(*first)
        second_index = _cell_index(*second)
        for neighbor, horizontal_mask, vertical_mask in _MOVE_EDGES[first_index]:
            if neighbor == second_index:
                return bool(
                    (self._horizontal & horizontal_mask)
                    or (self._vertical & vertical_mask)
                )
        raise ValueError("edge endpoints must be orthogonally adjacent")

    def _destination_index(self, player: int, direction: str) -> Optional[int]:
        if self.is_terminal:
            return None
        direction_index = _DIRECTION_TO_INDEX.get(direction)
        if direction_index is None:
            raise ValueError(f"unknown direction: {direction!r}")

        position = self._p1 if player == 1 else self._p2
        opponent = self._p2 if player == 1 else self._p1
        adjacent, horizontal_mask, vertical_mask = _MOVE_EDGES[position][direction_index]
        if adjacent < 0:
            return None
        if (self._horizontal & horizontal_mask) or (
            self._vertical & vertical_mask
        ):
            return None
        if adjacent != opponent:
            return adjacent

        # straight-jump-v1: a blocked/out-of-board square behind the opponent
        # makes this direction illegal; diagonal alternatives do not exist.
        beyond, beyond_h, beyond_v = _MOVE_EDGES[adjacent][direction_index]
        if beyond < 0:
            return None
        if (self._horizontal & beyond_h) or (self._vertical & beyond_v):
            return None
        return beyond

    def destination_for_move(self, player: int, direction: str) -> Optional[tuple[int, int]]:
        player = _coerce_player(player)
        destination = self._destination_index(player, direction)
        return None if destination is None else _cell_position(destination)

    def legal_moves(self, player: Optional[int] = None) -> tuple[str, ...]:
        if player is None:
            player = self._current_player
        player = _coerce_player(player)
        if self.is_terminal:
            return ()
        return tuple(
            MOVE_ACTIONS[index]
            for index, direction in enumerate(_DIRECTIONS)
            if self._destination_index(player, direction) is not None
        )

    def _legal_wall_slot(self, player: int, slot: int) -> bool:
        if self.is_terminal or self._remaining[player - 1] <= 0:
            return False
        if slot < _WALL_SLOT_COUNT:
            bit = _wall_bit(slot)
            conflict_horizontal, conflict_vertical = _HORIZONTAL_CONFLICTS[slot]
            if (self._horizontal & conflict_horizontal) or (
                self._vertical & conflict_vertical
            ):
                return False
            horizontal = self._horizontal | bit
            vertical = self._vertical
        else:
            vertical_slot = slot - _WALL_SLOT_COUNT
            bit = _wall_bit(vertical_slot)
            conflict_horizontal, conflict_vertical = _VERTICAL_CONFLICTS[vertical_slot]
            if (self._horizontal & conflict_horizontal) or (
                self._vertical & conflict_vertical
            ):
                return False
            horizontal = self._horizontal
            vertical = self._vertical | bit

        # A single two-cell wall cannot disconnect any non-terminal square
        # from a nine-cell target row in an otherwise open 9x9 grid.  This
        # exact shortcut is particularly important for the initial position:
        # it avoids running two BFS traversals for each of the 128 wall slots.
        if self._horizontal == 0 and self._vertical == 0:
            return True

        return _has_path(self._p1, 1, horizontal, vertical) and _has_path(
            self._p2, 2, horizontal, vertical
        )

    def is_legal_wall(self, wall: Any, player: Optional[int] = None) -> bool:
        if player is None:
            player = self._current_player
        try:
            player = _coerce_player(player)
            slot = _wall_slot_from_wall(wall)
        except (TypeError, ValueError):
            return False
        return self._legal_wall_slot(player, slot)

    def legal_wall_indices(self, player: Optional[int] = None) -> tuple[int, ...]:
        if player is None:
            player = self._current_player
        player = _coerce_player(player)
        if self.is_terminal or self._remaining[player - 1] <= 0:
            return ()
        legal = []
        for slot in range(2 * _WALL_SLOT_COUNT):
            if self._legal_wall_slot(player, slot):
                legal.append(4 + slot)
        return tuple(legal)

    def legal_wall_actions(self, player: Optional[int] = None) -> tuple[str, ...]:
        return tuple(ALL_ACTIONS[index] for index in self.legal_wall_indices(player))

    def legal_action_indices(self) -> tuple[int, ...]:
        """Return legal fixed-space indices without materializing walls."""

        if self.is_terminal:
            return ()
        legal = [
            direction
            for direction, name in enumerate(_DIRECTIONS)
            if self._destination_index(self._current_player, name) is not None
        ]
        if self._remaining[self._current_player - 1] > 0:
            for slot in range(2 * _WALL_SLOT_COUNT):
                if self._legal_wall_slot(self._current_player, slot):
                    legal.append(4 + slot)
        return tuple(legal)

    get_legal_action_indices = legal_action_indices

    def legal_actions(self) -> tuple[str, ...]:
        return tuple(ALL_ACTIONS[index] for index in self.legal_action_indices())

    get_legal_actions = legal_actions

    @staticmethod
    def _normalize_action(action: Any) -> int:
        if isinstance(action, bool):
            raise ValueError("action must be a string or an action index")
        if isinstance(action, Integral):
            index = int(action)
            if not 0 <= index < ACTION_SPACE_SIZE:
                raise ValueError("action index is outside the fixed action space")
            return index
        if isinstance(action, str):
            try:
                return ACTION_TO_INDEX[action]
            except KeyError as exc:
                raise ValueError(f"action is not in the fixed action space: {action!r}") from exc
        raise ValueError("action must be a string or an action index")

    def is_legal_action(self, action: Any) -> bool:
        try:
            index = self._normalize_action(action)
        except (TypeError, ValueError):
            return False
        if self.is_terminal:
            return False
        if index < 4:
            return self._destination_index(
                self._current_player, _DIRECTIONS[index]
            ) is not None
        return self._legal_wall_slot(self._current_player, index - 4)

    def apply_action(self, action: Any) -> "FastGameState":
        try:
            index = self._normalize_action(action)
        except (TypeError, ValueError) as exc:
            raise IllegalActionError(str(exc)) from exc

        player = self._current_player
        if self.is_terminal:
            raise IllegalActionError(f"illegal action {action!r} for player {player}")

        if index < 4:
            destination = self._destination_index(player, _DIRECTIONS[index])
            if destination is None:
                raise IllegalActionError(f"illegal action {action!r} for player {player}")
            p1, p2 = self._p1, self._p2
            if player == 1:
                p1 = destination
            else:
                p2 = destination
            reached_goal = destination // BOARD_SIZE == (0 if player == 1 else BOARD_SIZE - 1)
            next_player = player if reached_goal else 3 - player
            return self._from_raw(
                next_player,
                p1,
                p2,
                self._horizontal,
                self._vertical,
                self._remaining,
                self._wall_order,
            )

        slot = index - 4
        if not self._legal_wall_slot(player, slot):
            raise IllegalActionError(f"illegal action {action!r} for player {player}")
        remaining = list(self._remaining)
        remaining[player - 1] -= 1
        if slot < _WALL_SLOT_COUNT:
            horizontal = self._horizontal | _wall_bit(slot)
            vertical = self._vertical
        else:
            horizontal = self._horizontal
            vertical = self._vertical | _wall_bit(slot - _WALL_SLOT_COUNT)
        return self._from_raw(
            3 - player,
            self._p1,
            self._p2,
            horizontal,
            vertical,
            (remaining[0], remaining[1]),
            self._wall_order + (slot,),
        )

    def apply_actions(self, actions: Iterable[Any]) -> "FastGameState":
        state = self
        for action in actions:
            state = state.apply_action(action)
        return state


FastState = FastGameState


def initial_state() -> FastGameState:
    return FastGameState.initial()


def from_reference(state: GameState | Mapping[str, Any]) -> FastGameState:
    return FastGameState.from_reference(state)


def to_reference(state: FastGameState) -> GameState:
    if not isinstance(state, FastGameState):
        raise TypeError("state must be a FastGameState")
    return state.to_reference()


def legal_actions(state: FastGameState) -> tuple[str, ...]:
    return state.legal_actions()


def apply_action(state: FastGameState, action: Any) -> FastGameState:
    return state.apply_action(action)


def has_path(state: FastGameState, player: int) -> bool:
    return state.has_path(player)


__all__ = [
    "ACTION_SPACE_SIZE",
    "ACTION_SPACE_VERSION",
    "ALL_ACTIONS",
    "FastGameState",
    "FastState",
    "IllegalActionError",
    "MOVE_ACTIONS",
    "RULESET_VERSION",
    "StateValidationError",
    "Wall",
    "apply_action",
    "from_reference",
    "has_path",
    "initial_state",
    "legal_actions",
    "to_reference",
]
