"""Deterministic, fully local baseline players for Quoridor.

The baseline players are deliberately independent of the neural-network and
service layers.  They are useful for bootstrapping generation ``g0000``,
checking that a search agent never emits an illegal action, and providing
fixed local opponents for later arena evaluation.

All players expose the same interface::

    action = player.choose_action(state, rng)

``action`` is an integer in the frozen 132-action space and is always legal
for ``state``.  A terminal state has no legal action; in that case
``NoLegalActionError`` is raised rather than returning a sentinel that could
be mistaken for a real action.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
import math
import random
from numbers import Integral
from typing import Any, Optional

from ai.fast_engine import ACTION_SPACE_SIZE, FastState
from ai.quoridor_engine import Wall, wall_blocks_edge
from ai.spec import ALL_ACTIONS, BOARD_SIZE


_DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
_MOVE_ACTION_COUNT = 4
_INF_DISTANCE = BOARD_SIZE * BOARD_SIZE + 1


class NoLegalActionError(RuntimeError):
    """Raised when a player is asked to move an already terminal state."""


def _check_state(state: FastState) -> FastState:
    if not isinstance(state, FastState):
        raise TypeError("baseline players require a FastState")
    return state


def _check_player(player: Any) -> int:
    if isinstance(player, bool) or not isinstance(player, Integral):
        raise ValueError("player must be 1 or 2")
    player = int(player)
    if player not in (1, 2):
        raise ValueError("player must be 1 or 2")
    return player


def _goal_row(player: int) -> int:
    return 0 if player == 1 else BOARD_SIZE - 1


def _distance_value(distance: Optional[int]) -> int:
    return _INF_DISTANCE if distance is None else distance


def _rng_choice(rng: Any, values: Sequence[int]) -> int:
    """Choose one integer from ``values`` for common Python RNG protocols.

    ``random.Random`` and NumPy generators are both accepted.  Keeping this
    adapter small means callers can use one seeded source for an entire game
    without the players owning hidden global randomness.
    """

    if not values:
        raise NoLegalActionError("there are no legal actions")
    values = tuple(int(value) for value in values)

    choice = getattr(rng, "choice", None)
    if choice is not None:
        try:
            result = choice(values)
        except (TypeError, ValueError):
            # A few small custom RNG wrappers only accept a list.
            result = choice(list(values))
        result = int(result)
        if result in values:
            return result
        raise ValueError("random source returned a value outside the candidate set")

    randrange = getattr(rng, "randrange", None)
    if randrange is not None:
        return values[int(randrange(len(values)))]

    integers = getattr(rng, "integers", None)
    if integers is not None:
        return values[int(integers(len(values)))]

    randint = getattr(rng, "randint", None)
    if randint is not None:
        # NumPy RandomState uses an exclusive upper bound.  For a fallback
        # source with Python's inclusive randint semantics, its ``choice`` or
        # ``randrange`` method is normally available and is preferred above.
        try:
            return values[int(randint(0, len(values)))]
        except IndexError:
            return values[-1]

    if callable(rng):
        sample = float(rng())
        if not 0.0 <= sample < 1.0:
            raise ValueError("callable random source must return a value in [0, 1)")
        return values[min(int(sample * len(values)), len(values) - 1)]

    raise TypeError(
        "rng must provide choice, randrange, integers, randint, or be callable"
    )


def _resolve_rng(owner: "BaselinePlayer", rng: Any) -> Any:
    return owner.rng if rng is None else rng


def shortest_path(
    state: FastState,
    player: Optional[int] = None,
) -> Optional[tuple[tuple[int, int], ...]]:
    """Return one shortest wall-respecting path to a player's goal row.

    Pawns are intentionally ignored while measuring a route.  This matches
    Quoridor's path-validity rule: a wall placement is illegal only when walls
    disconnect a player from its goal, and the opponent pawn is not a
    permanent obstacle in that graph.  The move generator still handles
    pawn occupancy and straight jumps separately.
    """

    state = _check_state(state)
    if player is None:
        player = state.current_player
    player = _check_player(player)

    start = state.player_positions[player - 1]
    goal_y = _goal_row(player)
    if start[1] == goal_y:
        return (start,)

    queue: deque[tuple[int, int]] = deque((start,))
    previous: dict[tuple[int, int], Optional[tuple[int, int]]] = {start: None}
    while queue:
        current = queue.popleft()
        x, y = current
        for dx, dy in _DIRECTIONS:
            neighbor = (x + dx, y + dy)
            nx, ny = neighbor
            if not (0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE):
                continue
            if neighbor in previous or state.edge_blocked(current, neighbor):
                continue
            previous[neighbor] = current
            if ny == goal_y:
                path = [neighbor]
                cursor = current
                while cursor is not None:
                    path.append(cursor)
                    cursor = previous[cursor]
                path.reverse()
                return tuple(path)
            queue.append(neighbor)
    return None


def shortest_path_distance(state: FastState, player: Optional[int] = None) -> Optional[int]:
    """Return the number of wall-free steps to the target row, if reachable."""

    path = shortest_path(state, player)
    return None if path is None else len(path) - 1


# Short aliases are convenient in scoring code and for external baseline
# consumers.
path_distance = shortest_path_distance
get_shortest_path = shortest_path


def _legal_actions(state: FastState) -> tuple[int, ...]:
    actions = tuple(int(action) for action in state.legal_action_indices())
    if not actions:
        raise NoLegalActionError("state has no legal actions")
    return actions


def _ensure_legal_action(state: FastState, action: int) -> int:
    action = int(action)
    if not 0 <= action < ACTION_SPACE_SIZE or not state.is_legal_action(action):
        raise AssertionError(f"baseline produced illegal action {action}")
    return action


class BaselinePlayer:
    """Common seeded-randomness and legality helpers for local players."""

    def __init__(self, seed: Optional[int] = None, *, rng: Any = None) -> None:
        # Accepting a source as the first positional argument is convenient
        # for callers that use ``RandomLegal(random.Random(7))`` while still
        # retaining the usual ``seed=7`` spelling.
        if rng is None and seed is not None and not isinstance(seed, Integral):
            rng, seed = seed, None
        if seed is not None and rng is not None:
            raise ValueError("pass either seed or rng, not both")
        self.rng = random.Random(seed) if rng is None else rng

    def choose_action(
        self,
        state: FastState,
        rng: Any = None,
        *,
        random_source: Any = None,
        repetition_counts: Optional[Mapping[str, int]] = None,
        history: Optional[Iterable[Any]] = None,
    ) -> int:
        """Return one legal action; subclasses implement the policy."""

        raise NotImplementedError

    def _rng(self, rng: Any, random_source: Any) -> Any:
        if rng is not None and random_source is not None:
            raise ValueError("pass either rng or random_source, not both")
        return _resolve_rng(self, rng if rng is not None else random_source)

    def _pick(self, actions: Sequence[int], rng: Any) -> int:
        return _rng_choice(rng, actions)


class RandomLegal(BaselinePlayer):
    """Uniformly sample from the current state's legal action indices."""

    def choose_action(
        self,
        state: FastState,
        rng: Any = None,
        *,
        random_source: Any = None,
        repetition_counts: Optional[Mapping[str, int]] = None,
        history: Optional[Iterable[Any]] = None,
    ) -> int:
        del repetition_counts, history
        state = _check_state(state)
        source = self._rng(rng, random_source)
        return _ensure_legal_action(state, self._pick(_legal_actions(state), source))


class ShortestPath(BaselinePlayer):
    """Move-only player that minimizes the current player's BFS distance."""

    def choose_action(
        self,
        state: FastState,
        rng: Any = None,
        *,
        random_source: Any = None,
        repetition_counts: Optional[Mapping[str, int]] = None,
        history: Optional[Iterable[Any]] = None,
    ) -> int:
        del repetition_counts, history
        state = _check_state(state)
        source = self._rng(rng, random_source)
        legal_moves = tuple(action for action in _legal_actions(state) if action < _MOVE_ACTION_COUNT)
        if not legal_moves:
            # A valid non-terminal Quoridor state always has a move because
            # each player retains a path to its goal.  Raising here makes a
            # malformed state visible instead of silently placing a wall.
            raise NoLegalActionError("ShortestPath found no legal movement")

        player = state.current_player
        distances = {
            action: _distance_value(
                shortest_path_distance(state.apply_action(action), player)
            )
            for action in legal_moves
        }
        best_distance = min(distances.values())
        best_actions = tuple(
            action for action in legal_moves if distances[action] == best_distance
        )
        return _ensure_legal_action(state, self._pick(best_actions, source))


def _repetition_count(
    child: FastState,
    repetition_counts: Optional[Mapping[str, int]],
    history: Optional[Iterable[Any]],
) -> int:
    """Count how often ``child`` was already seen by the caller."""

    child_hash = child.state_hash
    if repetition_counts is not None:
        value = repetition_counts.get(child_hash, 0)
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("repetition counts must contain integer values")
        return max(0, int(value))
    if history is None:
        return 0

    count = 0
    for item in history:
        item_hash = item.state_hash if isinstance(item, FastState) else str(item)
        if item_hash == child_hash:
            count += 1
    return count


class HeuristicWall(BaselinePlayer):
    """A local distance/resource/repetition heuristic player.

    The policy evaluates every legal movement and a deterministic, tactically
    focused subset of legal walls.  Candidate walls that block one edge of a
    current shortest opponent route are preferred; remaining slots are filled
    by proximity to the opponent.  Every candidate comes directly from
    ``state.legal_action_indices()``, so pruning can affect quality but never
    legality.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        *,
        rng: Any = None,
        max_wall_candidates: Optional[int] = 32,
        own_distance_weight: float = 1.0,
        opponent_distance_weight: float = 1.15,
        progress_weight: float = 1.6,
        delay_weight: float = 2.2,
        wall_resource_weight: float = 0.08,
        move_bias: float = 0.03,
        repeat_penalty: float = 25.0,
        win_bonus: float = 1000.0,
    ) -> None:
        super().__init__(seed, rng=rng)
        if max_wall_candidates is not None:
            if isinstance(max_wall_candidates, bool) or not isinstance(
                max_wall_candidates, Integral
            ):
                raise ValueError("max_wall_candidates must be an integer or None")
            max_wall_candidates = int(max_wall_candidates)
            if max_wall_candidates < 1:
                raise ValueError("max_wall_candidates must be at least 1")
        for name, value in (
            ("own_distance_weight", own_distance_weight),
            ("opponent_distance_weight", opponent_distance_weight),
            ("progress_weight", progress_weight),
            ("delay_weight", delay_weight),
            ("wall_resource_weight", wall_resource_weight),
            ("move_bias", move_bias),
            ("repeat_penalty", repeat_penalty),
            ("win_bonus", win_bonus),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        self.max_wall_candidates = max_wall_candidates
        self.own_distance_weight = float(own_distance_weight)
        self.opponent_distance_weight = float(opponent_distance_weight)
        self.progress_weight = float(progress_weight)
        self.delay_weight = float(delay_weight)
        self.wall_resource_weight = float(wall_resource_weight)
        self.move_bias = float(move_bias)
        self.repeat_penalty = float(repeat_penalty)
        self.win_bonus = float(win_bonus)

    @staticmethod
    def _wall_priority(state: FastState, action: int) -> tuple[int, int, int]:
        """A cheap deterministic ordering for non-tactical wall slots."""

        _, x_text, y_text = ALL_ACTIONS[action].split(":")
        x, y = int(x_text), int(y_text)
        opponent_x, opponent_y = state.player_positions[2 - state.current_player]
        # The anchor is in an 8x8 grid.  The small orientation term makes the
        # ordering total without preferring an orientation semantically.
        distance = abs(2 * x + 1 - 2 * opponent_x) + abs(2 * y + 1 - 2 * opponent_y)
        return (distance, 0 if ALL_ACTIONS[action].startswith("H:") else 1, action)

    def wall_candidates(
        self,
        state: FastState,
        legal_walls: Optional[Sequence[int]] = None,
    ) -> tuple[int, ...]:
        """Return a legal, deterministically pruned wall candidate set."""

        state = _check_state(state)
        if legal_walls is None:
            legal_walls = state.legal_wall_indices()
        legal = tuple(sorted(int(action) for action in legal_walls))
        if any(not state.is_legal_action(action) for action in legal):
            raise ValueError("wall_candidates received an illegal wall")
        if self.max_wall_candidates is None or len(legal) <= self.max_wall_candidates:
            return legal
        if not legal:
            return ()

        opponent = 3 - state.current_player
        path = shortest_path(state, opponent)
        path_edges = () if path is None else tuple(zip(path, path[1:]))
        tactical: list[int] = []
        ordinary: list[int] = []
        for action in legal:
            wall = Wall.from_action(ALL_ACTIONS[action])
            blocks_route = any(
                wall_blocks_edge(wall, first, second)
                for first, second in path_edges
            )
            (tactical if blocks_route else ordinary).append(action)

        limit = self.max_wall_candidates
        assert limit is not None
        tactical.sort(key=lambda action: self._wall_priority(state, action))
        ordinary.sort(key=lambda action: self._wall_priority(state, action))
        candidates = tactical[:limit]
        if len(candidates) < limit:
            candidates += ordinary[: limit - len(candidates)]
        # The source lists are sorted and distinct, but this final check keeps
        # the method robust if a caller supplied a non-standard sequence.
        return tuple(dict.fromkeys(candidates))

    candidate_wall_indices = wall_candidates

    def score_action(
        self,
        state: FastState,
        action: int,
        *,
        repetition_counts: Optional[Mapping[str, int]] = None,
        history: Optional[Iterable[Any]] = None,
        _before: Optional[tuple[int, int]] = None,
    ) -> float:
        """Score one legal action from the current player's perspective."""

        state = _check_state(state)
        action = int(action)
        if not state.is_legal_action(action):
            raise ValueError(f"action {action} is not legal in this state")
        player = state.current_player
        opponent = 3 - player
        before = _before or (
            _distance_value(shortest_path_distance(state, player)),
            _distance_value(shortest_path_distance(state, opponent)),
        )
        child = state.apply_action(action)
        after_own = _distance_value(shortest_path_distance(child, player))
        after_opponent = _distance_value(shortest_path_distance(child, opponent))

        own_progress = before[0] - after_own
        opponent_delay = after_opponent - before[1]
        score = (
            -self.own_distance_weight * after_own
            + self.opponent_distance_weight * after_opponent
            + self.progress_weight * own_progress
            + self.delay_weight * opponent_delay
            + self.wall_resource_weight
            * (child.remaining_walls[player - 1] - child.remaining_walls[opponent - 1])
        )
        if action < _MOVE_ACTION_COUNT:
            score += self.move_bias
        if child.winner == player:
            score += self.win_bonus

        repeats = _repetition_count(child, repetition_counts, history)
        score -= self.repeat_penalty * repeats
        return float(score)

    def score_actions(
        self,
        state: FastState,
        *,
        repetition_counts: Optional[Mapping[str, int]] = None,
        history: Optional[Iterable[Any]] = None,
    ) -> dict[int, float]:
        """Score legal moves and the configured legal wall candidates."""

        state = _check_state(state)
        legal = _legal_actions(state)
        moves = tuple(action for action in legal if action < _MOVE_ACTION_COUNT)
        walls = self.wall_candidates(
            state,
            tuple(action for action in legal if action >= _MOVE_ACTION_COUNT),
        )
        before = (
            _distance_value(shortest_path_distance(state, state.current_player)),
            _distance_value(shortest_path_distance(state, 3 - state.current_player)),
        )
        return {
            action: self.score_action(
                state,
                action,
                repetition_counts=repetition_counts,
                history=history,
                _before=before,
            )
            for action in moves + walls
        }

    def choose_action(
        self,
        state: FastState,
        rng: Any = None,
        *,
        random_source: Any = None,
        repetition_counts: Optional[Mapping[str, int]] = None,
        history: Optional[Iterable[Any]] = None,
    ) -> int:
        state = _check_state(state)
        source = self._rng(rng, random_source)
        scores = self.score_actions(
            state,
            repetition_counts=repetition_counts,
            history=history,
        )
        best_score = max(scores.values())
        # Exact arithmetic is not required for the policy, but the tolerance
        # makes tied decimal-weight configurations stable across platforms.
        best_actions = tuple(
            action
            for action, score in scores.items()
            if math.isclose(score, best_score, rel_tol=0.0, abs_tol=1e-12)
        )
        return _ensure_legal_action(state, self._pick(best_actions, source))


# Descriptive aliases are kept for callers that use the ``Player`` suffix.
RandomLegalPlayer = RandomLegal
ShortestPathPlayer = ShortestPath
HeuristicWallPlayer = HeuristicWall


__all__ = [
    "BaselinePlayer",
    "HeuristicWall",
    "HeuristicWallPlayer",
    "NoLegalActionError",
    "RandomLegal",
    "RandomLegalPlayer",
    "ShortestPath",
    "ShortestPathPlayer",
    "get_shortest_path",
    "path_distance",
    "shortest_path",
    "shortest_path_distance",
]
