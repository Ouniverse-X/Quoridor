"""Frozen interchange contract for the reference Quoridor implementation.

This module is intentionally dependency-free.  It is the single source of
truth for identifiers that are persisted in checkpoints, self-play samples,
and state-validation metadata.  Changing one of these values is a deliberate
format/rules migration, not a refactor.
"""

from __future__ import annotations


# Version identifiers are opaque, stable strings.  The ruleset keeps the
# project's explicitly selected straight-jump behavior (no diagonal jump).
RULESET_VERSION = "straight-jump-v1"
ACTION_SPACE_VERSION = "qdr-action-space-v1"
ENCODING_VERSION = "qdr-state-v2-canonical"
SAMPLE_SCHEMA_VERSION = "qdr-sample-v2-npz"


BOARD_SIZE = 9
WALL_GRID_SIZE = BOARD_SIZE - 1
WALLS_PER_PLAYER = 10
PLAYERS = (1, 2)

# The action order is part of the model/data contract.  Do not reorder these
# tuples without incrementing ACTION_SPACE_VERSION and migrating consumers.
ACTION_SPACE_SIZE = 132
MOVE_ACTIONS = ("M:U", "M:R", "M:D", "M:L")


def _make_wall_actions(orientation: str) -> tuple[str, ...]:
    """Return wall slots in row-major order (y outer, x inner)."""

    return tuple(
        f"{orientation}:{x}:{y}"
        for y in range(WALL_GRID_SIZE)
        for x in range(WALL_GRID_SIZE)
    )


HORIZONTAL_WALL_ACTIONS = _make_wall_actions("H")
VERTICAL_WALL_ACTIONS = _make_wall_actions("V")
ALL_ACTIONS = MOVE_ACTIONS + HORIZONTAL_WALL_ACTIONS + VERTICAL_WALL_ACTIONS

if len(ALL_ACTIONS) != ACTION_SPACE_SIZE:  # pragma: no cover - import guard
    raise RuntimeError("the frozen Quoridor action space must contain 132 actions")

ACTION_TO_INDEX = {action: index for index, action in enumerate(ALL_ACTIONS)}


__all__ = [
    "ACTION_SPACE_SIZE",
    "ACTION_SPACE_VERSION",
    "ACTION_TO_INDEX",
    "ALL_ACTIONS",
    "BOARD_SIZE",
    "ENCODING_VERSION",
    "HORIZONTAL_WALL_ACTIONS",
    "MOVE_ACTIONS",
    "PLAYERS",
    "RULESET_VERSION",
    "SAMPLE_SCHEMA_VERSION",
    "VERTICAL_WALL_ACTIONS",
    "WALLS_PER_PLAYER",
    "WALL_GRID_SIZE",
]
