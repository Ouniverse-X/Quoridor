"""Offline baseline self-play and ``g0000`` NPZ generation.

This module is intentionally a local-only data producer.  It uses the fast
rules engine, the canonical encoder, and the strict NPZ sample contract.  A
bootstrap policy is represented by a one-hot pseudo-visit distribution at the
selected heuristic action; later generations can replace that distribution
with MCTS visit counts without changing the storage schema.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
from numbers import Integral
from typing import Any, Optional

import numpy as np

from ai.baselines import (
    BaselinePlayer,
    HeuristicWall,
    RandomLegal,
    ShortestPath,
)
from ai.encoding import (
    CANONICAL_PLANE_SHAPE,
    to_canonical_legal_mask,
    to_canonical_selected,
    encode_canonical_planes,
)
from ai.fast_engine import ACTION_SPACE_SIZE, FastState
from ai.sample_store import (
    SAMPLE_FIELDS,
    STATE_HASH_DTYPE,
    make_manifest,
    validate_sample_arrays,
    write_shard,
)
from ai.spec import ENCODING_VERSION, RULESET_VERSION


DEFAULT_OUTPUT = Path("data/g0000.npz")
DEFAULT_GAMES = 8
DEFAULT_MAX_PLIES = 256
DEFAULT_SEED = 0
DEFAULT_WALL_CANDIDATES = 32
NO_CHECKPOINT_SHA256 = "0" * 64


@dataclass(frozen=True)
class GameResult:
    """One fully local baseline game and its terminal bookkeeping."""

    rows: tuple[dict[str, Any], ...]
    winner: Optional[int]
    termination_reason: str
    plies: int

    @property
    def samples(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class BootstrapRun:
    """In-memory result used by tests and programmatic callers."""

    samples: dict[str, np.ndarray]
    termination_reasons: dict[str, int]
    games: int
    seed: int
    max_plies: int
    strategy: str
    player1_strategy: str
    player2_strategy: str


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < 0 or (value == 0 and not allow_zero):
        minimum = 0 if allow_zero else 1
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _normalise_strategy(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("strategy must be a string")
    normalised = name.strip().lower().replace("_", "-")
    aliases = {
        "random": "random",
        "random-legal": "random",
        "shortest": "shortest",
        "shortest-path": "shortest",
        "heuristic": "heuristic",
        "heuristic-wall": "heuristic",
    }
    try:
        return aliases[normalised]
    except KeyError as exc:
        raise ValueError(
            "strategy must be one of random, shortest, or heuristic"
        ) from exc


def make_player(
    strategy: str | BaselinePlayer,
    *,
    max_wall_candidates: Optional[int] = DEFAULT_WALL_CANDIDATES,
) -> BaselinePlayer:
    """Construct a named local baseline player.

    Passing an existing ``BaselinePlayer`` is useful for direct unit tests;
    named strategies are what the command-line interface uses.
    """

    if isinstance(strategy, BaselinePlayer):
        return strategy
    normalised = _normalise_strategy(strategy)
    if normalised == "random":
        return RandomLegal()
    if normalised == "shortest":
        return ShortestPath()
    return HeuristicWall(max_wall_candidates=max_wall_candidates)


def _strategy_name(strategy: str | BaselinePlayer) -> str:
    if isinstance(strategy, str):
        return _normalise_strategy(strategy)
    if isinstance(strategy, HeuristicWall):
        return "heuristic"
    if isinstance(strategy, ShortestPath):
        return "shortest"
    if isinstance(strategy, RandomLegal):
        return "random"
    return strategy.__class__.__name__


def _empty_samples() -> dict[str, np.ndarray]:
    return {
        "planes": np.empty((0,) + CANONICAL_PLANE_SHAPE, dtype=np.float16),
        "visit_counts": np.empty((0, ACTION_SPACE_SIZE), dtype=np.uint16),
        "legal_masks": np.empty((0, ACTION_SPACE_SIZE), dtype=np.uint8),
        "values": np.empty((0,), dtype=np.int8),
        "selected": np.empty((0,), dtype=np.uint16),
        "to_play": np.empty((0,), dtype=np.uint8),
        "game_id": np.empty((0,), dtype=np.uint32),
        "ply": np.empty((0,), dtype=np.uint16),
        "state_hash": np.empty((0,), dtype=STATE_HASH_DTYPE),
    }


def _rows_to_samples(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not rows:
        return _empty_samples()

    samples = {
        "planes": np.stack([row["planes"] for row in rows], axis=0).astype(
            np.float16, copy=False
        ),
        "visit_counts": np.stack(
            [row["visit_counts"] for row in rows], axis=0
        ).astype(np.uint16, copy=False),
        "legal_masks": np.stack(
            [row["legal_masks"] for row in rows], axis=0
        ).astype(np.uint8, copy=False),
        "values": np.asarray([row["value"] for row in rows], dtype=np.int8),
        "selected": np.asarray(
            [row["selected"] for row in rows], dtype=np.uint16
        ),
        "to_play": np.asarray([row["to_play"] for row in rows], dtype=np.uint8),
        "game_id": np.asarray([row["game_id"] for row in rows], dtype=np.uint32),
        "ply": np.asarray([row["ply"] for row in rows], dtype=np.uint16),
        "state_hash": np.asarray(
            [row["state_hash"] for row in rows], dtype=STATE_HASH_DTYPE
        ),
    }
    # Validate here as well as in write_shard so programmatic generation has
    # exactly the same semantic guarantees as the CLI path.
    return validate_sample_arrays(samples)


def _canonical_row(
    state: FastState,
    action: int,
    *,
    game_id: int,
    ply: int,
) -> dict[str, Any]:
    """Encode one pre-action position and an explicit one-hot policy target."""

    legal_actions = tuple(int(item) for item in state.legal_action_indices())
    if action not in legal_actions:
        raise ValueError(f"selected action {action} is not legal")

    absolute_mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.uint8)
    absolute_mask[list(legal_actions)] = 1
    canonical_mask = np.asarray(
        to_canonical_legal_mask(absolute_mask, state.current_player), dtype=np.uint8
    )
    canonical_selected = int(
        to_canonical_selected(action, state.current_player)
    )
    visits = np.zeros(ACTION_SPACE_SIZE, dtype=np.uint16)
    visits[canonical_selected] = 1

    return {
        "planes": encode_canonical_planes(
            state.to_reference(), dtype=np.float16
        ),
        "visit_counts": visits,
        "legal_masks": canonical_mask,
        "value": 0,  # Filled from the final result after the game ends.
        "selected": canonical_selected,
        "to_play": state.current_player,
        "game_id": game_id,
        "ply": ply,
        "state_hash": state.state_hash,
    }


def play_game(
    player1: BaselinePlayer | str = "heuristic",
    player2: BaselinePlayer | str = "heuristic",
    *,
    game_id: int = 0,
    seed: int = DEFAULT_SEED,
    max_plies: int = DEFAULT_MAX_PLIES,
    max_wall_candidates: Optional[int] = DEFAULT_WALL_CANDIDATES,
) -> GameResult:
    """Play one bounded local game and backfill values in each player's view.

    ``seed`` controls one game-local ``random.Random`` source shared by both
    players.  Repetition counts include the initial state and the state after
    every action; a third occurrence is a draw.
    """

    game_id = _positive_int(game_id, "game_id", allow_zero=True)
    seed = _positive_int(seed, "seed", allow_zero=True)
    max_plies = _positive_int(max_plies, "max_plies", allow_zero=True)
    if max_plies > np.iinfo(np.uint16).max:
        raise ValueError("max_plies must fit in uint16 sample storage")

    first = make_player(
        player1, max_wall_candidates=max_wall_candidates
    )
    second = make_player(
        player2, max_wall_candidates=max_wall_candidates
    )
    players = {1: first, 2: second}
    rng = random.Random(seed)
    state = FastState.initial()
    repetitions: Counter[str] = Counter((state.state_hash,))
    rows: list[dict[str, Any]] = []
    winner: Optional[int] = None
    termination_reason = "max_plies"
    ply = 0

    while ply < max_plies and not state.is_terminal:
        current_player = state.current_player
        action = players[current_player].choose_action(
            state,
            rng,
            repetition_counts=repetitions,
        )
        if not state.is_legal_action(action):
            # This is an invariant violation in a baseline implementation;
            # fail loudly rather than contaminating a training shard.
            raise AssertionError(f"local player selected illegal action {action}")

        rows.append(_canonical_row(state, int(action), game_id=game_id, ply=ply))
        state = state.apply_action(action)
        ply += 1

        if state.winner is not None:
            winner = int(state.winner)
            termination_reason = "win"
            break

        repetitions[state.state_hash] += 1
        if repetitions[state.state_hash] >= 3:
            termination_reason = "threefold_repetition"
            break
        if ply >= max_plies:
            termination_reason = "max_plies"
            break

    for row in rows:
        if winner is None:
            row["value"] = 0
        else:
            row["value"] = 1 if row["to_play"] == winner else -1

    return GameResult(
        rows=tuple(rows),
        winner=winner,
        termination_reason=termination_reason,
        plies=ply,
    )


play_bootstrap_game = play_game


def generate_bootstrap_games(
    *,
    games: int = DEFAULT_GAMES,
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int = DEFAULT_SEED,
    strategy: str = "heuristic",
    player1_strategy: Optional[str] = None,
    player2_strategy: Optional[str] = None,
    max_wall_candidates: Optional[int] = DEFAULT_WALL_CANDIDATES,
) -> tuple[GameResult, ...]:
    """Generate deterministic local games with per-game seed ``seed + id``."""

    games = _positive_int(games, "games")
    seed = _positive_int(seed, "seed", allow_zero=True)
    max_plies = _positive_int(max_plies, "max_plies", allow_zero=True)
    normalised = _normalise_strategy(strategy)
    p1_name = normalised if player1_strategy is None else _normalise_strategy(player1_strategy)
    p2_name = normalised if player2_strategy is None else _normalise_strategy(player2_strategy)

    results = []
    for game_id in range(games):
        results.append(
            play_game(
                p1_name,
                p2_name,
                game_id=game_id,
                seed=seed + game_id,
                max_plies=max_plies,
                max_wall_candidates=max_wall_candidates,
            )
        )
    return tuple(results)


def generate_bootstrap_samples(
    *,
    games: int = DEFAULT_GAMES,
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int = DEFAULT_SEED,
    strategy: str = "heuristic",
    player1_strategy: Optional[str] = None,
    player2_strategy: Optional[str] = None,
    max_wall_candidates: Optional[int] = DEFAULT_WALL_CANDIDATES,
) -> dict[str, np.ndarray]:
    """Return validated canonical sample arrays without writing files."""

    results = generate_bootstrap_games(
        games=games,
        max_plies=max_plies,
        seed=seed,
        strategy=strategy,
        player1_strategy=player1_strategy,
        player2_strategy=player2_strategy,
        max_wall_candidates=max_wall_candidates,
    )
    rows = [row for result in results for row in result.rows]
    return _rows_to_samples(rows)


def generate_bootstrap_run(
    *,
    games: int = DEFAULT_GAMES,
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int = DEFAULT_SEED,
    strategy: str = "heuristic",
    player1_strategy: Optional[str] = None,
    player2_strategy: Optional[str] = None,
    max_wall_candidates: Optional[int] = DEFAULT_WALL_CANDIDATES,
) -> BootstrapRun:
    """Return samples and termination metadata for one deterministic run."""

    results = generate_bootstrap_games(
        games=games,
        max_plies=max_plies,
        seed=seed,
        strategy=strategy,
        player1_strategy=player1_strategy,
        player2_strategy=player2_strategy,
        max_wall_candidates=max_wall_candidates,
    )
    rows = [row for result in results for row in result.rows]
    normalised = _normalise_strategy(strategy)
    p1_name = normalised if player1_strategy is None else _normalise_strategy(player1_strategy)
    p2_name = normalised if player2_strategy is None else _normalise_strategy(player2_strategy)
    return BootstrapRun(
        samples=_rows_to_samples(rows),
        termination_reasons=dict(Counter(result.termination_reason for result in results)),
        games=len(results),
        seed=seed,
        max_plies=max_plies,
        strategy=normalised,
        player1_strategy=p1_name,
        player2_strategy=p2_name,
    )


def _output_path(value: str | Path) -> Path:
    path = Path(value)
    if path.suffix.lower() != ".npz":
        path = path / "g0000.npz"
    return path


def write_bootstrap_shard(
    output: str | Path = DEFAULT_OUTPUT,
    *,
    manifest_path: str | Path | None = None,
    games: int = DEFAULT_GAMES,
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int = DEFAULT_SEED,
    strategy: str = "heuristic",
    player1_strategy: Optional[str] = None,
    player2_strategy: Optional[str] = None,
    max_wall_candidates: Optional[int] = DEFAULT_WALL_CANDIDATES,
    generation: int = 0,
) -> dict[str, Any]:
    """Generate and atomically write a local ``g0000``-compatible shard."""

    generation = _positive_int(generation, "generation", allow_zero=True)
    run = generate_bootstrap_run(
        games=games,
        max_plies=max_plies,
        seed=seed,
        strategy=strategy,
        player1_strategy=player1_strategy,
        player2_strategy=player2_strategy,
        max_wall_candidates=max_wall_candidates,
    )
    shard = _output_path(output)
    metadata = {
        "source": "local-bootstrap",
        "generator": "ai.bootstrap",
        "strategy": run.strategy,
        "player1_strategy": run.player1_strategy,
        "player2_strategy": run.player2_strategy,
        "policy_target": "selected-one-hot",
        "seed": run.seed,
        "max_plies": run.max_plies,
        "max_wall_candidates": max_wall_candidates,
        "external_services": False,
    }
    manifest = make_manifest(
        generation=generation,
        checkpoint_sha256=NO_CHECKPOINT_SHA256,
        mcts={
            "type": "local-baseline",
            "simulations": 0,
            "policy_target": "selected-one-hot",
        },
        seed_range={"start": seed, "end": seed + games - 1},
        games=run.games,
        samples=int(run.samples["planes"].shape[0]),
        termination_reasons=run.termination_reasons,
        shard_sha256=NO_CHECKPOINT_SHA256,
        source="local-bootstrap",
        metadata=metadata,
        provenance={"source": "local-bootstrap", "checkpoint": None},
        rules={
            "ruleset_version": RULESET_VERSION,
            "encoding_version": ENCODING_VERSION,
        },
    )
    return write_shard(
        shard,
        run.samples,
        manifest,
        manifest_path=manifest_path,
    )


generate_and_write = write_bootstrap_shard
build_bootstrap_shard = write_bootstrap_shard
generate_bootstrap = generate_bootstrap_run


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a fully local Quoridor g0000 NPZ bootstrap shard."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--games", type=int, default=DEFAULT_GAMES)
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--strategy",
        choices=("random", "shortest", "heuristic"),
        default="heuristic",
    )
    parser.add_argument("--player1", choices=("random", "shortest", "heuristic"))
    parser.add_argument("--player2", choices=("random", "shortest", "heuristic"))
    parser.add_argument(
        "--wall-candidates",
        type=int,
        default=DEFAULT_WALL_CANDIDATES,
        help="maximum legal wall candidates scored by HeuristicWall",
    )
    parser.add_argument("--generation", type=int, default=0)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest = write_bootstrap_shard(
        args.output,
        manifest_path=args.manifest,
        games=args.games,
        max_plies=args.max_plies,
        seed=args.seed,
        strategy=args.strategy,
        player1_strategy=args.player1,
        player2_strategy=args.player2,
        max_wall_candidates=args.wall_candidates,
        generation=args.generation,
    )
    print(
        json.dumps(
            {
                "source": manifest["source"],
                "generation": manifest["generation"],
                "games": manifest["games"],
                "samples": manifest["samples"],
                "termination_reasons": manifest["termination_reasons"],
                "shard_sha256": manifest["shard_sha256"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI tests
    raise SystemExit(main())


__all__ = [
    "BootstrapRun",
    "DEFAULT_GAMES",
    "DEFAULT_MAX_PLIES",
    "DEFAULT_OUTPUT",
    "GameResult",
    "build_arg_parser",
    "build_bootstrap_shard",
    "generate_and_write",
    "generate_bootstrap_games",
    "generate_bootstrap_run",
    "generate_bootstrap_samples",
    "main",
    "make_player",
    "play_bootstrap_game",
    "play_game",
    "write_bootstrap_shard",
]
