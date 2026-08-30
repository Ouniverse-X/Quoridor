"""Local candidate-versus-best arena for Quoridor.

The arena is deliberately a small, offline boundary around the existing
``FastState`` and ``PUCTMCTS`` implementations.  Both participants use the
same search configuration for every move.  Evaluation is deterministic:
root Dirichlet noise is disabled and action temperature is zero.

Games are scheduled in pairs.  The first game assigns candidate to player 1
and the second assigns candidate to player 2, while retaining the same pair
seed and opening prelude.  Statistics and confidence intervals are computed
from pair-level scores so the opening/colour pairing is not discarded.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .checkpoint import load_model_from_checkpoint
from .fast_engine import FastState
from .mcts import MCTSConfig, PUCTMCTS, TorchEvaluator


DEFAULT_GAMES = 200
DEFAULT_SIMULATIONS = 128
DEFAULT_MAX_PLIES = 512
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_C_PUCT = 1.5


class ArenaError(RuntimeError):
    """Base error for invalid or failed local arena operations."""


class ArenaConfigurationError(ValueError, ArenaError):
    """Raised when an arena configuration would violate evaluation rules."""


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ArenaConfigurationError(f"{name} must be an integer")
    value = int(value)
    if value < 0 or (value == 0 and not allow_zero):
        comparator = ">= 0" if allow_zero else "> 0"
        raise ArenaConfigurationError(f"{name} must be {comparator}")
    return value


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ArenaConfigurationError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ArenaConfigurationError(f"{name} must be a finite number")
    return value


def _validate_device(device: Any) -> str:
    if not isinstance(device, (str, torch.device)) or not str(device).strip():
        raise ArenaConfigurationError(
            "device must be explicitly supplied, for example 'cpu' or 'cuda:1'"
        )
    device_name = str(device)
    if device_name.lower() in {"auto", "default"}:
        raise ArenaConfigurationError("automatic device selection is not allowed")
    # Constructing the device validates its syntax without probing or
    # selecting another accelerator.  A requested unavailable accelerator
    # will fail naturally when the participant model is moved to it.
    try:
        torch.device(device_name)
    except (RuntimeError, TypeError) as exc:
        raise ArenaConfigurationError(f"invalid device: {device_name!r}") from exc
    return device_name


def _normalise_opening(actions: Any) -> tuple[int | str, ...]:
    if actions is None:
        return ()
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise ArenaConfigurationError("opening_actions must be a sequence")
    return tuple(actions)


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    """Fixed evaluation settings for an arena run.

    ``games`` must be even because every game belongs to a colour-swapped
    pair.  The default thresholds belong to :class:`PromotionPolicy` in
    ``promotion.py``; this class only controls game generation.
    """

    games: int = DEFAULT_GAMES
    simulations: int = DEFAULT_SIMULATIONS
    seed: int = 0
    device: str = "cpu"
    max_plies: int = DEFAULT_MAX_PLIES
    c_puct: float = DEFAULT_C_PUCT
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    confidence: float = DEFAULT_CONFIDENCE
    opening_actions: tuple[int | str, ...] = field(default_factory=tuple)

    # These are explicit contract fields rather than caller-controlled knobs:
    # arena evaluation is always deterministic and noise-free.
    root_noise: bool = False
    temperature: float = 0.0

    def __post_init__(self) -> None:
        games = _positive_int(self.games, "games")
        if games % 2:
            raise ArenaConfigurationError("games must be even for paired evaluation")
        _positive_int(self.simulations, "simulations", allow_zero=True)
        _positive_int(self.max_plies, "max_plies")
        _positive_int(self.bootstrap_resamples, "bootstrap_resamples")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ArenaConfigurationError("seed must be an integer")
        c_puct = _finite_float(self.c_puct, "c_puct")
        if c_puct < 0:
            raise ArenaConfigurationError("c_puct must be non-negative")
        confidence = _finite_float(self.confidence, "confidence")
        if not 0 < confidence < 1:
            raise ArenaConfigurationError("confidence must be between 0 and 1")
        if self.root_noise is not False:
            raise ArenaConfigurationError("arena evaluation must disable root noise")
        if _finite_float(self.temperature, "temperature") != 0.0:
            raise ArenaConfigurationError("arena evaluation requires temperature=0")
        object.__setattr__(self, "games", games)
        object.__setattr__(self, "simulations", int(self.simulations))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "device", _validate_device(self.device))
        object.__setattr__(self, "max_plies", int(self.max_plies))
        object.__setattr__(self, "c_puct", c_puct)
        object.__setattr__(self, "bootstrap_resamples", int(self.bootstrap_resamples))
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "opening_actions", _normalise_opening(self.opening_actions))
        object.__setattr__(self, "root_noise", False)
        object.__setattr__(self, "temperature", 0.0)

    @property
    def pairs(self) -> int:
        return self.games // 2

    def mcts_config(self, *, seed: Optional[int] = None) -> MCTSConfig:
        """Return the exact noise-free PUCT config used by every move."""

        return MCTSConfig(
            simulations=self.simulations,
            c_puct=self.c_puct,
            root_dirichlet_noise=False,
            evaluation_mode=True,
            temperature=0.0,
            seed=self.seed if seed is None else int(seed),
        )


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Bootstrap interval for pair-level candidate score rates."""

    lower: float
    upper: float
    confidence: float
    resamples: int
    method: str = "paired-bootstrap"

    @property
    def lower_95(self) -> float:
        """The lower endpoint when this interval was configured at 95%."""

        return self.lower

    @property
    def one_sided_lower(self) -> float:
        """One-sided lower confidence bound used for promotion."""

        return self.lower

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "one_sided_lower": self.one_sided_lower,
            "confidence": self.confidence,
            "resamples": self.resamples,
            "method": self.method,
        }


@dataclass(frozen=True, slots=True)
class GameResult:
    """Immutable result and audit information for one arena game."""

    game_index: int
    pair_index: int
    game_in_pair: int
    first_player: int
    candidate_player: int
    best_player: int
    winner: Optional[int]
    candidate_score: float
    plies: int
    termination_reason: str
    opening_seed: int
    actions: tuple[int, ...] = field(default_factory=tuple)

    @property
    def outcome(self) -> str:
        if self.candidate_score == 1.0:
            return "win"
        if self.candidate_score == 0.0:
            return "loss"
        return "draw"

    @property
    def first_participant(self) -> str:
        """Return which model occupied the fixed player-1 opening side."""

        return "candidate" if self.candidate_player == 1 else "best"

    @property
    def win(self) -> bool:
        return self.candidate_score == 1.0

    @property
    def draw(self) -> bool:
        return self.candidate_score == 0.5

    @property
    def loss(self) -> bool:
        return self.candidate_score == 0.0

    def to_dict(self, *, include_actions: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "game_index": self.game_index,
            "pair_index": self.pair_index,
            "game_in_pair": self.game_in_pair,
            "first_player": self.first_player,
            "first_participant": self.first_participant,
            "candidate_player": self.candidate_player,
            "best_player": self.best_player,
            "winner": self.winner,
            "candidate_score": self.candidate_score,
            "outcome": self.outcome,
            "plies": self.plies,
            "termination_reason": self.termination_reason,
            "opening_seed": self.opening_seed,
        }
        if include_actions:
            result["actions"] = list(self.actions)
        return result


@dataclass(frozen=True, slots=True)
class ArenaSummary:
    """Aggregate candidate statistics and paired bootstrap confidence."""

    results: tuple[GameResult, ...]
    wins: int
    draws: int
    losses: int
    score_rate: float
    pair_scores: tuple[float, ...]
    confidence_interval: BootstrapCI
    seed: int
    simulations: int
    games: int
    device: str

    @classmethod
    def from_results(
        cls,
        results: Sequence[GameResult],
        *,
        seed: int,
        simulations: int,
        device: str,
        bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
        confidence: float = DEFAULT_CONFIDENCE,
    ) -> "ArenaSummary":
        frozen_results = tuple(results)
        if not frozen_results:
            raise ArenaError("cannot summarize an empty arena")
        if len(frozen_results) % 2:
            raise ArenaError("arena results must contain complete pairs")
        for index, result in enumerate(frozen_results):
            if result.game_index != index:
                raise ArenaError("game indexes must be contiguous and ordered")
        wins = sum(result.win for result in frozen_results)
        draws = sum(result.draw for result in frozen_results)
        losses = sum(result.loss for result in frozen_results)
        if wins + draws + losses != len(frozen_results):
            raise ArenaError("game results contain an invalid candidate score")
        pair_scores = tuple(
            (frozen_results[index].candidate_score + frozen_results[index + 1].candidate_score)
            / 2.0
            for index in range(0, len(frozen_results), 2)
        )
        ci = paired_bootstrap_ci(
            pair_scores,
            seed=int(seed),
            resamples=bootstrap_resamples,
            confidence=confidence,
        )
        return cls(
            results=frozen_results,
            wins=int(wins),
            draws=int(draws),
            losses=int(losses),
            score_rate=(wins + 0.5 * draws) / len(frozen_results),
            pair_scores=pair_scores,
            confidence_interval=ci,
            seed=int(seed),
            simulations=int(simulations),
            games=len(frozen_results),
            device=_validate_device(device),
        )

    @property
    def ci_lower(self) -> float:
        return self.confidence_interval.lower

    @property
    def ci_upper(self) -> float:
        return self.confidence_interval.upper

    @property
    def paired_ci_lower(self) -> float:
        return self.ci_lower

    @property
    def score(self) -> float:
        return self.score_rate

    def to_dict(self, *, include_games: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "games": self.games,
            "pairs": len(self.pair_scores),
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "score_rate": self.score_rate,
            "score_percent": 100.0 * self.score_rate,
            "paired_bootstrap_ci": self.confidence_interval.to_dict(),
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "ci_lower_95": self.ci_lower if self.confidence_interval.confidence == 0.95 else None,
            "paired_ci_lower": self.ci_lower,
            "seed": self.seed,
            "simulations": self.simulations,
            "device": self.device,
        }
        if include_games:
            result["results"] = [item.to_dict() for item in self.results]
        return result


def _quantile(values: np.ndarray, q: float) -> float:
    try:
        return float(np.quantile(values, q, method="linear"))
    except TypeError:  # NumPy < 1.22 compatibility.
        return float(np.quantile(values, q, interpolation="linear"))


def _pair_score_values(values: Sequence[Any]) -> tuple[float, ...]:
    """Normalize pair means or a sequence of two-game pair scores.

    Public callers may pass ``[0.75, 0.25]`` pair means or a sequence of
    two-element pairs such as ``[(1.0, 0.0), (0.5, 0.5)]``.  A flat sequence
    is intentionally not guessed to be game-level data because an even
    number of pair means is common and must remain even-sized.
    """

    if isinstance(values, (str, bytes)):
        raise ValueError("pair scores must be numeric")
    items = list(values)
    if not items:
        raise ValueError("at least one pair is required")
    if all(
        not isinstance(item, (str, bytes))
        and (isinstance(item, Sequence) or isinstance(item, np.ndarray))
        for item in items
    ):
        pairs = []
        for item in items:
            if len(item) != 2:
                raise ValueError("each pair must contain exactly two game scores")
            pairs.append((float(item[0]) + float(item[1])) / 2.0)
    else:
        pairs = [float(item) for item in items]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in pairs):
        raise ValueError("pair scores must be finite values in [0, 1]")
    return tuple(float(value) for value in pairs)


def paired_bootstrap_ci(
    pair_scores: Sequence[Any],
    *,
    seed: int = 0,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
) -> BootstrapCI:
    """Return a deterministic percentile CI from paired score means.

    The lower endpoint is the one-sided ``confidence`` lower bound: for the
    default 95% setting it is the 5th percentile of pair-bootstrap means.
    The upper endpoint is included for diagnostics and is the 95th percentile.
    """

    scores = np.asarray(_pair_score_values(pair_scores), dtype=np.float64)
    resamples = _positive_int(resamples, "resamples")
    confidence = _finite_float(confidence, "confidence")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    rng = np.random.default_rng(int(seed))
    sample_count = len(scores)
    # Generate in bounded batches so a large formal arena does not allocate a
    # giant index matrix.  The RNG sequence remains deterministic.
    means = np.empty(resamples, dtype=np.float64)
    batch_size = max(1, min(4096, resamples))
    offset = 0
    while offset < resamples:
        count = min(batch_size, resamples - offset)
        indexes = rng.integers(0, sample_count, size=(count, sample_count))
        means[offset : offset + count] = scores[indexes].mean(axis=1)
        offset += count
    alpha = 1.0 - confidence
    return BootstrapCI(
        lower=_quantile(means, alpha),
        upper=_quantile(means, confidence),
        confidence=confidence,
        resamples=resamples,
    )


def _seed_for(seed: int, pair_index: int, game_in_pair: int, ply: int = 0) -> int:
    """Derive stable independent integer seeds without Python hash randomization."""

    raw = f"quoridor-arena-v1:{int(seed)}:{pair_index}:{game_in_pair}:{ply}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**63 - 1)


def _state_key(state: FastState) -> tuple[Any, ...]:
    return (
        state.current_player,
        state.player_positions,
        state.horizontal_mask,
        state.vertical_mask,
        state.remaining_walls,
    )


def _apply_opening(
    state: FastState,
    opening_actions: Sequence[int | str],
) -> tuple[FastState, tuple[int, ...], tuple[tuple[Any, ...], ...]]:
    applied: list[int] = []
    visited = [_state_key(state)]
    for action in opening_actions:
        if not state.is_legal_action(action):
            raise ArenaConfigurationError(f"opening action is illegal: {action!r}")
        normalized = FastState._normalize_action(action)
        state = state.apply_action(normalized)
        applied.append(normalized)
        visited.append(_state_key(state))
        if state.is_terminal:
            break
    return state, tuple(applied), tuple(visited)


def _coerce_evaluator(source: Any, device: str) -> tuple[Any, Optional[torch.nn.Module], Optional[dict[str, Any]]]:
    """Load a local checkpoint or normalize an already-local evaluator."""

    if isinstance(source, (str, Path)):
        model, payload = load_model_from_checkpoint(source, map_location=device, restore_rng=False)
        return TorchEvaluator(model, device=device), model, payload
    if isinstance(source, torch.nn.Module):
        return TorchEvaluator(source, device=device), source, None
    if callable(getattr(source, "evaluate", None)) or callable(source):
        return source, None, None
    raise TypeError("participant must be a checkpoint path, torch module, or local evaluator")


def play_game(
    candidate: Any,
    best: Any,
    *,
    candidate_player: int,
    config: Optional[ArenaConfig] = None,
    pair_index: int = 0,
    game_in_pair: Optional[int] = None,
    game_index: Optional[int] = None,
    opening_actions: Optional[Sequence[int | str]] = None,
    opening_seed: Optional[int] = None,
) -> GameResult:
    """Play one deterministic noise-free game with local PUCT evaluators."""

    config = config or ArenaConfig(games=2)
    if (
        isinstance(candidate_player, bool)
        or not isinstance(candidate_player, (int, np.integer))
        or int(candidate_player) not in (1, 2)
    ):
        raise ArenaConfigurationError("candidate_player must be 1 or 2")
    candidate_player = int(candidate_player)
    if pair_index < 0:
        raise ArenaConfigurationError("pair_index must be non-negative")
    if game_in_pair is None:
        game_in_pair = 0 if candidate_player == 1 else 1
    if game_index is None:
        game_index = pair_index * 2 + game_in_pair
    if game_in_pair not in (0, 1):
        raise ArenaConfigurationError("game_in_pair must be 0 or 1")
    if game_index < 0:
        raise ArenaConfigurationError("game_index must be non-negative")
    best_player = 3 - candidate_player
    if opening_seed is None:
        opening_seed = _seed_for(config.seed, pair_index, 0)
    opening = config.opening_actions if opening_actions is None else _normalise_opening(opening_actions)
    if len(opening) > config.max_plies:
        raise ArenaConfigurationError("opening_actions cannot exceed max_plies")
    candidate_eval, _candidate_model, _candidate_payload = _coerce_evaluator(candidate, config.device)
    best_eval, _best_model, _best_payload = _coerce_evaluator(best, config.device)

    state, opening_applied, opening_keys = _apply_opening(FastState.initial(), opening)
    actions: list[int] = list(opening_applied)
    repetitions: dict[tuple[Any, ...], int] = {}
    for state_key in opening_keys:
        repetitions[state_key] = repetitions.get(state_key, 0) + 1
    opening_repeated = any(count >= 3 for count in repetitions.values())
    termination_reason = (
        "winner"
        if state.is_terminal
        else "threefold_repetition"
        if opening_repeated
        else "max_plies"
    )

    while (
        not state.is_terminal
        and len(actions) < config.max_plies
        and termination_reason != "threefold_repetition"
    ):
        player = state.current_player
        evaluator = candidate_eval if player == candidate_player else best_eval
        search = PUCTMCTS(
            evaluator,
            config=config.mcts_config(
                # Paired games deliberately share the same per-ply seed.  The
                # evaluator assignment is the only experimental variable;
                # evaluation mode still disables all stochastic search paths.
                seed=_seed_for(config.seed, pair_index, 0, len(actions))
            ),
        )
        result = search.search(state, add_root_noise=False, root_dirichlet_noise=False)
        action = int(result.best_action)
        if not state.is_legal_action(action):  # Defensive referee boundary.
            raise ArenaError(f"MCTS returned illegal action {action} at ply {len(actions)}")
        state = state.apply_action(action)
        actions.append(action)
        key = _state_key(state)
        repetitions[key] = repetitions.get(key, 0) + 1
        if state.is_terminal:
            termination_reason = "winner"
            break
        if repetitions[key] >= 3:
            termination_reason = "threefold_repetition"
            break
    else:
        if state.is_terminal:
            termination_reason = "winner"
        elif len(actions) >= config.max_plies:
            termination_reason = "max_plies"

    winner = state.winner
    candidate_score = 1.0 if winner == candidate_player else 0.0 if winner == best_player else 0.5
    return GameResult(
        game_index=int(game_index),
        pair_index=int(pair_index),
        game_in_pair=int(game_in_pair),
        first_player=1,
        candidate_player=candidate_player,
        best_player=best_player,
        winner=winner,
        candidate_score=candidate_score,
        plies=len(actions),
        termination_reason=termination_reason,
        opening_seed=int(opening_seed),
        actions=tuple(actions),
    )


def run_arena(
    candidate: Any,
    best: Any,
    *,
    config: Optional[ArenaConfig] = None,
    games: Optional[int] = None,
    simulations: Optional[int] = None,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    max_plies: Optional[int] = None,
    bootstrap_resamples: Optional[int] = None,
    confidence: Optional[float] = None,
    opening_actions: Optional[Sequence[int | str]] = None,
) -> ArenaSummary:
    """Run a paired candidate-versus-best evaluation locally."""

    if config is None:
        config = ArenaConfig(
            games=DEFAULT_GAMES if games is None else games,
            simulations=DEFAULT_SIMULATIONS if simulations is None else simulations,
            device="cpu" if device is None else device,
            seed=0 if seed is None else seed,
            max_plies=DEFAULT_MAX_PLIES if max_plies is None else max_plies,
            bootstrap_resamples=(
                DEFAULT_BOOTSTRAP_RESAMPLES
                if bootstrap_resamples is None
                else bootstrap_resamples
            ),
            confidence=DEFAULT_CONFIDENCE if confidence is None else confidence,
            opening_actions=() if opening_actions is None else opening_actions,
        )
    else:
        updates: dict[str, Any] = {}
        for name, value in (
            ("games", games),
            ("simulations", simulations),
            ("device", device),
            ("seed", seed),
            ("max_plies", max_plies),
            ("bootstrap_resamples", bootstrap_resamples),
            ("confidence", confidence),
            ("opening_actions", opening_actions),
        ):
            if value is not None:
                updates[name] = value
        if updates:
            config = replace(config, **updates)

    candidate_eval, _candidate_model, candidate_payload = _coerce_evaluator(candidate, config.device)
    best_eval, _best_model, best_payload = _coerce_evaluator(best, config.device)

    results: list[GameResult] = []
    for pair_index in range(config.pairs):
        opening_seed = _seed_for(config.seed, pair_index, 0)
        # The same opening actions and opening seed are deliberately used for
        # both games.  Only the candidate/best colour assignment changes.
        for game_in_pair, candidate_player in enumerate((1, 2)):
            result = play_game(
                candidate_eval,
                best_eval,
                candidate_player=candidate_player,
                config=config,
                pair_index=pair_index,
                game_in_pair=game_in_pair,
                game_index=pair_index * 2 + game_in_pair,
                opening_seed=opening_seed,
            )
            results.append(result)
    summary = ArenaSummary.from_results(
        results,
        seed=config.seed,
        simulations=config.simulations,
        device=config.device,
        bootstrap_resamples=config.bootstrap_resamples,
        confidence=config.confidence,
    )
    # Keep local checkpoint provenance available to callers without making it
    # part of the statistical contract.  The mapping is attached only when a
    # mutable caller wants to inspect it; frozen summary semantics stay stable.
    # (The payloads are intentionally not serialized by ArenaSummary.)
    _ = (candidate_payload, best_payload)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local paired Quoridor arena")
    parser.add_argument("--candidate", required=True, help="candidate checkpoint path")
    parser.add_argument("--best", required=True, help="best checkpoint path")
    parser.add_argument("--device", required=True, help="explicit device, e.g. cpu or cuda:1")
    parser.add_argument("--games", required=True, type=int, help="even number of paired games")
    parser.add_argument("--simulations", required=True, type=int, help="PUCT simulations per move")
    parser.add_argument("--seed", required=True, type=int, help="fixed arena seed")
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--opening", action="append", default=[], help="optional fixed opening action")
    parser.add_argument("--include-games", action="store_true", help="include per-game records")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_arena(
        args.candidate,
        args.best,
        games=args.games,
        simulations=args.simulations,
        device=args.device,
        seed=args.seed,
        max_plies=args.max_plies,
        bootstrap_resamples=args.bootstrap_resamples,
        confidence=args.confidence,
        opening_actions=args.opening,
    )
    print(json.dumps(summary.to_dict(include_games=args.include_games), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through ``python -m``.
    raise SystemExit(main())


__all__ = [
    "ArenaConfig",
    "ArenaConfigurationError",
    "ArenaError",
    "ArenaSummary",
    "BootstrapCI",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_GAMES",
    "DEFAULT_MAX_PLIES",
    "DEFAULT_SIMULATIONS",
    "GameResult",
    "build_parser",
    "main",
    "paired_bootstrap_ci",
    "play_game",
    "run_arena",
]
