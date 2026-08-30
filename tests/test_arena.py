"""Tests for the deterministic local candidate-versus-best arena."""

from __future__ import annotations

import numpy as np

from ai.arena import ArenaConfig, paired_bootstrap_ci, run_arena


class FlatEvaluator:
    """A deterministic local evaluator suitable for short smoke arenas."""

    def evaluate(self, planes):
        assert np.asarray(planes).shape == (7, 9, 9)
        return np.zeros(132, dtype=np.float32), 0.0


def test_paired_games_swap_candidate_colour_and_reuse_opening_seed():
    summary = run_arena(
        FlatEvaluator(),
        FlatEvaluator(),
        config=ArenaConfig(
            games=2,
            simulations=0,
            seed=19,
            max_plies=4,
            bootstrap_resamples=128,
        ),
    )

    assert [result.candidate_player for result in summary.results] == [1, 2]
    assert [result.best_player for result in summary.results] == [2, 1]
    assert summary.results[0].opening_seed == summary.results[1].opening_seed
    assert summary.results[0].actions == summary.results[1].actions
    assert summary.wins + summary.draws + summary.losses == 2


def test_same_local_model_is_exactly_fifty_percent_in_colour_swapped_arena():
    # A fixed legal prelude makes player 1 reach its goal.  With the same
    # evaluator in both slots, the paired second game has the same absolute
    # winner but assigns candidate to player 2.
    opening = ("M:U", "M:R", "M:U", "M:L") * 8
    summary = run_arena(
        FlatEvaluator(),
        FlatEvaluator(),
        config=ArenaConfig(
            games=2,
            simulations=0,
            opening_actions=opening,
            max_plies=len(opening),
            bootstrap_resamples=256,
        ),
        seed=7,
    )

    # The same deterministic evaluator, action order, opening and budget
    # produce the same absolute game.  Candidate colour is the only change,
    # so the paired aggregate must be exactly 50%.
    assert summary.score_rate == 0.5
    assert summary.wins == 1
    assert summary.losses == 1
    assert summary.draws == 0
    assert summary.ci_lower == 0.5
    assert summary.ci_upper == 0.5
    assert summary.pair_scores == (0.5,)


def test_paired_bootstrap_ci_is_seeded_and_uses_adjacent_pairs():
    first = paired_bootstrap_ci(
        [(1.0, 0.0), (1.0, 1.0), (0.0, 0.0)],
        seed=23,
        resamples=512,
    )
    second = paired_bootstrap_ci(
        [(1.0, 0.0), (1.0, 1.0), (0.0, 0.0)],
        seed=23,
        resamples=512,
    )
    assert first == second
    assert 0.0 <= first.lower <= first.upper <= 1.0

def test_arena_is_offline_and_rejects_automatic_device_selection():
    try:
        ArenaConfig(games=2, simulations=0, device="auto")
    except ValueError:
        pass
    else:  # pragma: no cover - defensive assertion.
        raise AssertionError("automatic device selection must be rejected")


def test_arena_uses_noise_free_zero_temperature_mcts_config():
    config = ArenaConfig(games=2, simulations=3, seed=5)
    mcts = config.mcts_config(seed=9)
    assert mcts.simulations == 3
    assert mcts.root_dirichlet_noise is False
    assert mcts.evaluation_mode is True
    assert mcts.temperature == 0.0
