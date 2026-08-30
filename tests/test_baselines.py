"""Tests for the fully local baseline players and bootstrap producer."""

from __future__ import annotations

import random

import numpy as np

from ai.baselines import HeuristicWall, RandomLegal, ShortestPath
from ai.bootstrap import generate_bootstrap_samples, main, write_bootstrap_shard
from ai.fast_engine import FastState
from ai.sample_store import read_shard_with_manifest


def _play_with(player, *, seed: int, max_plies: int = 18) -> list[int]:
    state = FastState.initial()
    rng = random.Random(seed)
    actions: list[int] = []
    repetitions = {state.state_hash: 1}
    for _ in range(max_plies):
        if state.is_terminal:
            break
        action = player.choose_action(state, rng, repetition_counts=repetitions)
        assert state.is_legal_action(action)
        actions.append(action)
        state = state.apply_action(action)
        repetitions[state.state_hash] = repetitions.get(state.state_hash, 0) + 1
        if repetitions[state.state_hash] >= 3:
            break
    return actions


def test_all_baselines_return_legal_actions_across_multiple_games():
    for player in (
        RandomLegal(),
        ShortestPath(),
        HeuristicWall(max_wall_candidates=12),
    ):
        for seed in range(3):
            actions = _play_with(player, seed=seed)
            assert actions
            assert all(isinstance(action, int) for action in actions)


def test_shortest_path_is_move_only_and_handles_straight_jump():
    jump_state = FastState(
        current_player=1,
        player_positions=((4, 4), (4, 3)),
        remaining_walls=(10, 10),
    )
    player = ShortestPath()

    action = player.choose_action(jump_state, random.Random(0))
    assert action == 0  # M:U; FastState resolves it to the two-square jump.
    assert jump_state.apply_action(action).player_positions[0] == (4, 2)

    state = FastState.initial()
    for seed in range(4):
        for action in _play_with(player, seed=seed, max_plies=10):
            assert action < 4


def test_heuristic_wall_candidates_are_legal_and_repetition_is_penalized():
    state = FastState.initial().apply_actions(("H:0:0", "M:D", "V:2:0"))
    player = HeuristicWall(max_wall_candidates=5, repeat_penalty=100.0)
    candidates = player.wall_candidates(state)
    assert 0 < len(candidates) <= 5
    assert all(action >= 4 and state.is_legal_action(action) for action in candidates)

    legal = state.legal_action_indices()
    action = next(iter(legal))
    child = state.apply_action(action)
    baseline = player.score_action(state, action)
    repeated = player.score_action(
        state,
        action,
        repetition_counts={child.state_hash: 1},
    )
    assert repeated < baseline


def test_bootstrap_is_reproducible_and_has_canonical_contract(tmp_path):
    first = generate_bootstrap_samples(
        games=2,
        max_plies=10,
        seed=41,
        strategy="random",
    )
    second = generate_bootstrap_samples(
        games=2,
        max_plies=10,
        seed=41,
        strategy="random",
    )
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert tuple(first) == (
        "planes",
        "visit_counts",
        "legal_masks",
        "values",
        "selected",
        "to_play",
        "game_id",
        "ply",
        "state_hash",
    )
    assert first["planes"].shape[1:] == (7, 9, 9)
    assert first["visit_counts"].shape[1:] == (132,)
    assert np.all(first["visit_counts"][first["legal_masks"] == 0] == 0)
    rows = np.arange(len(first["selected"]))
    assert np.all(first["legal_masks"][rows, first["selected"]] == 1)
    assert np.all(np.isin(first["values"], (-1, 0, 1)))

    shard = tmp_path / "g0000.npz"
    manifest_path = tmp_path / "g0000.manifest.json"
    manifest = write_bootstrap_shard(
        shard,
        manifest_path=manifest_path,
        games=2,
        max_plies=10,
        seed=41,
        strategy="random",
    )
    loaded, loaded_manifest = read_shard_with_manifest(shard, manifest_path)
    assert loaded_manifest == manifest
    assert manifest["generation"] == 0
    assert manifest["source"] == "local-bootstrap"
    assert manifest["metadata"]["source"] == "local-bootstrap"
    assert manifest["provenance"]["source"] == "local-bootstrap"
    for name in first:
        np.testing.assert_array_equal(loaded[name], first[name])


def test_bootstrap_cli_is_offline_and_supports_bounded_games(tmp_path, capsys):
    shard = tmp_path / "cli-g0000.npz"
    assert (
        main(
            [
                "--output",
                str(shard),
                "--games",
                "1",
                "--max-plies",
                "6",
                "--seed",
                "9",
                "--strategy",
                "shortest",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert '"source": "local-bootstrap"' in output
    loaded, manifest = read_shard_with_manifest(shard)
    assert loaded["planes"].shape[0] == 6
    assert manifest["termination_reasons"] == {"max_plies": 1}
