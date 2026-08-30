from pathlib import Path

from ai.checkpoint import save_checkpoint
from ai.loop import plan_loop, resolve_paths, run_generation
from ai.loop_config import config_from_dict
from ai.model import PolicyValueNet
from ai.promotion import PromotionDecision
from ai.trainer import TrainingResult


class FakeSummary:
    def to_dict(self, *, include_games=False):
        assert include_games is False
        return {
            "games": 2,
            "wins": 1,
            "draws": 0,
            "losses": 1,
            "score_rate": 0.5,
            "ci_lower": 0.5,
        }


class FakeReplay:
    def __init__(self, *args, **kwargs):
        self.shards = (object(),)


def _config(tmp_path: Path):
    return config_from_dict(
        {
            "generations": 2,
            "device": "cpu",
            "autocast": False,
            "paths": {
                "best_checkpoint": "checkpoints/best.pt",
                "candidate_dir": "checkpoints/candidates",
                "replay_dir": "data/replay",
                "bootstrap_dir": "data/bootstrap",
                "log_dir": "logs",
                "state_file": "logs/state.json",
            },
            "bootstrap": {"enabled": False},
            "self_play": {
                "games": 2,
                "simulations": 2,
                "max_plies": 8,
                "workers": 1,
            },
            "training": {
                "epochs": 1,
                "max_steps": 1,
                "batch_size": 2,
                "num_workers": 0,
            },
            "arena": {
                "games": 2,
                "simulations": 2,
                "max_plies": 8,
                "bootstrap_resamples": 16,
            },
            "promotion": {
                "min_score_rate": 0.55,
                "min_ci_lower": 0.5,
                "min_games": 2,
            },
        }
    )


def test_plan_is_read_only_and_uses_best_generation(tmp_path) -> None:
    config = _config(tmp_path)
    paths = resolve_paths(config, tmp_path)
    paths.best_checkpoint.parent.mkdir(parents=True)
    save_checkpoint(
        paths.best_checkpoint,
        PolicyValueNet(channels=4, num_blocks=0),
        identity="best",
        generation=3,
    )

    plan = plan_loop(config, paths, generations=2)
    assert plan["generations"] == [4, 5]
    assert not paths.state_file.exists()


def test_generation_records_result_and_is_idempotent(tmp_path, monkeypatch) -> None:
    import ai.loop as loop_module

    config = _config(tmp_path)
    paths = resolve_paths(config, tmp_path)
    for directory in (
        paths.best_checkpoint.parent,
        paths.candidate_dir,
        paths.replay_dir,
        paths.log_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    best_model = PolicyValueNet(channels=4, num_blocks=0)
    save_checkpoint(paths.best_checkpoint, best_model, identity="best", generation=0)

    calls = {"self_play": 0, "train": 0, "arena": 0, "promote": 0}

    def fake_self_play(output, **kwargs):
        calls["self_play"] += 1
        return {"games": 2, "samples": 4}

    def fake_train(source, **kwargs):
        calls["train"] += 1
        candidate = Path(kwargs["checkpoint"])
        save_checkpoint(
            candidate,
            PolicyValueNet(channels=4, num_blocks=0),
            identity="candidate",
            generation=kwargs["generation"],
            dataset_hash="1" * 64,
        )
        return TrainingResult(
            model=PolicyValueNet(channels=4, num_blocks=0),
            history=[{"loss": 1.0, "policy_loss": 0.7, "value_loss": 0.3}],
            global_step=1,
            epoch=1,
            checkpoint_path=candidate,
            dataset_manifest={"samples": 4},
            dataset_hash="1" * 64,
        )

    def fake_arena(*args, **kwargs):
        calls["arena"] += 1
        return FakeSummary()

    def fake_promote(candidate, best, summary, **kwargs):
        calls["promote"] += 1
        return PromotionDecision(
            promoted=False,
            reason="score below threshold",
            candidate=str(candidate),
            best=str(best),
        )

    monkeypatch.setattr(loop_module, "write_self_play_shard", fake_self_play)
    monkeypatch.setattr(loop_module, "ReplayBuffer", FakeReplay)
    monkeypatch.setattr(loop_module, "run_replay_training", fake_train)
    monkeypatch.setattr(loop_module, "run_arena", fake_arena)
    monkeypatch.setattr(loop_module, "promote_candidate", fake_promote)

    first = run_generation(config, paths, 1)
    second = run_generation(config, paths, 1)
    assert first == second
    assert first["result"] == "rejected"
    assert calls == {"self_play": 1, "train": 1, "arena": 1, "promote": 1}
    assert (paths.log_dir / "g0001.json").is_file()
