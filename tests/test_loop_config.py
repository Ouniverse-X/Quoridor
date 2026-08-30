import pytest

from ai.loop_config import LoopConfigError, config_from_dict, load_loop_config


def test_small_config_loads_with_expected_budget() -> None:
    config = load_loop_config("configs/train-small.json")
    assert config.generations == 5
    assert config.device == "cuda:1"
    assert config.self_play.games == 64
    assert config.self_play.simulations == 128
    assert config.training.max_steps == 500
    assert config.arena.games == 40


def test_config_rejects_unknown_and_inconsistent_fields() -> None:
    with pytest.raises(LoopConfigError, match="unknown configuration"):
        config_from_dict({"generatons": 5})
    with pytest.raises(LoopConfigError, match="divisible"):
        config_from_dict({"self_play": {"games": 3, "workers": 2}})
    with pytest.raises(LoopConfigError, match="even"):
        config_from_dict({"arena": {"games": 3}})
    with pytest.raises(LoopConfigError, match="explicitly name"):
        config_from_dict({"device": "auto"})
