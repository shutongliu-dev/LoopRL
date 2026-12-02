import pytest

from looprl.core import LoopConfig, architecture_fingerprint


def test_mapping_and_physical_bounds():
    assert LoopConfig(2, 4, 3).logical_layers(6) == (0, 1, 2, 3, 2, 3, 2, 3, 4, 5)
    assert LoopConfig(0, 4).logical_layers(4) == tuple(range(4))
    with pytest.raises(ValueError, match="exceeds"):
        LoopConfig(1, 5).logical_layers(4)


@pytest.mark.parametrize(
    "args",
    [
        {"start_layer": True},
        {"start_layer": -1},
        {"end_layer": 1},
        {"num_loops": 0},
        {"num_loops": 2.0},
        {"mode": "anchor"},
        {"mode": "naive", "damping_alpha": 0.5},
        {"mode": "damped", "damping_alpha": 0.7},
        {"mode": "damped", "num_loops": 1, "damping_alpha": True},
    ],
)
def test_invalid_config(args):
    defaults = {"start_layer": 1, "end_layer": 3, "num_loops": 2}
    with pytest.raises(ValueError):
        LoopConfig(**(defaults | args))


def test_fingerprint_normalization():
    first = LoopConfig(1, 3, 2, "damped")
    second = LoopConfig(1, 3, 2, "damped", 0.5)
    assert first.should_damp
    assert not LoopConfig(1, 3, 1, "damped").should_damp
    assert architecture_fingerprint({"a": 1, "b": 2}, first) == architecture_fingerprint(
        {"b": 2, "a": 1}, second
    )
    assert architecture_fingerprint({}, first) != architecture_fingerprint(
        {}, LoopConfig(1, 3, 4, "damped")
    )
