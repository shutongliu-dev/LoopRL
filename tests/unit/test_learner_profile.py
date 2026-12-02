import pytest

from looprl.integrations.verl import LearnerProfile


@pytest.mark.parametrize(
    "options",
    [
        {"world_size": 0},
        {"world_size": True},
        {"world_size": 3},
        {"micro_batch_size": 0},
        {"compute_dtype": "fp16"},
    ],
)
def test_unsupported_learner_profile(options):
    with pytest.raises(ValueError):
        LearnerProfile(**({"world_size": 1} | options))
