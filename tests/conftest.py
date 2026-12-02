import pytest
import torch

from looprl.models.qwen3 import Qwen3LoopConfig


@pytest.fixture(scope="session", autouse=True)
def single_cpu_thread():
    torch.set_num_threads(1)


@pytest.fixture
def tiny_config():
    def make(schedule=None, **overrides):
        settings = {
            "vocab_size": 37,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "pad_token_id": 0,
            "eos_token_id": 2,
            "loop": schedule,
        }
        return Qwen3LoopConfig(**(settings | overrides))

    return make
