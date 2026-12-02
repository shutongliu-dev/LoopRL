"""Deterministic model and data for GPU integration tests."""

from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM


def make_checkpoint(path: Path, loops: int, mode: str, *, dtype: torch.dtype = torch.bfloat16):
    path.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(113)
    fields = dict(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    if mode == "dense":
        if loops != 1:
            raise ValueError("Dense baseline requires one pass")
        model = Qwen3ForCausalLM(Qwen3Config(**fields))
    else:
        config = Qwen3LoopConfig(
            **fields, loop={"start_layer": 1, "end_layer": 3, "num_loops": loops, "mode": mode}
        )
        model = Qwen3LoopForCausalLM(config)
    model = model.eval().to(dtype)
    model.save_pretrained(path)
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    vocab.update({f"w{i}": i for i in range(4, 64)})
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}w4 {% endif %}"
    )
    tokenizer.save_pretrained(path)
    return model


def make_grpo_case(output: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    make_checkpoint(output / "model", 2, "damped")
    for split, count in (("train", 12), ("test", 4)):
        rows = [
            {
                "data_source": "looprl_fixture",
                "prompt": [{"role": "user", "content": f"w5 w{i + 8} w7"}],
                "reward_model": {"style": "rule", "ground_truth": str(i % 2)},
                "extra_info": {"index": i, "split": split},
            }
            for i in range(count)
        ]
        pq.write_table(pa.Table.from_pylist(rows), output / f"{split}.parquet")
