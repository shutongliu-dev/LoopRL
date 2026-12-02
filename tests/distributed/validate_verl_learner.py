"""Run directly with torchrun. A synthetic token objective isolates learner correctness."""

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

import torch
from torch import distributed as dist
from torch.distributed.tensor import DTensor

from looprl.integrations.verl import LearnerProfile
from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, choices=(1, 2), required=True)
    parser.add_argument("--compute-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != args.world_size:
        raise RuntimeError("Requested GPU count does not match the torchrun world size")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    try:
        validate(args.output, rank, args.world_size, args.compute_dtype)
    finally:
        dist.destroy_process_group()


def validate(output, rank, world_size, compute_dtype):
    from verl import DataProto
    from verl.trainer.config import CheckpointConfig
    from verl.utils import tensordict_utils as tu
    from verl.utils.torch_functional import logprobs_from_logits
    from verl.workers.config import FSDPOptimizerConfig
    from verl.workers.engine import EngineRegistry
    from verl.workers.utils.padding import left_right_2_no_padding

    device = torch.device(f"cuda:{rank}")
    torch.set_num_threads(1)
    torch.manual_seed(113)
    checkpoint = output / "initial"
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        config = Qwen3LoopConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=0,
            loop={"start_layer": 1, "end_layer": 3, "num_loops": 2, "mode": "damped"},
        )
        Qwen3LoopForCausalLM(config).save_pretrained(checkpoint)
    dist.barrier()

    profile = LearnerProfile(world_size=world_size, compute_dtype=compute_dtype)
    model_config = profile.model_config(checkpoint, load_tokenizer=False)
    engine_config = profile.engine_config()
    opt = FSDPOptimizerConfig(lr=1e-3, clip_grad=100.0, weight_decay=0.0, total_training_steps=2)
    engine = EngineRegistry.new(
        model_type="language_model",
        backend="fsdp2",
        model_config=model_config,
        engine_config=engine_config,
        optimizer_config=opt,
        checkpoint_config=CheckpointConfig(),
    )
    engine.initialize()
    assert isinstance(engine.module, Qwen3LoopForCausalLM)
    assert (
        engine.module.config.architecture_fingerprint
        == model_config.hf_config.architecture_fingerprint
    )
    assert all(isinstance(param, DTensor) for param in engine.module.parameters())

    ref_engine = EngineRegistry.new(
        model_type="language_model",
        backend="fsdp2",
        model_config=profile.model_config(checkpoint, load_tokenizer=False),
        engine_config=profile.engine_config(forward_only=True),
        optimizer_config=None,
        checkpoint_config=CheckpointConfig(),
    )
    ref_engine.initialize()
    assert (
        ref_engine.module.config.architecture_fingerprint
        == engine.module.config.architecture_fingerprint
    )
    assert ref_engine.optimizer is None

    reference = (
        Qwen3LoopForCausalLM.from_pretrained(checkpoint, attn_implementation="sdpa")
        .to(device)
        .train()
    )
    reference_opt = torch.optim.AdamW(
        reference.parameters(), lr=opt.lr, betas=opt.betas, weight_decay=opt.weight_decay
    )
    input_ids = torch.arange(1, 33, dtype=torch.long).reshape(4, 8)
    position_ids = torch.arange(8).expand_as(input_ids)
    input_ids[0, :2] = 0
    input_ids[2, :1] = 0

    def batch():
        ids = input_ids[rank::world_size]
        mask = ids.ne(0)
        response_mask = torch.ones_like(ids[:, 4:])
        data = DataProto.from_single_dict(
            {
                "input_ids": ids,
                "prompts": ids[:, :4],
                "responses": ids[:, 4:],
                "attention_mask": mask.long(),
                "position_ids": position_ids[rank::world_size],
                "response_mask": response_mask,
            },
            meta_info={"temperature": 1.0},
        ).to_tensordict()
        data = left_right_2_no_padding(data)
        tu.assign_non_tensor(
            data,
            global_batch_size=4,
            use_remove_padding=False,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=profile.micro_batch_size,
            use_fused_kernels=False,
        )
        return data

    def response_log_probs(engine):
        with engine.eval_mode():
            scored = engine.forward_backward_batch(batch(), loss_function=None, forward_only=True)
        rows = scored["model_output"]["log_probs"].unbind()
        return torch.stack([row[-5:-1] for row in rows])

    initial_reference_logp = response_log_probs(ref_engine)
    torch.testing.assert_close(response_log_probs(engine), initial_reference_logp, rtol=0, atol=0)

    def token_loss(model_output, data, dp_group):
        # Select the four response predictions in each prompt/response trajectory.
        rows = model_output["log_probs"].unbind()
        scores = torch.cat([row[-5:-1] for row in rows])
        scale = world_size / tu.get_non_tensor_data(data=data, key="batch_num_tokens", default=0)
        return -scores.sum() * scale, {}

    def dense_step():
        ref_ids = input_ids.to(device)
        positions = position_ids.to(device)
        if compute_dtype == "fp32":
            logits = reference(ref_ids, attention_mask=ref_ids.ne(0), position_ids=positions).logits
            labels = ref_ids[:, 4:].unsqueeze(-1)
            loss = -logits[:, 3:7].log_softmax(-1).gather(-1, labels).mean()
            loss.backward()
            return

        # Match the FSDP2 parameter cast and each rank's unpadded microbatch layout.
        compute_model = deepcopy(reference)
        # MixedPrecisionPolicy leaves non-parameter buffers such as RoPE frequencies in FP32.
        for param in compute_model.parameters():
            param.data = param.data.to(torch.bfloat16)
        compute_model.gradient_checkpointing_enable({"use_reentrant": False})
        for shard in range(world_size):
            for ids, pos in zip(ref_ids[shard::world_size], positions[shard::world_size]):
                compute_model.zero_grad(set_to_none=True)
                valid = ids.ne(0)
                ids = ids[valid]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = compute_model(
                        ids.unsqueeze(0),
                        attention_mask=torch.ones_like(ids.unsqueeze(0)),
                        position_ids=pos[valid].unsqueeze(0),
                    ).logits.squeeze(0)
                    logp = logprobs_from_logits(logits, labels=ids.roll(-1))
                    loss = -logp[-5:-1].sum() * (world_size / 16)
                loss.backward()
                # Match FSDP2's FP32 reduction and accumulation of BF16 microbatch grads.
                for name, param in compute_model.named_parameters():
                    master = reference.get_parameter(name)
                    grad = param.grad.float() / world_size
                    master.grad = grad if master.grad is None else master.grad + grad

    def compare(actual, expected, name, *, rtol=2e-4, atol=2e-6):
        torch.testing.assert_close(
            actual, expected, rtol=rtol, atol=atol, msg=lambda detail: f"{name}: {detail}"
        )
        return (actual - expected).abs().max().item()

    def distributed_step(check_reference=False):
        max_gradient_error = 0.0
        with engine.train_mode(zero_grad_on_exit=True):
            engine.optimizer_zero_grad()
            engine.forward_backward_batch(batch(), loss_function=token_loss)
            if check_reference:
                for name, parameter in engine.module.named_parameters():
                    grad = parameter.grad.full_tensor()
                    other = reference.get_parameter(name)
                    grad_tol = {"rtol": 5e-2, "atol": 1e-3} if compute_dtype == "bf16" else {}
                    error = compare(grad, other.grad, name + " grad", **grad_tol)
                    max_gradient_error = max(max_gradient_error, error)
                    # AdamW's near-zero update is sensitive to accumulation order. After
                    # checking gradients independently, test both optimizers on the same input.
                    other.grad = grad.detach().clone()
            grad_norm = engine.optimizer_step()
        assert 0 < grad_norm < 100
        engine.lr_scheduler_step()
        return max_gradient_error

    dense_step()
    grad_error = distributed_step(check_reference=True)
    reference_opt.step()
    parameter_error = max(
        compare(p.full_tensor(), reference.get_parameter(n).detach(), n)
        for n, p in engine.module.named_parameters()
    )
    for name, param in engine.module.named_parameters():
        state = engine.optimizer.state[param]
        expected = reference_opt.state[reference.get_parameter(name)]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            actual = state[key]
            if isinstance(actual, DTensor):
                actual = actual.full_tensor()
            compare(actual, expected[key], f"{name} {key}")
    resume = output / "resume"
    engine.save_checkpoint(str(resume), global_step=1)
    distributed_step()
    after = {name: p.detach().full_tensor().clone() for name, p in engine.module.named_parameters()}
    engine.load_checkpoint(str(resume), del_local_after_load=False)
    distributed_step()
    for name, param in engine.module.named_parameters():
        torch.testing.assert_close(param.full_tensor(), after[name], rtol=0, atol=0)
    torch.testing.assert_close(
        response_log_probs(ref_engine), initial_reference_logp, rtol=0, atol=0
    )
    assert not torch.equal(response_log_probs(engine), initial_reference_logp)
    if rank == 0:
        result = {
            "world_size": world_size,
            "gpu": torch.cuda.get_device_name(rank),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "nccl": torch.cuda.nccl.version(),
            "dtype": profile.compute_dtype,
            "fingerprint": model_config.hf_config.architecture_fingerprint,
            "global_batch_size": 4,
            "micro_batch_size_per_gpu": profile.micro_batch_size,
            "gradient_checkpointing": profile.gradient_checkpointing,
            "seed": 113,
            "max_gradient_error": grad_error,
            "max_parameter_error": parameter_error,
            "exact_checkpoint_replay": True,
            "reference_log_prob_unchanged": True,
        }
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
