"""Padded veRL learner profile for the fixed-depth Hugging Face model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LearnerProfile:
    world_size: int
    micro_batch_size: int = 1
    compute_dtype: str = "fp32"
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        if type(self.world_size) is not int or self.world_size not in (1, 2):
            raise ValueError("The reference learner profile supports one or two GPUs")
        if type(self.micro_batch_size) is not int or self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be a positive integer")
        if self.compute_dtype not in ("fp32", "bf16"):
            raise ValueError("compute_dtype must be 'fp32' or 'bf16'")

    def model_config(self, checkpoint, *, load_tokenizer: bool = True):
        from verl.workers.config import HFModelConfig

        from looprl.models.qwen3 import Qwen3LoopConfig

        config = HFModelConfig(
            path=str(checkpoint),
            load_tokenizer=load_tokenizer,
            external_lib="looprl.hf_registration",
            override_config={"attn_implementation": "sdpa"},
            use_remove_padding=False,
            use_fused_kernels=False,
            use_liger=False,
            trust_remote_code=False,
            enable_gradient_checkpointing=self.gradient_checkpointing,
        )
        if not isinstance(config.hf_config, Qwen3LoopConfig):
            raise TypeError("Expected a LoopRL checkpoint with model_type=qwen3_loop")
        return config

    def engine_config(self, *, forward_only: bool = False):
        import torch
        from torch import distributed as dist
        from verl.workers.config import FSDPEngineConfig

        if not dist.is_initialized() or dist.get_world_size() != self.world_size:
            raise RuntimeError(f"Initialize a process group with exactly {self.world_size} ranks")
        if dist.get_backend() != "nccl" or not torch.cuda.is_available():
            raise RuntimeError("The LoopRL FSDP2 profile requires CUDA and NCCL")
        return FSDPEngineConfig(
            strategy="fsdp2",
            fsdp_size=self.world_size,
            model_dtype="fp32",
            mixed_precision={"param_dtype": self.compute_dtype, "reduce_dtype": "fp32"},
            forward_only=forward_only,
            use_remove_padding=False,
            use_fused_kernels=False,
            use_dynamic_bsz=False,
            use_torch_compile=False,
            ulysses_sequence_parallel_size=1,
            reshard_after_forward=True,
            micro_batch_size_per_gpu=self.micro_batch_size,
            infer_micro_batch_size_per_gpu=self.micro_batch_size,
        )
