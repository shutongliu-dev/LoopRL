"""Run three native rollout updates with veRL V1 synchronous GRPO and Ray."""

import argparse
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from native_fixture import make_grpo_case

from looprl.diagnostics.synchronization import summarize_synchronization


def configure(output):
    import verl
    from hydra import compose, initialize_config_dir

    overrides = [
        f"data.train_files={output / 'train.parquet'}",
        f"data.val_files={output / 'test.parquet'}",
        "data.train_batch_size=4",
        "data.max_prompt_length=16",
        "data.max_response_length=8",
        "data.seed=113",
        "data.shuffle=false",
        "algorithm.adv_estimator=grpo",
        "algorithm.rollout_correction.bypass_mode=false",
        f"actor_rollout_ref.model.path={output / 'model'}",
        "actor_rollout_ref.model.external_lib=looprl.hf_registration",
        "actor_rollout_ref.model.use_remove_padding=false",
        "actor_rollout_ref.model.use_fused_kernels=false",
        "actor_rollout_ref.model.enable_gradient_checkpointing=true",
        "+actor_rollout_ref.model.override_config.attn_implementation=sdpa",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.fsdp_config.fsdp_size=2",
        "actor_rollout_ref.actor.fsdp_config.use_torch_compile=false",
        "actor_rollout_ref.actor.ppo_mini_batch_size=4",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.ppo_epochs=1",
        "actor_rollout_ref.actor.use_dynamic_bsz=false",
        "actor_rollout_ref.actor.use_kl_loss=true",
        "actor_rollout_ref.actor.kl_loss_coef=0.001",
        "actor_rollout_ref.actor.optim.lr=0.001",
        "actor_rollout_ref.ref.strategy=fsdp2",
        "actor_rollout_ref.ref.fsdp_config.fsdp_size=2",
        "actor_rollout_ref.ref.fsdp_config.use_torch_compile=false",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.n=4",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        "actor_rollout_ref.rollout.logprobs_mode=raw_logprobs",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_k=-1",
        "actor_rollout_ref.rollout.top_p=1.0",
        "actor_rollout_ref.rollout.enforce_eager=true",
        "actor_rollout_ref.rollout.enable_chunked_prefill=false",
        "actor_rollout_ref.rollout.enable_prefix_caching=false",
        "actor_rollout_ref.rollout.max_model_len=64",
        "actor_rollout_ref.rollout.max_num_batched_tokens=128",
        "actor_rollout_ref.rollout.max_num_seqs=8",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.2",
        "actor_rollout_ref.rollout.agent.num_workers=2",
        "actor_rollout_ref.rollout.seed=113",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.model_impl=vllm",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=FLASH_ATTN",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=67108864",
        "reward.num_workers=2",
        f"reward.custom_reward_function.path={Path(__file__).with_name('grpo_reward.py')}",
        "transfer_queue.enable=true",
        "trainer.use_v1=true",
        "trainer.v1.trainer_mode=sync",
        "trainer.n_gpus_per_node=2",
        "trainer.nnodes=1",
        "trainer.logger=[console]",
        "trainer.resume_mode=disable",
        "trainer.val_before_train=false",
        "trainer.test_freq=-1",
        "trainer.save_freq=1",
        "trainer.total_training_steps=3",
        "trainer.total_epochs=1",
        f"trainer.default_local_dir={output / 'checkpoints'}",
        "+ray_kwargs.ray_init.address=local",
        "+ray_kwargs.ray_init.num_cpus=16",
        "+ray_kwargs.ray_init.object_store_memory=536870912",
        "+ray_kwargs.ray_init.include_dashboard=false",
    ]
    config_dir = Path(verl.__file__).parent / "trainer" / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="ppo_trainer", overrides=overrides)


class SyncTask:
    def run(self, config):
        import transfer_queue as tq
        from omegaconf import OmegaConf
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ

        from looprl.integrations.verl_sync import LoopPPOTrainerSync

        OmegaConf.resolve(config)
        tq.init(config.transfer_queue)
        succeeded = False
        trainer = None
        try:
            trainer_type = LoopPPOTrainerSync
            if config.trainer.get("max_training_flops") is not None:
                from looprl.integrations.verl_compute import ComputeBudgetMixin

                class BudgetedSmokeTrainer(ComputeBudgetMixin, LoopPPOTrainerSync):
                    pass

                trainer_type = BudgetedSmokeTrainer
            trainer = trainer_type(config=config)
            trainer.init()
            manager = AgentLoopManagerTQ.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            trainer.fit(manager)
            succeeded = True
        finally:
            try:
                logger = getattr(trainer, "logger", None)
                if logger is not None:
                    logger.finish(exit_code=0 if succeeded else 1)
            finally:
                tq.close()


def check(output, *, verify_compute_budget=False):
    audit = output / "checkpoints" / "looprl_audit.jsonl"
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    steps = [1] if verify_compute_budget else [1, 2, 3]
    assert [r["step"] for r in rows if r["event"] == "actor_updated"] == steps
    assert [r["weight_version"] for r in rows if r["event"] == "before_update"] == [
        step - 1 for step in steps
    ]
    assert [r["step"] for r in rows if r["event"] == "weights_synced"] == [0, *steps]
    sync = summarize_synchronization(rows)
    (output / "weight_sync.json").write_text(json.dumps(asdict(sync), indent=2) + "\n")
    if verify_compute_budget:
        final = output / "checkpoints" / "global_step_1" / "looprl_compute_budget.json"
        ledger = json.loads(final.read_text())
        assert ledger["step"] == 1
        assert ledger["cumulative_flops"] > ledger["max_training_flops"] == 1
        rows.append({"event": "flop_budget_exhausted", **ledger})
    import torch

    for rank in (0, 1):
        previous = None
        for step in steps:
            actor = output / "checkpoints" / f"global_step_{step}" / "actor"
            for contents in ("model", "optim", "extra_state"):
                shard = actor / f"{contents}_world_size_2_rank_{rank}.pt"
                if not shard.is_file() or not shard.stat().st_size:
                    raise RuntimeError(f"Missing two-rank checkpoint shard: {shard}")
            weights = torch.load(
                actor / f"model_world_size_2_rank_{rank}.pt",
                map_location="cpu",
                weights_only=False,
            )
            key = "model.layers.1.self_attn.q_proj.weight"
            current = weights[key].to_local()
            if previous is not None:
                changed = int((current != previous).sum().item())
                if changed == 0:
                    raise RuntimeError(
                        f"Shared projection did not change at step {step}, rank {rank}"
                    )
                rows.append(
                    {"event": "shard_changed", "rank": rank, "step": step, "entries": changed}
                )
            previous = current
    (output / "result.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify-compute-budget", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    config = configure(args.output)
    if args.prepare_only:
        make_grpo_case(args.output)
        return
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VERL_DISABLE_FLASH_ATTN_CE"] = "1"
    import ray
    import torch
    from omegaconf import OmegaConf
    from verl.trainer.main_ppo import run_ppo

    if torch.cuda.device_count() != 2:
        raise RuntimeError("Two-GPU GRPO smoke requires exactly two visible CUDA devices")
    if args.verify_compute_budget:
        OmegaConf.update(config, "trainer.max_training_flops", 1, force_add=True)
        config.trainer.save_freq = 10
    make_grpo_case(args.output)
    (args.output / "checkpoints").mkdir()
    packages = {name: version(name) for name in ("torch", "transformers", "vllm", "verl", "ray")}
    packages["cuda"] = torch.version.cuda
    packages["devices"] = [torch.cuda.get_device_name(rank) for rank in range(2)]
    (args.output / "runtime.json").write_text(json.dumps(packages, indent=2) + "\n")
    OmegaConf.save(config, args.output / "resolved_config.yaml", resolve=True)
    try:
        run_ppo(config, ray.remote(SyncTask))
        check(args.output, verify_compute_budget=args.verify_compute_budget)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
