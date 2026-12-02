"""Register LoopRL's native executor with vLLM."""


def register() -> None:
    from vllm import ModelRegistry

    import looprl.hf_registration  # noqa: F401

    ModelRegistry.register_model(
        "Qwen3LoopForCausalLM",
        "looprl.backends.vllm.qwen3:LoopQwen3ForCausalLM",
    )
