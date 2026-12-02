"""Import in each worker before using HF auto loaders."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM, Qwen3LoopModel

AutoConfig.register(Qwen3LoopConfig.model_type, Qwen3LoopConfig)
AutoModel.register(Qwen3LoopConfig, Qwen3LoopModel)
AutoModelForCausalLM.register(Qwen3LoopConfig, Qwen3LoopForCausalLM)
