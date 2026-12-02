"""Import in each worker before using HF auto loaders."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM, Qwen3LoopModel
from looprl.models.qwen35 import Qwen35LoopConfig, Qwen35LoopForCausalLM, Qwen35LoopModel

AutoConfig.register(Qwen3LoopConfig.model_type, Qwen3LoopConfig)
AutoModel.register(Qwen3LoopConfig, Qwen3LoopModel)
AutoModelForCausalLM.register(Qwen3LoopConfig, Qwen3LoopForCausalLM)

AutoConfig.register(Qwen35LoopConfig.model_type, Qwen35LoopConfig)
AutoModel.register(Qwen35LoopConfig, Qwen35LoopModel)
AutoModelForCausalLM.register(Qwen35LoopConfig, Qwen35LoopForCausalLM)
