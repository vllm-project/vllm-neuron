# SPDX-License-Identifier: Apache-2.0
"""Register the Qwen3.5 architectures with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml``), so
vLLM runs it in every process it starts, also under ``vllm serve``.
"""

ARCHITECTURES = (
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
)


def register() -> None:
    from vllm import ModelRegistry

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, f"qwen3_5.factory:{arch}")
    relax_head_divisibility()


def relax_head_divisibility() -> None:
    """Let ``tensor_parallel_size`` be a whole multiple of the query-head count.

    vLLM rejects ``num_attention_heads % tensor_parallel_size != 0``.
    Qwen3.5-397B-A17B has 32 query heads and needs 64 ranks for its weights. The
    attention and DeltaNet modules replicate a head over ``tp // heads``
    consecutive ranks, so every rank has the shapes of a legal narrower world.
    Only that case is relaxed; any other mismatch still raises.
    """
    from vllm.config.model import ModelConfig

    if getattr(ModelConfig, "_qwen3_5_relaxed_heads", False):
        return
    original_verify = ModelConfig.verify_with_parallel_config
    original_heads = ModelConfig.get_num_attention_heads

    def is_qwen3_5(config) -> bool:
        return any(arch in ARCHITECTURES for arch in (config.architectures or ()))

    def verify(self, parallel_config):
        arch = self.model_arch_config
        heads, tp = arch.total_num_attention_heads, parallel_config.tensor_parallel_size
        if is_qwen3_5(self) and heads and tp > heads and tp % heads == 0:
            try:
                arch.total_num_attention_heads = tp
                return original_verify(self, parallel_config)
            finally:
                arch.total_num_attention_heads = heads
        return original_verify(self, parallel_config)

    def get_num_attention_heads(self, parallel_config):
        if not is_qwen3_5(self):
            return original_heads(self, parallel_config)
        heads = self.model_arch_config.total_num_attention_heads
        return max(1, heads // parallel_config.tensor_parallel_size)

    ModelConfig.verify_with_parallel_config = verify
    ModelConfig.get_num_attention_heads = get_num_attention_heads
    ModelConfig._qwen3_5_relaxed_heads = True
