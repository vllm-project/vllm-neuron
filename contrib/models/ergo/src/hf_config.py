# SPDX-License-Identifier: Apache-2.0
"""transformers config class for ``model_type`` ``ergo``.

transformers 5.17 (the version in the vLLM Neuron 0.32.0.1.3.0 environment)
has no class for ``model_type`` ``ergo``, so vLLM cannot parse the checkpoint
``config.json``. ``plugin.register()`` registers this class with
``transformers.AutoConfig`` for that model type. Serving then needs no
``--trust-remote-code``.

The fields and defaults are those of ``Amazon-FMR/Ergo-mxfp8``.
"""

from transformers import PretrainedConfig

MODEL_TYPE = "ergo"


class ErgoHFConfig(PretrainedConfig):
    """Config of the Ergo checkpoint.

    Example:
        >>> config = ErgoHFConfig(num_hidden_layers=2)
        >>> config.num_hidden_layers
        2
    """

    model_type = MODEL_TYPE

    def __init__(
        self,
        vocab_size=262144,
        hidden_size=8192,
        intermediate_size=4096,
        num_hidden_layers=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=1048576,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-12,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        global_attention_scale=None,
        num_experts=256,
        num_experts_per_tok=8,
        num_dense_blocks=1,
        first_dense_intermediate_size=32768,
        moe_intermediate_size=4096,
        shared_intermediate_size=8192,
        moe_routed_scaling_factor=2.8284271247461903,
        moe_expert_output_rms_norm=True,
        tie_word_embeddings=False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_expert_output_rms_norm = moe_expert_output_rms_norm
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


__all__ = ["MODEL_TYPE", "ErgoHFConfig"]
