# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HF config class of the tiny PLaMo-2 checkpoint of the CPU tests.

transformers has no ``plamo2`` config, and the checkpoint config is remote
code (``modeling_plamo.Plamo2Config``). ``plamo2_test_utils`` copies this file
into the tiny checkpoint directory, and the ``auto_map`` of its ``config.json``
points at it, so the tests load the tiny checkpoint with
``trust_remote_code=True`` and no download, as vLLM loads the real one. The
class keeps the fields and the derived values of the remote class that vLLM
and the model read: ``hidden_size_per_head``, ``layers_block_type`` and
``sliding_window``.
"""

from transformers import PretrainedConfig


def _is_mamba(num_hidden_layers: int, mamba_step: int, i: int) -> bool:
    if num_hidden_layers <= mamba_step // 2:
        return i != num_hidden_layers - 1
    return (i % mamba_step) != (mamba_step // 2)


class Plamo2Config(PretrainedConfig):
    model_type = "plamo2"

    def __init__(
        self,
        hidden_size: int = 4096,
        num_hidden_layers: int = 32,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 4,
        hidden_size_per_head: int = 128,
        max_position_embeddings: int = 2048,
        attention_window_size: int = 2048,
        full_attention_idx: list[int] | None = None,
        rope_theta: int = 10000,
        rope_local_theta: int = 10000,
        mamba_d_state: int = 64,
        mamba_d_conv: int = 4,
        mamba_num_heads: int = 64,
        mamba_step: int = 2,
        mamba_chunk_size: int = 256,
        mamba_enabled: bool = True,
        intermediate_size: int = 13312,
        vocab_size: int = 32000,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs,
    ) -> None:
        self.max_position_embeddings = max(10 * 1024 * 1024, max_position_embeddings)
        self.hidden_size = hidden_size
        self.rms_norm_eps = rms_norm_eps
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_size_per_head = hidden_size_per_head
        self.num_key_value_heads = num_key_value_heads
        self.attention_window_size = attention_window_size
        self.full_attention_idx = full_attention_idx or []
        self.rope_theta = rope_theta
        self.rope_local_theta = rope_local_theta
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_num_heads = mamba_num_heads
        self.mamba_step = mamba_step
        self.mamba_chunk_size = mamba_chunk_size
        self.mamba_enabled = mamba_enabled
        self.intermediate_size = intermediate_size
        self.vocab_size = vocab_size
        self.sliding_window = attention_window_size
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def layers_block_type(self) -> list[str]:
        return [
            "mamba"
            if self.mamba_enabled
            and _is_mamba(self.num_hidden_layers, self.mamba_step, i)
            else "attention"
            for i in range(self.num_hidden_layers)
        ]
