# SPDX-License-Identifier: Apache-2.0
"""Factory of the Kimi-K3 / Kimi-K3.1 Neuron model.

One implementation serves both architectures: ``KimiK3ForConditionalGeneration``
(dense MLA) and ``KimiK31ForConditionalGeneration`` (MLA + DSA indexer). The
indexer is enabled by ``text_config.dsa_config`` in the checkpoint config.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import UNPADDED_HEADS_KEY, KimiK3Config, padded_num_heads

ARCHITECTURES = ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration")


def _vllm_config():
    from vllm.config import get_current_vllm_config

    return get_current_vllm_config()


class KimiK3ForConditionalGeneration(nn.Module):
    """Factory registered with vLLM's ``ModelRegistry``; validates and builds the model."""

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs):
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config=None,
    ):
        """Build the text model.

        The runner passes ``text_neuron_config`` / ``encoder_neuron_config`` when the
        platform auto-creates an encoder config, which it does for every HF config with
        a ``vision_config`` (``NeuronPlatform._resolve_vision_auto_config``). Kimi-K3's
        config always has one; the vision tower is not implemented, so the encoder
        config is unused.
        """
        del encoder_neuron_config
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(cls, hf_config, neuron_config):
        config = KimiK3Config.from_configs(hf_config, neuron_config)
        cls._validate(config, neuron_config)
        from .model import KimiK3ForCausalLM

        return KimiK3ForCausalLM(config)

    @staticmethod
    def _validate(config: KimiK3Config, neuron_config: NeuronConfig | None) -> None:
        """Reject what this implementation does not compute exactly."""
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16", "mxfp4"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for Kimi-K3. MXFP4 "
                "experts stay packed and are dequantized in the graph; use None, 'bf16' or 'mxfp4'."
            )
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(f"Kimi-K3 on Neuron supports bfloat16 only, got {config.torch_dtype}.")
        if config.tie_word_embeddings:
            raise ValueError("Kimi-K3 with tied embeddings is not supported.")
        if config.hidden_act != "situ":
            raise ValueError(f"hidden_act={config.hidden_act!r} is not supported; Kimi-K3 uses 'situ'.")
        if config.moe_router_activation_func != "sigmoid":
            raise ValueError("Only the sigmoid router (moe_router_activation_func) is supported.")
        if config.raw.get("topk_method") != "noaux_tc":
            raise ValueError(f"topk_method={config.raw.get('topk_method')!r} is not supported.")
        if config.raw.get("num_nextn_predict_layers"):
            raise ValueError("Kimi-K3 multi-token-prediction layers are not supported.")
        if not config.raw.get("mla_use_nope"):
            raise ValueError("Only the NoPE MLA of Kimi-K3 (mla_use_nope=True) is supported.")
        if config.q_lora_rank is None:
            raise ValueError("Kimi-K3 MLA without q_lora_rank is not supported.")
        if config.num_experts is None or config.routed_expert_hidden_size is None:
            raise ValueError("Kimi-K3 needs the latent MoE (num_experts, routed_expert_hidden_size).")
        _validate_head_count(config)
        n = config.num_hidden_layers
        if any(not 0 <= i < n for i in config.kda_layers):
            raise ValueError(f"kda_layers out of range for {n} layers: {config.kda_layers}.")
        dsa = config.raw.get("dsa_config")
        if dsa:
            if dsa.get("index_topk_freq", 1) != 1:
                raise ValueError("Kimi-K3.1 DSA supports index_topk_freq == 1 only.")
            if dsa.get("index_rope_dim", 0) != 0:
                raise ValueError("Kimi-K3.1 DSA supports index_rope_dim == 0 (NoPE indexer) only.")
            if dsa.get("index_k_norm_type", "layernorm") != "layernorm":
                raise ValueError("Kimi-K3.1 DSA supports index_k_norm_type == 'layernorm' only.")
            mla_layers = {i for i in range(n) if not config.is_kda_layer(i)}
            if set(config.dsa_layers) != mla_layers:
                raise ValueError(
                    "Kimi-K3.1 DSA requires dsa_layers == the MLA (full attention) layers; "
                    f"got dsa_layers={sorted(i + 1 for i in config.dsa_layers)} (1-based)."
                )
        quant = config.raw.get("quantization_config")
        if quant and not config.experts_mxfp4:
            raise ValueError(
                "Only BF16 checkpoints and the compressed-tensors mxfp4-pack-quantized "
                "experts of the Kimi-K3 release are supported."
            )

        vllm_config = _vllm_config()
        cache_dtype = getattr(vllm_config.cache_config, "cache_dtype", "auto")
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"kv_cache_dtype={cache_dtype!r} is not supported: the KDA state snapshots "
                "store a bfloat16 hi/lo pair per fp32 value. Use the default (auto)."
            )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError("Kimi-K3 on Neuron does not support speculative decoding yet.")


def _validate_head_count(config: KimiK3Config) -> None:
    """Check a padded ``num_attention_heads`` override against the TP degree.

    With ``unpadded_num_attention_heads`` set, ``num_attention_heads`` must be the
    real count or ``padded_num_heads(real, tp)``: the count that the model pads the
    heads to (``heads_per_rank`` in ``layers.py``).
    """
    real = config.raw.get(UNPADDED_HEADS_KEY)
    if real is None:
        return
    from .layers import tp_info

    world_size = tp_info()[1]
    declared = config.raw.get("declared_num_attention_heads")
    padded = padded_num_heads(int(real), world_size)
    if real <= 0 or declared not in (padded, real):
        raise ValueError(
            f"text_config.{UNPADDED_HEADS_KEY}={real} is set, so "
            f"text_config.num_attention_heads must be the padded head count {padded} "
            f"(ceil({real} / TP {world_size}) * {world_size}), not {declared}."
        )
