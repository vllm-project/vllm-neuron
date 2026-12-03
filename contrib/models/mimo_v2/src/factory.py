# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the MiMo-V2 text model. It validates the configs and builds the model."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .attention import P_MAX, padded_head_dim
from .config import MiMoV2Config


def _get(hf_config, name: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def _rope_types(hf_config) -> set[str]:
    """Return the RoPE types of the config. No RoPE parameters means default."""
    params = _get(hf_config, "rope_parameters") or _get(hf_config, "rope_scaling")
    if not isinstance(params, dict) or not params:
        return {"default"}
    if "rope_type" in params or "type" in params:
        params = {"all": params}
    return {
        p.get("rope_type", p.get("type", "default"))
        for p in params.values()
        if isinstance(p, dict)
    } or {"default"}


def _tp_problem(cfg: MiMoV2Config, tp_size: int) -> str | None:
    """Return why the model cannot shard over ``tp_size`` ranks, or None."""
    checks = {
        "num_attention_heads": cfg.num_attention_heads,
        "vocab_size": cfg.vocab_size,
        "intermediate_size": cfg.intermediate_size,
        "n_routed_experts": cfg.n_routed_experts,
    }
    for name, value in checks.items():
        if value % tp_size != 0:
            return (
                f"{name} ({value}) does not divide by the tensor parallel size "
                f"({tp_size})."
            )
    kv_per_rank = set()
    for n_kv in (cfg.num_key_value_heads, cfg.swa_num_key_value_heads):
        if n_kv % tp_size != 0 and tp_size % n_kv != 0:
            return (
                f"The KV head count {n_kv} and the tensor parallel size "
                f"{tp_size} do not divide."
            )
        kv_per_rank.add(max(1, n_kv // tp_size))
    if len(kv_per_rank) != 1:
        return (
            f"The tensor parallel size {tp_size} gives a different KV head count "
            "on each rank for the full and the sliding layers, and the KV cache "
            "needs one count."
        )
    return None


def supported_tp_sizes(cfg: MiMoV2Config, limit: int = 64) -> list[int]:
    """Return the TP degrees up to ``limit`` that the model can shard.

    A degree must divide the query heads, the vocabulary, the dense MLP width
    and the expert count. It must divide each KV head count or be a multiple
    of it, and the full and the sliding layers must give the same KV head
    count on each rank, because all layers share one KV cache layout.

    Example:
        >>> supported_tp_sizes(MiMoV2Config.from_configs(hf_config))
        [8, 16, 32, 64]
    """
    return [tp for tp in range(1, limit + 1) if _tp_problem(cfg, tp) is None]


def check_tp_size(cfg: MiMoV2Config, tp_size: int) -> None:
    """Raise ``ValueError`` if the model cannot shard over ``tp_size`` ranks.

    Example:
        >>> check_tp_size(MiMoV2Config.from_configs(hf_config), 64)
    """
    problem = _tp_problem(cfg, tp_size)
    if problem is not None:
        raise ValueError(
            f"{problem} Use one of the tensor parallel sizes {supported_tp_sizes(cfg)}."
        )


class MiMoV2ForCausalLM(nn.Module):
    """Factory that validates the configs and selects the implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry
    requirements. It keeps the selected implementation and sends forward()
    calls to it.

    Example:
        >>> model = MiMoV2ForCausalLM.from_configs(hf_config, neuron_config)
    """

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

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kw):
        """Send the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kw)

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
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Create the text model. Return the selected implementation directly.

        The checkpoint config has a ``vision_config`` and an ``audio_config``.
        The Neuron platform adds an ``encoder_neuron_config`` for every config
        that has a ``vision_config``, and the model runner then passes it with
        ``text_neuron_config``. This implementation is the text decoder only,
        so it does not use ``encoder_neuron_config``.

        Example:
            >>> MiMoV2ForCausalLM.from_configs(hf_config, None)
        """
        del encoder_neuron_config  # No vision or audio tower.
        if neuron_config is not None and text_neuron_config is not None:
            raise ValueError(
                "Both neuron_config and text_neuron_config are set. Give only one."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        from vllm.config import get_current_vllm_config_or_none

        from .model import MiMoV2ForCausalLM as Model
        from .model import _tp_state

        cls._validate_config(hf_config, neuron_config, _tp_state()[1])
        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())
        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig | dict,
        neuron_config: NeuronConfig | None,
        tp_size: int,
    ) -> None:
        """Stop early with a clear error for a config that the model cannot run.

        Without these checks, the failure is a shape mismatch in a kernel or a
        missing checkpoint key.

        Raises:
            ValueError: The config has a feature that the implementation does
                not have, or the TP degree does not shard the model.

        Example:
            >>> MiMoV2ForCausalLM._validate_config(hf_config, None, 64)
        """
        # vLLM turns the cleared quantization_config ({}) into
        # {"quant_method": ""}, so check for a quantization method.
        quant_cfg = _get(hf_config, "quantization_config") or {}
        if not isinstance(quant_cfg, dict):
            quant_cfg = quant_cfg.to_dict()
        if quant_cfg.get("quant_method"):
            raise ValueError(
                "MiMo-V2 on Neuron converts the FP8 and MXFP4 checkpoint weights "
                "to bfloat16 at load time and does not set up vLLM quantization. "
                "Pass --hf-overrides "
                '\'{"quantization_config": {}, "vision_config": null, '
                '"audio_config": null}\' (in Python, hf_overrides='
                '{"quantization_config": {}, "vision_config": None, '
                '"audio_config": None}).'
            )
        layout = _get(hf_config, "attention_projection_layout", "split")
        if layout != "fused_qkv":
            raise ValueError(
                "MiMo-V2 on Neuron loads the fused qkv_proj of the checkpoint "
                f"(attention_projection_layout='fused_qkv'). The config has "
                f"attention_projection_layout={layout!r}."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"MiMo-V2 on Neuron computes in bfloat16. neuron_config "
                f"has quantization={quantization!r}. Leave it unset or set it "
                "to 'bf16'."
            )

        cfg = MiMoV2Config.from_configs(hf_config, neuron_config)
        if cfg.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"The model dtype is {cfg.torch_dtype}. MiMo-V2 on Neuron "
                "computes in bfloat16. Set the model dtype to bfloat16."
            )
        if cfg.tie_word_embeddings:
            raise ValueError(
                "MiMo-V2 on Neuron does not support tie_word_embeddings="
                "True. The implementation loads a separate lm_head.weight."
            )
        if _get(hf_config, "hidden_act", "silu") != "silu":
            raise ValueError(
                "MiMo-V2 on Neuron supports only hidden_act='silu'. The "
                f"config has {_get(hf_config, 'hidden_act')!r}."
            )
        if _get(hf_config, "attention_bias", False):
            raise ValueError("MiMo-V2 on Neuron does not support attention_bias=True.")
        if _get(hf_config, "scoring_func", "sigmoid") != "sigmoid":
            raise ValueError(
                "MiMo-V2 on Neuron supports only the sigmoid router. The "
                f"config has scoring_func={_get(hf_config, 'scoring_func')!r}."
            )
        n_group = _get(hf_config, "n_group", None) or 1
        topk_group = _get(hf_config, "topk_group", None) or 1
        if n_group != 1 or topk_group != 1:
            raise ValueError(
                f"Group routing (n_group={n_group}, topk_group={topk_group}) is "
                "not supported. MiMo-V2 on Neuron supports n_group=1 and "
                "topk_group=1."
            )
        if _get(hf_config, "n_shared_experts", None):
            raise ValueError(
                "MiMo-V2 on Neuron has no shared expert. The config has "
                f"n_shared_experts={_get(hf_config, 'n_shared_experts')}."
            )
        # The model has sinks in the sliding layers only.
        if not _get(hf_config, "add_swa_attention_sink_bias", True):
            raise ValueError(
                "MiMo-V2 on Neuron needs the attention sinks of the "
                "sliding layers (add_swa_attention_sink_bias=True)."
            )
        if _get(hf_config, "add_full_attention_sink_bias", False):
            raise ValueError(
                "MiMo-V2 on Neuron does not support attention sinks in "
                "the full layers (add_full_attention_sink_bias=True)."
            )
        rope_types = _rope_types(hf_config)
        if rope_types != {"default"}:
            raise ValueError(
                "MiMo-V2 on Neuron supports only the default RoPE. The "
                f"config has the RoPE types {sorted(rope_types)}."
            )
        if len(cfg.layer_types) != cfg.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(cfg.layer_types)} entries. The model has "
                f"{cfg.num_hidden_layers} layers. Make the two values equal."
            )
        if len(cfg.mlp_layer_types) != cfg.num_hidden_layers:
            raise ValueError(
                f"mlp_layer_types has {len(cfg.mlp_layer_types)} entries. The "
                f"model has {cfg.num_hidden_layers} layers. Make them equal."
            )
        if any(cfg.is_sliding(i) for i in range(cfg.num_hidden_layers)) and not (
            cfg.sliding_window
        ):
            raise ValueError(
                "The config has sliding layers but no sliding_window. Set "
                "sliding_window."
            )
        slot = padded_head_dim(cfg.head_dim)
        if cfg.head_dim <= P_MAX or cfg.rotary_dim // 2 > slot // 2:
            raise ValueError(
                f"MiMo-V2 on Neuron needs a head_dim above {P_MAX} and at "
                f"most {slot // 2} rotary frequencies. The config has "
                f"head_dim={cfg.head_dim} and rotary_dim={cfg.rotary_dim}."
            )
        if cfg.v_head_dim > slot:
            raise ValueError(
                f"v_head_dim ({cfg.v_head_dim}) is larger than the head slot ({slot})."
            )
        check_tp_size(cfg, tp_size)

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). The checks that need a part
        of the config that is not set are skipped.

        Raises:
            ValueError: The model dtype, the KV cache dtype, the prefill
                chunking, decode context parallelism or speculative decoding
                is not supported.
        """
        if vllm_config is None:
            return
        parallel_config = getattr(vllm_config, "parallel_config", None)
        dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp > 1:
            raise ValueError(
                "MiMo-V2 on Neuron does not support decode context "
                "parallelism. Set --decode-context-parallel-size 1."
            )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "MiMo-V2 on Neuron does not support speculative decoding. "
                "Remove the speculative decoding configuration."
            )
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"MiMo-V2 on Neuron keeps the KV cache in bfloat16. The "
                f"engine has kv_cache_dtype={cache_dtype!r}. Leave "
                "--kv-cache-dtype unset."
            )
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return
        dtype = getattr(model_config, "dtype", None)
        if isinstance(dtype, torch.dtype) and dtype != torch.bfloat16:
            raise ValueError(
                f"MiMo-V2 on Neuron computes in bfloat16. The engine has "
                f"dtype={dtype}. Pass --dtype bfloat16 (dtype='bfloat16')."
            )
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
            )

    @staticmethod
    def _validate_prefill_config(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Refuse a chunked prefill that would not read the cached context.

        With segmented prefill on (``kv_segment_size_buckets``), each prefill
        step attends to the tokens of earlier steps through the paged KV
        cache. With it off, a prefill step runs flash attention over its own
        tokens only. A prompt longer than ``max_num_batched_tokens`` then
        prefills in more than one step, and each later step would ignore the
        earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> MiMoV2ForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                "MiMo-V2 on Neuron needs segmented prefill when a prompt "
                "can prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                "Set kv_segment_size_buckets in neuron_config, or set "
                "max_num_batched_tokens to max_model_len."
            )
