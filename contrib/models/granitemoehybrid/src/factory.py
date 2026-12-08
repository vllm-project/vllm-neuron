# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the GraniteMoeHybrid model on Neuron."""

from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import GraniteMoeHybridConfig, normalize_layer_types

_SUPPORTED_LAYER_TYPES = ("mamba", "attention")
# None: the checkpoint config gives no dtype, as the pinned config does. The
# weights load as bfloat16.
_SUPPORTED_DTYPES = (None, torch.bfloat16, "bfloat16")
_DEFAULT_TIME_STEP_LIMIT = (0.0, float("inf"))


def _get(hf_config, key: str, default=None):
    """Read one field of an HF config object or of a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


class GraniteMoeHybridForCausalLM(nn.Module):
    """Factory that validates the config and selects the implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The factory
    keeps the selected implementation and gives forward() calls to it.

    GraniteMoeHybrid is a hybrid model (Mamba-2 and attention layers). vLLM
    reads the class attributes and the class methods below to give each Mamba
    layer a recurrent state page and to size the attention block so that one
    attention page holds one state page.
    """

    # vLLM reads these class attributes to configure a hybrid model.
    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True

    def __init__(
        self,
        hf_config,
        neuron_config: NeuronConfig | None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        """Give the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # -- Hybrid state interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: Any) -> list:
        """Return the per-rank state page of each Mamba layer.

        The platform sizes the attention block from the largest page. The
        model declares the same geometry in its ``RecurrentLayerSpec``.
        """
        from vllm.v1.kv_cache_interface import MambaAttentionBackendEnum, MambaSpec

        from .model import STATE_DTYPES

        config = GraniteMoeHybridConfig.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        shapes = config.mamba_state_shapes(tp_size)
        return [
            MambaSpec(
                block_size=-1,
                shapes=shapes,
                dtypes=STATE_DTYPES,
                mamba_type=MambaAttentionBackendEnum.MAMBA2,
            )
            for _ in config.mamba_layer_indices
        ]

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: Any):
        """Return the state shapes of one Mamba layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: Any):
        """Return the state dtypes of one Mamba layer (vLLM ``IsHybrid``)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes

    # -- Construction ---------------------------------------------------------

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None) -> nn.Module:
        """Create the model from the configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import GraniteMoeHybridForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config: NeuronConfig | None) -> None:
        """Stop at construction when the config is not supported.

        An unsupported config otherwise shows as a shape error in a kernel.

        Raises:
            ValueError: The checkpoint dtype is not bfloat16 (or not given),
                the layer types are wrong, the attention uses RoPE or a bias,
                the Mamba mixer has more than one B/C group, a projection bias
                or a time-step limit, the activation is not SiLU, the
                checkpoint is quantized, or neuron_config sets a quantization.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"GraniteMoeHybrid on Neuron serves bfloat16. The config has "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        layer_types = normalize_layer_types(_get(hf_config, "layer_types"))
        num_hidden_layers = _get(hf_config, "num_hidden_layers")
        if not layer_types or len(layer_types) != num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(layer_types or [])} entries, but "
                f"num_hidden_layers is {num_hidden_layers}. Give one layer type "
                "for each layer."
            )
        unknown = sorted(set(layer_types) - set(_SUPPORTED_LAYER_TYPES))
        if unknown:
            raise ValueError(
                f"Layer types {unknown} are not supported. Use only "
                f"{list(_SUPPORTED_LAYER_TYPES)}."
            )
        if "attention" not in layer_types or "mamba" not in layer_types:
            raise ValueError(
                "GraniteMoeHybrid on Neuron needs at least one attention layer "
                "and one Mamba layer."
            )

        position_embedding_type = _get(hf_config, "position_embedding_type")
        if position_embedding_type not in (None, "nope"):
            raise ValueError(
                f"position_embedding_type {position_embedding_type!r} is not "
                "supported. GraniteMoeHybrid on Neuron supports NoPE attention "
                "only."
            )
        if _get(hf_config, "mamba_n_groups", 1) != 1:
            raise ValueError(
                f"mamba_n_groups {_get(hf_config, 'mamba_n_groups')} is not "
                "supported. GraniteMoeHybrid on Neuron supports one B/C group."
            )
        if _get(hf_config, "mamba_proj_bias", False):
            raise ValueError(
                "mamba_proj_bias=True is not supported. Use a checkpoint "
                "without Mamba projection bias."
            )
        if not _get(hf_config, "mamba_conv_bias", True):
            raise ValueError(
                "mamba_conv_bias=False is not supported. Use a checkpoint with "
                "a Mamba conv bias."
            )
        time_step_limit = _get(hf_config, "time_step_limit")
        if time_step_limit is not None and tuple(time_step_limit) != (
            _DEFAULT_TIME_STEP_LIMIT
        ):
            raise ValueError(
                f"time_step_limit {tuple(time_step_limit)} is not supported. "
                f"GraniteMoeHybrid on Neuron applies no dt clamp, which is the "
                f"default {_DEFAULT_TIME_STEP_LIMIT}."
            )
        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "attention_bias=True is not supported. Use a checkpoint "
                "without attention bias."
            )
        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(f"hidden_act {hidden_act!r} is not supported. Use 'silu'.")
        if not _get(hf_config, "num_local_experts"):
            raise ValueError(
                "GraniteMoeHybrid on Neuron needs MoE layers (num_local_experts > 0)."
            )
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "GraniteMoeHybrid on Neuron does not support quantized "
                "checkpoints. The config has a quantization_config."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"GraniteMoeHybrid on Neuron does not support neuron_config "
                f"quantization {quantization!r}. Leave it unset or set it to "
                "'bf16'."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the engine checks are skipped there.

        Raises:
            ValueError: The KV cache dtype or the engine dtype is not bfloat16,
                prefix caching is on, speculative decoding is on, or a prompt
                can prefill in more than one step.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"GraniteMoeHybrid on Neuron keeps the KV cache in bfloat16. The "
                f"engine has kv_cache_dtype={cache_dtype!r}. Leave "
                "--kv-cache-dtype unset."
            )
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return
        cls._validate_serving_config(
            neuron_config,
            dtype=model_config.dtype,
            max_model_len=model_config.max_model_len,
            max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
            enable_prefix_caching=bool(
                getattr(cache_config, "enable_prefix_caching", False)
            ),
            speculative=getattr(vllm_config, "speculative_config", None) is not None,
        )

    @staticmethod
    def _validate_serving_config(
        neuron_config: NeuronConfig | None,
        dtype: torch.dtype,
        max_model_len: int,
        max_num_batched_tokens: int,
        enable_prefix_caching: bool,
        speculative: bool,
    ) -> None:
        """Refuse a serving setup that the model code does not cover.

        - The model computes in bfloat16.
        - Each prefill step attends to its own tokens only, so a prompt must
          prefill in one step (``max_num_batched_tokens >= max_model_len``),
          with no segmented prefill.
        - Each Mamba layer writes the final state of a step only. It writes no
          prefix-cache checkpoints and no per-token states for speculative
          verification.

        Example:
            >>> GraniteMoeHybridForCausalLM._validate_serving_config(
            ...     None, torch.bfloat16, 2048, 2048, False, False)
        """
        if dtype != torch.bfloat16:
            raise ValueError(
                f"GraniteMoeHybrid on Neuron computes in bfloat16. The engine "
                f"dtype is {dtype}. Pass --dtype bfloat16."
            )
        if enable_prefix_caching:
            raise ValueError(
                "GraniteMoeHybrid on Neuron does not support prefix caching. "
                "Pass --no-enable-prefix-caching."
            )
        if speculative:
            raise ValueError(
                "GraniteMoeHybrid on Neuron does not support speculative "
                "decoding. Remove the speculative config."
            )
        if neuron_config is not None and neuron_config.kv_segment_size_buckets:
            raise ValueError(
                "GraniteMoeHybrid on Neuron does not support segmented prefill. "
                "Remove kv_segment_size_buckets from neuron_config."
            )
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"GraniteMoeHybrid on Neuron prefills each prompt in one step. "
                f"max_num_batched_tokens={max_num_batched_tokens} is smaller than "
                f"max_model_len={max_model_len}. Set --max-num-batched-tokens to "
                f"at least --max-model-len."
            )
