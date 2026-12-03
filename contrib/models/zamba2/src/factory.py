# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory that validates the Zamba2 config and builds the model."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .state_cache import min_block_size, state_fits

# The head size of every cache layer: the attention head of 224, padded.
CACHE_HEAD_SIZE = 256


def _current_vllm_config():
    """Return the engine config of the current context, or None."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


def _tp_size() -> int:
    from vllm.distributed.parallel_state import get_tp_group

    return get_tp_group().world_size


class Zamba2ForCausalLM(nn.Module):
    """Validate the config and select the Zamba2 implementation.

    The class extends nn.Module, because vLLM's ModelRegistry needs a module.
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

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward call to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        tp_size = _tp_size()
        cls._validate_config(hf_config, tp_size, neuron_config)
        # The model runner builds the model inside the engine's config context.
        vllm_config = _current_vllm_config()
        cls._validate_engine_config(hf_config, tp_size, vllm_config)

        from .model import Zamba2ForCausalLM as Model

        model = Model.from_configs(hf_config, neuron_config)
        model_config = getattr(vllm_config, "model_config", None)
        model.checkpoint_revision = getattr(model_config, "revision", None)
        return model

    @staticmethod
    def state_cells(hf_config: PretrainedConfig, tp_size: int) -> tuple[int, int]:
        """Return the SSM and conv state value counts of one request and rank.

        Example:
            >>> from types import SimpleNamespace
            >>> cfg = SimpleNamespace(hidden_size=3584, mamba_expand=2,
            ...     n_mamba_heads=112, mamba_headdim=64, mamba_d_state=64,
            ...     mamba_ngroups=2, mamba_d_conv=4)
            >>> Zamba2ForCausalLM.state_cells(cfg, 8)
            (57344, 3072)
        """
        heads = hf_config.n_mamba_heads // tp_size
        groups = max(1, hf_config.mamba_ngroups // tp_size)
        inner = hf_config.mamba_expand * hf_config.hidden_size // tp_size
        conv_channels = inner + 2 * groups * hf_config.mamba_d_state
        ssm = heads * hf_config.mamba_d_state * hf_config.mamba_headdim
        return ssm, conv_channels * (hf_config.mamba_d_conv - 1)

    @classmethod
    def required_block_size(cls, hf_config: PretrainedConfig, tp_size: int) -> int:
        """Return the smallest block size that holds the state of one request.

        Example:
            >>> from types import SimpleNamespace
            >>> cfg = SimpleNamespace(hidden_size=3584, mamba_expand=2,
            ...     n_mamba_heads=112, mamba_headdim=64, mamba_d_state=64,
            ...     mamba_ngroups=2, mamba_d_conv=4, num_key_value_heads=32)
            >>> Zamba2ForCausalLM.required_block_size(cfg, 8)
            64
        """
        ssm, conv = cls.state_cells(hf_config, tp_size)
        heads = hf_config.num_key_value_heads // tp_size
        return min_block_size(ssm, conv, heads, CACHE_HEAD_SIZE)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        tp_size: int,
        neuron_config: NeuronConfig | None = None,
    ) -> None:
        """Stop at construction when the config has an unsupported feature.

        Raises:
            ValueError: The checkpoint config, the TP degree or the Neuron
                config sets something that this implementation does not
                support.
        """
        dtype = getattr(hf_config, "dtype", None)
        if dtype is None:
            dtype = getattr(hf_config, "torch_dtype", None)
        if dtype is not None and dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"Zamba2 on Neuron supports bfloat16 only, but the dtype is "
                f"{dtype!r}. Pass --dtype bfloat16."
            )
        if getattr(hf_config, "quantization_config", None) is not None:
            raise ValueError(
                "The Zamba2 config has a quantization_config. Zamba2 on Neuron "
                "supports BF16 checkpoints only."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Zamba2 on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave quantization unset."
            )

        def get(name, default=None):
            return getattr(hf_config, name, default)

        for name in (
            "num_attention_heads",
            "num_key_value_heads",
            "n_mamba_heads",
            "intermediate_size",
            "vocab_size",
        ):
            value = get(name)
            if value is not None and value % tp_size != 0:
                raise ValueError(
                    f"{name} ({value}) is not divisible by the tensor parallel "
                    f"size ({tp_size}). Use a tensor parallel size that divides it."
                )

        n_groups = get("mamba_ngroups", 1)
        if not (
            (tp_size >= n_groups and tp_size % n_groups == 0)
            or (tp_size < n_groups and n_groups % tp_size == 0)
        ):
            raise ValueError(
                f"The tensor parallel size ({tp_size}) does not align with "
                f"mamba_ngroups ({n_groups}). Use a size that divides the group "
                "count or a multiple of it."
            )
        n_heads = get("n_mamba_heads")
        if (
            n_heads is not None
            and (n_heads // tp_size) % max(1, n_groups // tp_size) != 0
        ):
            raise ValueError(
                f"The Mamba heads of one rank ({n_heads // tp_size}) do not divide "
                "into the local groups. Use another tensor parallel size."
            )

        head_dim = get("attention_head_dim")
        if head_dim is not None and (head_dim % 2 or head_dim > CACHE_HEAD_SIZE):
            raise ValueError(
                f"attention_head_dim {head_dim} is not supported. Zamba2 on "
                f"Neuron pads an even head dimension of at most {CACHE_HEAD_SIZE} "
                f"to {CACHE_HEAD_SIZE}."
            )
        if not get("hybrid_layer_ids"):
            raise ValueError(
                "hybrid_layer_ids is empty. Zamba2 on Neuron needs one or more "
                "shared transformer layers."
            )
        if get("hidden_act", "gelu") != "gelu":
            raise ValueError(
                f"hidden_act {get('hidden_act')!r} is not supported. Zamba2 on "
                "Neuron runs the shared MLP with GELU."
            )
        if not get("use_mem_rope", False):
            raise ValueError(
                "use_mem_rope is false. Zamba2 on Neuron applies RoPE in the "
                "shared attention. Use a checkpoint with use_mem_rope true."
            )
        if get("use_long_context", False):
            raise ValueError(
                "use_long_context is true. Zamba2 on Neuron does not rescale "
                "rope_theta. Use a checkpoint with use_long_context false."
            )
        if get("use_shared_attention_adapter", False):
            raise ValueError(
                "use_shared_attention_adapter is true. Zamba2 on Neuron supports "
                "the MLP adapter only. Use a checkpoint without attention adapters."
            )
        if not get("use_shared_mlp_adapter", True):
            raise ValueError(
                "use_shared_mlp_adapter is false. Zamba2 on Neuron folds the MLP "
                "adapters into the shared MLP. Use a checkpoint with MLP adapters."
            )
        if get("add_bias_linear", False):
            raise ValueError(
                "add_bias_linear is true. Zamba2 on Neuron does not load linear "
                "biases. Use a checkpoint without linear biases."
            )
        if not get("use_conv_bias", True):
            raise ValueError(
                "use_conv_bias is false. Zamba2 on Neuron needs the conv1d bias "
                "of each Mamba2 layer."
            )

    @classmethod
    def _validate_engine_config(
        cls, hf_config: PretrainedConfig, tp_size: int, vllm_config
    ) -> None:
        """Check the engine settings that the cache layout depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the checks are skipped
        there. ``bind_kv_cache`` checks the cache shape again.

        Raises:
            ValueError: The KV cache dtype is not BF16, a block does not hold
                the state of one request, prefix caching is on, speculative
                decoding is on, or a prompt can prefill in more than one step.
        """
        if getattr(vllm_config, "model_config", None) is None:
            return
        cache_config = getattr(vllm_config, "cache_config", None)
        if cache_config is not None:
            cache_dtype = getattr(cache_config, "cache_dtype", None)
            if cache_dtype not in (None, "auto", "bfloat16"):
                raise ValueError(
                    f"Zamba2 on Neuron keeps the Mamba2 state and the attention "
                    f"KV in a BF16 cache. The engine has kv_cache_dtype="
                    f"{cache_dtype!r}. Remove --kv-cache-dtype."
                )
            block_size = getattr(cache_config, "block_size", None)
            if block_size is not None:
                ssm, conv = cls.state_cells(hf_config, tp_size)
                heads = hf_config.num_key_value_heads // tp_size
                if not state_fits(ssm, conv, heads, block_size, CACHE_HEAD_SIZE):
                    need = cls.required_block_size(hf_config, tp_size)
                    raise ValueError(
                        f"Zamba2 on Neuron keeps the Mamba2 state of a request in "
                        f"one cache block. At TP {tp_size} the state needs a block "
                        f"size of at least {need}; the engine has block_size="
                        f"{block_size}. Pass --block-size {need}."
                    )
            if getattr(cache_config, "enable_prefix_caching", False):
                raise ValueError(
                    "Zamba2 on Neuron does not support prefix caching. Each "
                    "Mamba2 layer keeps its state in the first cache block of a "
                    "request. Pass --no-enable-prefix-caching."
                )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "Zamba2 on Neuron does not support speculative decoding. The "
                "Mamba2 decode step takes one token per request. Remove the "
                "speculative config."
            )
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is not None and scheduler_config is not None:
            cls._validate_prefill_config(
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
            )

    @staticmethod
    def _validate_prefill_config(max_num_batched_tokens: int, max_model_len: int):
        """Refuse a prompt that would prefill in more than one step.

        A prefill step attends to its own tokens and starts the Mamba2 state
        from zero. A prompt longer than ``max_num_batched_tokens`` would
        prefill in several steps, and each later step would ignore the earlier
        ones.

        Example:
            >>> Zamba2ForCausalLM._validate_prefill_config(2048, 2048)
        """
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"Zamba2 on Neuron prefills each prompt in one step, but "
                f"max_num_batched_tokens={max_num_batched_tokens} is smaller than "
                f"max_model_len={max_model_len}. Set max_num_batched_tokens to "
                "max_model_len."
            )
