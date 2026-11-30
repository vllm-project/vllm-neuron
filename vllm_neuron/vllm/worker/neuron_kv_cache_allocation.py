# SPDX-License-Identifier: Apache-2.0
"""Provide cache allocation geometry for the Neuron model runners."""

import math
from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def model_class_prefill_checkpoint_alignment(vllm_config) -> int | None:
    """Return the token alignment of the model's recurrent prefill checkpoints.

    A model that saves the recurrent state inside a prefill declares the token
    alignment of that checkpoint on its state specs. A state saved at a
    multiple of this alignment equals the state of a cold prefill. The
    platform keeps each block and each prefix match unit a multiple of it.

    Args:
        vllm_config: The vLLM configuration of the served model.

    Returns:
        The least common multiple of the declared alignments, or None when the
        model class declares no prefill checkpoint.

    Example:
        >>> model_class_prefill_checkpoint_alignment(vllm_config)  # doctest: +SKIP
        128
    """
    from vllm.model_executor.models import ModelRegistry

    model_config = vllm_config.model_config
    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    get_specs = getattr(model_cls, "get_mamba_specs_from_config", None)
    if get_specs is None:
        return None
    alignments = [
        spec.prefill_checkpoint_alignment
        for spec in get_specs(vllm_config)
        if spec.num_prefill_checkpoint_blocks and spec.prefill_checkpoint_alignment
    ]
    return math.lcm(*alignments) if alignments else None


def check_state_checkpoint_grid(
    layer_name: str, spec: MambaSpec, hash_block_size: int | None = None
) -> None:
    """Check that a recurrent cache stays on the checkpoint grid of its layer.

    The check applies with prefix caching (``mamba_cache_mode="align"``) only.
    That mode saves the recurrent state at block ends and resumes it at prefix
    hits. A state saved at a multiple of ``spec.prefill_checkpoint_alignment``
    equals the state of a cold prefill. Off this grid, a resumed prefill uses
    other chunks than a cold prefill, and the output drifts.

    Args:
        layer_name: The name of the recurrent layer, for the error message.
        spec: The cache specification of the layer.
        hash_block_size: The prefix match unit in tokens, or None when it is
            not known yet.

    Raises:
        ValueError: If the recurrent block or the prefix match unit is not a
            multiple of the checkpoint alignment of the layer.

    Example:
        >>> spec = MambaSpec(
        ...     block_size=512, shapes=((4,),), dtypes=(torch.float32,),
        ...     mamba_cache_mode="align", num_prefill_checkpoint_blocks=1,
        ...     prefill_checkpoint_alignment=128,
        ... )
        >>> check_state_checkpoint_grid("layers.0.linear_attn", spec, 256)
    """
    alignment = spec.prefill_checkpoint_alignment
    if (
        spec.mamba_cache_mode != "align"
        or not spec.num_prefill_checkpoint_blocks
        or not alignment
    ):
        return
    if spec.block_size % alignment:
        raise ValueError(
            f"The recurrent block size ({spec.block_size}) of layer "
            f"{layer_name!r} is not a multiple of {alignment}, the recurrent "
            "checkpoint alignment of the layer. A recurrent state saved off this "
            "token grid does not match a cold prefill. Set --block-size to a "
            f"multiple of {alignment}, or remove it."
        )
    if hash_block_size is not None and hash_block_size % alignment:
        raise ValueError(
            f"The prefix match unit ({hash_block_size} tokens) is not a multiple "
            f"of {alignment}, the recurrent checkpoint alignment of layer "
            f"{layer_name!r}. A prefix hit off this token grid resumes a "
            "recurrent state that does not match a cold prefill. Set "
            f"--prefix-match-unit and --block-size to multiples of {alignment}."
        )


def model_class_state_page_size(vllm_config) -> int | None:
    """Return the state page size that the hybrid block-size alignment uses.

    vLLM's ``Platform._align_hybrid_block_size`` reads the state page from
    the registered model class, not from the loaded model. This mirrors it.

    Args:
        vllm_config: The vLLM configuration of the served model.

    Returns:
        The largest state page in bytes, or None when the model class
        reports no recurrent state.

    Example:
        >>> model_class_state_page_size(vllm_config)  # doctest: +SKIP
        425984
    """
    from vllm.model_executor.models import ModelRegistry

    model_config = vllm_config.model_config
    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    if hasattr(model_cls, "get_mamba_specs_from_config"):
        specs = model_cls.get_mamba_specs_from_config(vllm_config)
        return max((spec.page_size_bytes for spec in specs), default=None)
    if hasattr(model_cls, "get_mamba_state_shape_from_config"):
        return MambaSpec(
            shapes=model_cls.get_mamba_state_shape_from_config(vllm_config),
            dtypes=model_cls.get_mamba_state_dtype_from_config(vllm_config),
            block_size=-1,
        ).page_size_bytes
    return None


def hybrid_kernel_block_alignment(vllm_config: "VllmConfig", backend_cls: type) -> int:
    """Return the kernel block alignment that the hybrid block-size alignment uses.

    The value is the smallest kernel block that the attention backend
    supports. vLLM's ``Platform._align_hybrid_block_size`` raises it to 128
    tokens for an MLA model, so this function does the same. The Neuron
    attention backend supports each block size, so its value is 1.

    Args:
        vllm_config: The vLLM configuration of the served model.
        backend_cls: The attention backend that the alignment uses.

    Returns:
        The kernel block alignment in tokens.

    Example:
        >>> from types import SimpleNamespace
        >>> from vllm_neuron.vllm.attention.attn import NeuronAttentionBackend
        >>> config = SimpleNamespace(model_config=SimpleNamespace(use_mla=False))
        >>> hybrid_kernel_block_alignment(config, NeuronAttentionBackend)
        1
    """
    from vllm.config.vllm import set_current_vllm_config
    from vllm.v1.attention.backend import MultipleOf

    # A backend can read the current config to report its kernel blocks.
    with set_current_vllm_config(vllm_config):
        sizes = backend_cls.get_supported_kernel_block_sizes()
    alignment = min(
        size.base if isinstance(size, MultipleOf) else size for size in sizes
    )
    if vllm_config.model_config.use_mla:
        alignment = max(alignment, 128)
    return alignment


def attention_page_bytes_per_token(vllm_config: "VllmConfig") -> int:
    """Return the attention cache bytes of one token in one layer on one rank.

    vLLM's ``Platform._align_hybrid_block_size`` sizes the attention page
    from this value. A layer keeps a key and a value of ``head_size``
    elements for each KV head of the rank. An MLA layer keeps one latent
    vector and no value. The element size comes from ``--kv-cache-dtype``,
    or from the model dtype for ``auto``. Neuron has no packed K/V layout, so
    this function does not model the TurboQuant and UltraQuant layouts.

    Args:
        vllm_config: The vLLM configuration of the served model.

    Returns:
        The attention bytes of one token in one layer.

    Example:
        >>> from types import SimpleNamespace
        >>> model_config = SimpleNamespace(
        ...     dtype=torch.bfloat16, use_mla=False,
        ...     get_num_kv_heads=lambda parallel_config: 1,
        ...     get_head_size=lambda: 256,
        ... )
        >>> attention_page_bytes_per_token(SimpleNamespace(
        ...     model_config=model_config, parallel_config=None,
        ...     cache_config=SimpleNamespace(cache_dtype="auto"),
        ... ))
        1024
    """
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

    model_config = vllm_config.model_config
    cache_dtype = vllm_config.cache_config.cache_dtype
    if cache_dtype == "auto":
        dtype = model_config.dtype
    else:
        dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_dtype]
    num_caches = 1 if model_config.use_mla else 2
    num_kv_heads = model_config.get_num_kv_heads(vllm_config.parallel_config)
    dtype_size = torch.empty((), dtype=dtype).element_size()
    return num_caches * num_kv_heads * model_config.get_head_size() * dtype_size


def dense_kv_page_size(spec: KVCacheSpec) -> int | None:
    """Return the dense K/V bytes of one attention block.

    Args:
        spec: The cache specification for one layer.

    Returns:
        The dense K/V page size in bytes, or None for a non-attention layer.

    Raises:
        ValueError: If the attention page holds more than the K/V data.

    Example:
        >>> spec = FullAttentionSpec(
        ...     block_size=4, num_kv_heads=1, head_size=4, dtype=torch.bfloat16,
        ... )
        >>> dense_kv_page_size(spec)
        64
    """
    if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
        return None
    num_caches = 1 if isinstance(spec, MLAAttentionSpec) else 2
    dtype_size = torch.empty((), dtype=spec.dtype).element_size()
    dense_size = (
        num_caches * spec.num_kv_heads * spec.block_size * spec.head_size * dtype_size
    )
    if dense_size != spec.unpadded_page_size_bytes:
        raise ValueError(
            "The attention page contains extra state. Use a cache format "
            "with a separate dense K/V page."
        )
    return dense_size


def dense_attention_page_size(spec: KVCacheSpec) -> int | None:
    """Return the dense attention page size when a padded page needs it.

    Args:
        spec: The cache specification for one layer.

    Returns:
        The dense page size in bytes, or None when the pool page is dense.

    Example:
        >>> spec = FullAttentionSpec(
        ...     block_size=4, num_kv_heads=1, head_size=4,
        ...     dtype=torch.bfloat16, page_size_padded=160,
        ... )
        >>> dense_attention_page_size(spec)
        64
    """
    if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
        return None
    padded_size = getattr(spec, "page_size_padded", None)
    if padded_size is None:
        return None
    dense_size = dense_kv_page_size(spec)
    if dense_size is None or dense_size >= padded_size:
        return None
    return dense_size
