# SPDX-License-Identifier: Apache-2.0
"""Define the Neuron model-runner selection and validation policy."""

from __future__ import annotations

from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder
import sys
from typing import TYPE_CHECKING, NamedTuple

import vllm.envs as vllm_envs

from vllm_neuron import envs as neuron_envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Largest in-flight batch count the runner is known to survive. See
# _apply_max_concurrent_batches. Depth 6 corrupts ``input_ids``, so a request above this is
# refused rather than served. Do not raise it without re-testing generated output.
NEURON_MAX_BATCH_QUEUE_DEPTH = 4

# Smallest in-flight batch count that still gives a batch queue at all. ``EngineCore`` builds
# the queue only above 1, so depth 1 leaves async scheduling on while every step runs serially,
# which is worse than the upstream default. Refuse it rather than serve it.
NEURON_MIN_BATCH_QUEUE_DEPTH = 2


# Model architectures the V2 runner cannot serve, so they fall back to V1. This is a
# denylist: any "generate" model runs on V2 by default unless its architecture name is
# listed here. Names match the registry keys in vllm_neuron/model/registry.py.
#
# The synthetic test models run their forward eagerly on device (no compiled graph),
# and the V2 forward adapter's device-state update is compiled-only, so they crash on
# V2 at the first step. They do not set enforce_eager, so the eager check below
# cannot catch them.
UNSUPPORTED_V2_NEURON_RUNNER_ARCHITECTURES = frozenset(
    {"SyntheticNeuronModel", "SyntheticStackedNeuronModel"}
)

# MoE architectures whose V2 bring-up is validated, so V2 is their default runner.
# For these the MoE, expert-parallel (including EP with data parallelism),
# sliding-window and embedding/LM-head component-DP configurations route to V2
# by default. Other MoE architectures keep those
# features opt-in (default V1, explicit VLLM_USE_V2_MODEL_RUNNER=1 honored).
# Giga-kernel decode follows the architecture's default (see gk_decode below).
_V2_DEFAULT_MOE_ARCHITECTURES = frozenset({"GptOssForCausalLM"})

# Multimodal architectures that the V2 runner serves by default as one
# monolithic server (encoder and language model in one process). A multimodal
# serving mode that V2 does not support is recorded unsupported and routes to
# V1. Any other multimodal architecture stays unsupported.
V2_MULTIMODAL_ARCHITECTURES = frozenset(
    {"Qwen3VLForConditionalGeneration", "Qwen3ASRForConditionalGeneration"}
)

# Hybrid architectures whose Neuron model keeps its recurrent state in Model
# Runner V1: the Qwen3.5 model (vllm_neuron/model/qwen3_5) declares its DeltaNet
# layers in a HybridKVSpec, and the V1 runner holds their state rows and
# snapshots. The model declares no RecurrentLayerSpec, so V2 cannot serve it,
# and these architectures default to V1.
V1_HYBRID_ARCHITECTURES = frozenset(
    {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}
)

# Neuron component data-parallel fields. These shard attention/embedding/MLP/LM-head work across cores
# and are NOT covered by vLLM's data_parallel_size, so they are read from neuron_config directly.
# draft_mlp_dp_size is not listed: it shards only the speculative draft's MLP, and the V2 runner
# counts it as a cross-DP collective when speculative decoding is configured
# (NeuronModelRunnerV2._dp_collectives_active), so it needs no routing rule.
_COMPONENT_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "mlp_dp_size",
    "lm_head_dp_size",
)

# Component-DP forms the V2 runner serves. Embedding and LM-head DP run entirely
# inside the compiled graph (gather over the DP group, index_select the local
# slice back), so the runner only has to keep the DP group dispatching the same
# shape (_dp_sync_shape), as it does for expert parallelism. Attention/MLP DP
# shard host-visible state and stay unsupported.
_V2_COMPONENT_DP_FIELDS = frozenset({"embedding_dp_size", "lm_head_dp_size"})

V2_COMPATIBLE_SCHEDULER_CLASSES = frozenset(
    {
        "vllm.v1.core.sched.scheduler.Scheduler",
        "vllm.v1.core.sched.async_scheduler.AsyncScheduler",
        "vllm_neuron.vllm.core.scheduler.NeuronScheduler",
        "vllm_neuron.vllm.core.scheduler.NeuronAsyncScheduler",
    }
)


def _model_architectures(model_config: object) -> list[str]:
    """Return the model architecture names.

    Read ``model_config.architectures`` and fall back to
    ``model_config.hf_config.architectures``. Accept only a nonempty list or
    tuple so partially populated configurations do not raise an error.

    Args:
        model_config: Model configuration to inspect.

    Returns:
        Architecture names, or an empty list when none are available.
    """
    for source in (model_config, getattr(model_config, "hf_config", None)):
        archs = getattr(source, "architectures", None)
        if isinstance(archs, (list, tuple)) and archs:
            return [str(arch) for arch in archs]
    return []


class NeuronModelRunnerPolicy(NamedTuple):
    """Describe whether the runner is enabled and why it may be unsupported.

    Attributes:
        default_enabled: Whether the configuration is eligible by default.
        unsupported_features: Configuration features the runner cannot serve.
    """

    default_enabled: bool
    unsupported_features: tuple[str, ...] = ()


def _parallel_degree(config: object, name: str) -> int:
    """Read a parallelism degree from a configuration object.

    Treat an absent or noninteger field as degree one so partially populated
    configurations represent the feature as disabled.

    Args:
        config: Configuration object to inspect.
        name: Attribute that stores the parallelism degree.

    Returns:
        The integer degree, or ``1`` when the field is unavailable or invalid.
    """
    value = getattr(config, name, 1)
    return value if isinstance(value, int) else 1


def _active_component_dp_fields(neuron_cfg: dict) -> frozenset[str]:
    """Return the component-DP fields whose degree exceeds one.

    Component DP shards attention/embedding/MLP/LM-head work across cores and is
    not represented by vLLM's ``data_parallel_size``, so it must be checked from
    the Neuron configuration directly.

    Args:
        neuron_cfg: The ``additional_config["neuron_config"]`` dictionary.

    Returns:
        The field names whose value is a valid integer greater than one.
    """
    active = set()
    for name in _COMPONENT_DP_FIELDS:
        value = neuron_cfg.get(name, 1)
        if isinstance(value, int) and not isinstance(value, bool) and value > 1:
            active.add(name)
    return frozenset(active)


def _is_component_dp_expert_marker(model_config: object) -> bool:
    """Return whether ``is_moe`` only reflects the component-DP expert marker.

    ``NeuronPlatform._maybe_enable_moe_for_component_dp`` sets ``num_experts=1``
    on a dense model that runs component DP with ``data_parallel_size > 1``, so
    vLLM keeps every DP rank in one distributed world. The platform hook runs
    before the model-runner validation, so the policy can see the marker. A model
    with one expert has no routing and is served as dense.

    Args:
        model_config: Model configuration to inspect.

    Returns:
        ``True`` when the configuration reports exactly one expert.
    """
    get_num_experts = getattr(model_config, "get_num_experts", None)
    return callable(get_num_experts) and get_num_experts() == 1


# The DFlash draft architecture that the V2 runner serves. Candidate-head
# drafts and other DFlash variants stay on V1.
_V2_DFLASH_DRAFT_ARCHITECTURES = frozenset({"DFlashDraftModel"})


def has_moe_target(model_config: object, parallel_config: object) -> bool:
    """Return whether a speculative target uses experts.

    A dense model that carries only the component-DP expert marker does not
    count. Expert parallelism counts.

    Args:
        model_config: Model configuration of the target.
        parallel_config: Parallel configuration of the engine.

    Returns:
        True for a Mixture-of-Experts target or expert parallelism.

    Example:
        >>> has_moe_target(model_config, parallel_config)  # doctest: +SKIP
        False
    """
    return bool(
        getattr(model_config, "is_moe", False)
        and not _is_component_dp_expert_marker(model_config)
    ) or bool(getattr(parallel_config, "enable_expert_parallel", False))


def _is_hybrid(model_config: object) -> bool:
    """Return whether the model has recurrent-state layers.

    Accept only the boolean ``True`` that ``ModelConfig.is_hybrid`` gives, so
    a partially populated configuration does not count as hybrid.

    Args:
        model_config: Model configuration to inspect.

    Returns:
        True for a hybrid model.

    Example:
        >>> _is_hybrid(SimpleNamespace(is_hybrid=True))  # doctest: +SKIP
        True
    """
    return getattr(model_config, "is_hybrid", False) is True


def _serves_hybrid_on_v1(model_config: object) -> bool:
    """Return whether Model Runner V1 keeps the recurrent state of this model.

    Args:
        model_config: Model configuration to inspect.

    Returns:
        True for a hybrid model of ``V1_HYBRID_ARCHITECTURES``.

    Example:
        >>> cfg = SimpleNamespace(
        ...     is_hybrid=True,
        ...     hf_config=SimpleNamespace(architectures=["Qwen3_5ForConditionalGeneration"]),
        ... )
        >>> _serves_hybrid_on_v1(cfg)  # doctest: +SKIP
        True
    """
    return _is_hybrid(model_config) and bool(
        V1_HYBRID_ARCHITECTURES.intersection(_model_architectures(model_config))
    )


def _has_sliding_window(model_config: object) -> bool:
    """Return whether the model uses sliding-window attention.

    Args:
        model_config: Model configuration of the target.

    Returns:
        True when the model reports a sliding window.

    Example:
        >>> _has_sliding_window(model_config)  # doctest: +SKIP
        False
    """
    get_sliding_window = getattr(model_config, "get_sliding_window", None)
    return callable(get_sliding_window) and get_sliding_window() is not None


def _v2_dflash_unsupported_features(vllm_config: object) -> list[str]:
    """Return the features of a DFlash configuration that V2 cannot serve yet.

    The V2 DFlash path is validated with a dense full-attention target, one
    engine per tensor-parallel group and an unpacked KV cache. Prefix caching
    is served: the draft layers keep their KV in the KV-cache group of the
    target, so a cached block holds the draft KV of its positions as well.

    Args:
        vllm_config: Complete vLLM configuration with a DFlash
            ``speculative_config``.

    Returns:
        Unsupported feature names, empty when V2 can serve the configuration.
    """
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    speculative_config = getattr(vllm_config, "speculative_config", None)
    unsupported = []
    # The runners look the draft model up by this name in the Neuron registry.
    draft_arch = getattr(
        getattr(speculative_config, "draft_model_config", None), "architecture", None
    )
    if isinstance(draft_arch, str) and draft_arch not in _V2_DFLASH_DRAFT_ARCHITECTURES:
        unsupported.append(f"DFlash draft architecture {draft_arch}")
    if _parallel_degree(parallel_config, "data_parallel_size") > 1:
        unsupported.append("DFlash with data parallelism")
    if _parallel_degree(parallel_config, "decode_context_parallel_size") > 1:
        unsupported.append("DFlash with decode context parallelism")
    if has_moe_target(model_config, parallel_config):
        unsupported.append("DFlash with a Mixture-of-Experts target")
    if _has_sliding_window(model_config):
        unsupported.append("DFlash with a sliding-window target")
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        unsupported.append("DFlash with KV transfer")
    if _neuron_config_dict(vllm_config).get("fp8_packed_kv"):
        unsupported.append("DFlash with packed FP8 KV")
    return unsupported


def _v2_verify_unsupported_features(vllm_config: object) -> list[str]:
    """Return the features that the V2 verify graph cannot serve.

    The verify graph runs without decode-context parallelism. It accepts
    drafts greedily, or with synthetic acceptance, and cannot apply another
    acceptance rule. EAGLE3 and MTP share this graph.

    Args:
        vllm_config: Complete vLLM configuration with a ``speculative_config``.

    Returns:
        The unsupported features, or an empty list.

    Example:
        >>> _v2_verify_unsupported_features(cfg)  # doctest: +SKIP
        []
    """
    unsupported = []
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if _parallel_degree(parallel_config, "decode_context_parallel_size") > 1:
        unsupported.append("speculative decoding with decode-context parallelism")
    speculative_config = getattr(vllm_config, "speculative_config", None)
    rejection_method = getattr(
        speculative_config, "rejection_sample_method", "standard"
    )
    if rejection_method not in ("standard", "synthetic"):
        unsupported.append(f"rejection sampling method '{rejection_method}'")
    return unsupported


def _v2_mtp_unsupported_features(vllm_config: object) -> list[str]:
    """Return the MTP speculative decoding features that V2 cannot serve.

    These are the limits of MTP on the V2 verify graph. The ones that EAGLE3
    shares come from ``_v2_verify_unsupported_features``. Model Runner V1 has
    no MTP path, so a configuration with an entry here fails at startup.

    ``NeuronMTPSpeculator`` checks the target model itself. It rejects a
    target that is not hybrid, and expert parallelism across data-parallel
    ranks. It serves a hybrid Mixture-of-Experts target. A target that V2
    does not serve by default fails earlier, in ``_raise_if_v2_only``.

    Args:
        vllm_config: Complete vLLM configuration with an MTP draft.

    Returns:
        The unsupported MTP features, or an empty list.

    Example:
        >>> _v2_mtp_unsupported_features(cfg)  # doctest: +SKIP
        []
    """
    unsupported = []
    model_config = getattr(vllm_config, "model_config", None)
    if _has_sliding_window(model_config):
        unsupported.append("MTP with sliding-window attention")
    unsupported.extend(_v2_verify_unsupported_features(vllm_config))
    if _neuron_config_dict(vllm_config).get("debug_logits_dir") is not None:
        unsupported.append("MTP with debug logits")
    return unsupported


_OFFLOADING_CONNECTORS = frozenset({"OffloadingConnector", "NeuronOffloadingConnector"})


def _uses_kv_offloading(vllm_config: object) -> bool:
    """Return whether the configuration offloads the KV cache to the CPU.

    The offloading connector comes from ``kv_transfer_config``, directly or
    as a child of a MultiConnector. ``--kv-offloading-size`` selects
    offloading too. For the native backend, the platform changes that flag
    into a ``kv_transfer_config`` (see
    ``NeuronPlatform._resolve_neuron_kv_offloading_size``). The runner
    decision can come before or after that change, so this check accepts
    both forms.

    Args:
        vllm_config: Complete vLLM configuration to evaluate.

    Returns:
        True when the configuration offloads the KV cache to the CPU.

    Example:
        >>> _uses_kv_offloading(cfg)  # doctest: +SKIP
        False
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "kv_offloading_size", None) is not None:
        return True
    kv_config = getattr(vllm_config, "kv_transfer_config", None)
    name = getattr(kv_config, "kv_connector", None)
    if name in _OFFLOADING_CONNECTORS:
        return True
    if name != "MultiConnector":
        return False
    extra = getattr(kv_config, "kv_connector_extra_config", None)
    children = extra.get("connectors", []) if isinstance(extra, dict) else []
    return any(
        isinstance(child, dict) and child.get("kv_connector") in _OFFLOADING_CONNECTORS
        for child in children
    )


def _v2_hybrid_unsupported_features(vllm_config: object) -> list[str]:
    """Return the hybrid-model features that Model Runner V2 cannot serve.

    Model Runner V2 keeps recurrent state in the fixed or aligned cache mode.
    Only an MTP speculator keeps the recurrent state of a speculative target.
    It works in both modes, so MTP runs with prefix caching.

    The Neuron CPU offloading connector registers attention layers only. It
    raises an error at the first recurrent layer (``register_kv_caches``),
    after the model loads. Without prefix caching, vLLM fails before that
    with an assertion that does not give the cause. Thus a hybrid model with
    KV offloading stops here, with one clear error before the model loads.

    Args:
        vllm_config: Complete vLLM configuration of a hybrid model.

    Returns:
        The unsupported hybrid features, or an empty list.

    Example:
        >>> _v2_hybrid_unsupported_features(cfg)  # doctest: +SKIP
        []
    """
    unsupported = []
    cache_config = getattr(vllm_config, "cache_config", None)
    mode = getattr(cache_config, "mamba_cache_mode", None)
    if mode not in (None, "none", "align"):
        unsupported.append(f"recurrent cache mode '{mode}'")
    if _uses_kv_offloading(vllm_config):
        unsupported.append("hybrid model with KV offloading")
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return unsupported
    method = getattr(speculative_config, "method", None)
    if method != "mtp":
        unsupported.append(f"{method} speculative decoding on a hybrid model")
    return unsupported


def _v2_multimodal_unsupported_features(vllm_config: object) -> list[str]:
    """Return the features that V2 does not serve with a multimodal model.

    V2 serves a multimodal model as one monolithic generate server with tensor
    parallelism, as replicas of that server with data parallelism, as the
    encoder-only (VE) and language-only (PD) pools of an EPD deployment, and
    as the language-only P and D pools of a VE + P + D deployment. Pooling,
    prompt embeddings, speculative decoding, and other KV transfer pools are
    not brought up yet.

    Args:
        vllm_config: Configuration with a multimodal model.

    Returns:
        The unsupported feature names.

    Example:
        >>> _v2_multimodal_unsupported_features(cfg)  # doctest: +SKIP
        ['multimodal model with speculative decoding']
    """
    model_config = getattr(vllm_config, "model_config", None)
    features = []
    if getattr(model_config, "runner_type", None) == "pooling":
        features.append("multimodal model with pooling")
    if getattr(model_config, "enable_prompt_embeds", False):
        features.append("multimodal model with prompt embeddings")
    if getattr(vllm_config, "speculative_config", None) is not None:
        features.append("multimodal model with speculative decoding")
    if getattr(vllm_config, "kv_transfer_config", None) is not None and not (
        _is_v2_epd_kv_pool(vllm_config)
    ):
        features.append("multimodal model with KV transfer")
    return features


def _is_v2_epd_kv_pool(vllm_config: object) -> bool:
    """Whether the KV transfer belongs to a P or D pool of a VE + P + D deployment.

    P is language-only, a kv_producer, and an EC consumer. D is language-only,
    a kv_consumer, and has no EC transfer. Other multimodal KV pools stay on
    Model Runner V1.

    Args:
        vllm_config: Configuration with a ``kv_transfer_config``.

    Returns:
        True for a language-only P pool or a language-only D pool.
    """
    additional = getattr(vllm_config, "additional_config", None)
    if not (isinstance(additional, dict) and additional.get("mm_language_model_only")):
        return False
    kv = vllm_config.kv_transfer_config
    ec = getattr(vllm_config, "ec_transfer_config", None)
    producer = getattr(kv, "is_kv_producer", False) is True
    consumer = getattr(kv, "is_kv_consumer", False) is True
    if producer and not consumer:
        return (
            getattr(ec, "is_ec_consumer", False) is True
            and getattr(ec, "is_ec_producer", False) is not True
        )
    if consumer and not producer:
        return ec is None
    return False


def _is_v2_epd_ec_pool(vllm_config: object) -> bool:
    """Whether the EC transfer belongs to an EPD pool that V2 serves.

    V2 serves both pools of a supported multimodal architecture: the
    encoder-only pool (VE) produces encoder-cache entries, and the
    language-only pool (PD) consumes them.

    Args:
        vllm_config: Configuration with an ``ec_transfer_config``.

    Returns:
        True for an EC producer that is an encoder-only pool, or an EC
        consumer that is a language-only pool.
    """
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None or not V2_MULTIMODAL_ARCHITECTURES.intersection(
        _model_architectures(model_config)
    ):
        return False
    ec_config = vllm_config.ec_transfer_config
    is_consumer = getattr(ec_config, "is_ec_consumer", False) is True
    is_producer = getattr(ec_config, "is_ec_producer", False) is True
    multimodal_config = getattr(model_config, "multimodal_config", None)
    encoder_only = getattr(multimodal_config, "mm_encoder_only", False) is True
    additional = getattr(vllm_config, "additional_config", None)
    language_only = isinstance(additional, dict) and bool(
        additional.get("mm_language_model_only")
    )
    if is_consumer == is_producer:
        return False
    return (encoder_only and is_producer) or (language_only and is_consumer)


def _scheduler_class_path(scheduler_cls: object) -> str | None:
    """Return the import path for a scheduler class or configured path."""
    if scheduler_cls is None:
        return None
    if isinstance(scheduler_cls, str):
        return scheduler_cls
    module = getattr(scheduler_cls, "__module__", None)
    qualname = getattr(scheduler_cls, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        return f"{module}.{qualname}"
    return None


def get_neuron_model_runner_v2_policy(
    vllm_config: "VllmConfig",
) -> NeuronModelRunnerPolicy:
    """Build the Neuron model-runner policy for a configuration.

    Args:
        vllm_config: Complete vLLM configuration to evaluate.

    Returns:
        The default eligibility decision and unsupported feature names.
    """
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    unsupported: list[str] = []

    dense_generate = model_config is not None
    is_pooling = False
    v2_default_moe = model_config is not None and bool(
        _V2_DEFAULT_MOE_ARCHITECTURES.intersection(_model_architectures(model_config))
    )
    # MoE/EP with data parallelism needs phase-homogeneous traffic across the DP
    # group: the V2 cross-DP shape sync raises on mixed prefill/decode phases.
    # V1 has the same limitation; production wide-EP keeps each fleet
    # single-phase with disaggregated inference. It is admitted for the validated
    # architectures, and elsewhere only behind the experimental
    # VLLM_NEURON_ALLOW_V2_WIDE_EP gate.
    allow_wide_ep = v2_default_moe or neuron_envs.VLLM_NEURON_ALLOW_V2_WIDE_EP
    if model_config is None:
        unsupported.append("missing model configuration")
    else:
        runner_type = getattr(model_config, "runner_type", None)
        is_pooling = runner_type == "pooling"
        if runner_type not in ("generate", "pooling"):
            unsupported.append(f"runner type '{runner_type}'")
            dense_generate = False
        if getattr(model_config, "is_moe", False) and not (
            _is_component_dp_expert_marker(model_config)
        ):
            # MoE defaults to V1 outside _V2_DEFAULT_MOE_ARCHITECTURES, but is
            # not recorded unsupported, so an explicit VLLM_USE_V2_MODEL_RUNNER=1
            # request is honored. MoE with data parallelism: see allow_wide_ep.
            if not v2_default_moe:
                dense_generate = False
            if (
                _parallel_degree(parallel_config, "data_parallel_size") > 1
                and not allow_wide_ep
            ):
                unsupported.append("Mixture-of-Experts with data parallelism")
        if getattr(model_config, "is_attention_free", False):
            unsupported.append("attention-free model")
            dense_generate = False
        if getattr(model_config, "is_encoder_decoder", False):
            unsupported.append("encoder-decoder model")
            dense_generate = False
        if getattr(model_config, "multimodal_config", None) is not None:
            if V2_MULTIMODAL_ARCHITECTURES.intersection(
                _model_architectures(model_config)
            ):
                unsupported.extend(_v2_multimodal_unsupported_features(vllm_config))
            else:
                dense_generate = False
                unsupported.append("multimodal model")
        if getattr(model_config, "logits_processors", None):
            unsupported.append("custom logits processors")
        # On-device sampling gathers raw logits, so only the raw logprobs modes
        # are supported; route processed/unknown modes to V1.
        logprobs_mode = getattr(model_config, "logprobs_mode", None)
        if isinstance(logprobs_mode, str) and logprobs_mode not in (
            "raw_logprobs",
            "raw_logits",
        ):
            unsupported.append(f"logprobs mode '{logprobs_mode}'")
        unsupported_arch = next(
            (
                arch
                for arch in _model_architectures(model_config)
                if arch in UNSUPPORTED_V2_NEURON_RUNNER_ARCHITECTURES
            ),
            None,
        )
        if unsupported_arch is not None:
            unsupported.append(f"model architecture {unsupported_arch}")
            dense_generate = False

    if getattr(vllm_config, "diffusion_config", None) is not None:
        unsupported.append("diffusion model")
        dense_generate = False
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None:
        method = getattr(speculative_config, "method", None)
        if method == "eagle3":
            # EAGLE3 runs on V2 by default, also with a Mixture-of-Experts
            # target and with dense data parallelism (every dense DP rank is an
            # independent DP=1 engine). Mixture-of-Experts or expert
            # parallelism with data parallelism keeps the plain V2 posture: V2
            # by default for _V2_DEFAULT_MOE_ARCHITECTURES, V1 by default
            # elsewhere, where the checks above record it unsupported unless
            # allow_wide_ep holds. Decode-context parallelism runs on V1.
            # Component DP is checked below. The packed FP8 K layout needs no
            # entry here: the draft layers bind the same packed cache view as
            # the target layers. The platform gives a dense component-DP model
            # one expert; that model is served as dense.
            dense_generate = v2_default_moe or not (
                _parallel_degree(parallel_config, "data_parallel_size") > 1
                and has_moe_target(model_config, parallel_config)
            )
            unsupported.extend(_v2_verify_unsupported_features(vllm_config))
        elif method == "dflash":
            # DFlash runs on V2 by default, except the combinations recorded
            # unsupported here.
            unsupported.extend(_v2_dflash_unsupported_features(vllm_config))
        elif method == "mtp":
            # MTP runs on V2 with a hybrid target, except the combinations
            # recorded unsupported here.
            unsupported.extend(_v2_mtp_unsupported_features(vllm_config))
        else:
            dense_generate = False
            unsupported.append("speculative decoding")
    if model_config is not None and getattr(model_config, "is_hybrid", False):
        unsupported.extend(_v2_hybrid_unsupported_features(vllm_config))
    # MRv2 supports KV transfer for dense models and admitted EAGLE3.
    # Configurations that use unsupported model types, parallelism modes, or
    # serving features continue to use MRv1.
    if getattr(
        vllm_config, "ec_transfer_config", None
    ) is not None and not _is_v2_epd_ec_pool(vllm_config):
        unsupported.append("EC transfer")
    if getattr(vllm_config, "weight_transfer_config", None) is not None:
        unsupported.append("weight transfer")

    if cache_config is not None:
        # Native CPU KV offloading runs on V2: platform.py redirects it to
        # NeuronOffloadingConnector, whose worker handles the V2 cache layout
        # and whose store fence rides ActiveKVConnector.pre_forward. The other
        # backends have no Neuron adapter, so they still route to V1.
        if getattr(cache_config, "kv_offloading_size", None) is not None:
            backend = getattr(cache_config, "kv_offloading_backend", "native")
            if backend != "native" or vllm_envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
                unsupported.append(f"KV offloading backend {backend!r}")
        if getattr(cache_config, "kv_sharing_fast_prefill", False):
            unsupported.append("KV sharing fast prefill")

    if parallel_config is not None:
        # Replica data parallelism (data_parallel_size > 1) IS supported. For a dense
        # model upstream treats DP ranks as fully independent replicas: it sets
        # data_parallel_size to 1 inside each engine-core process and uses the plain
        # EngineCoreProc rather than DPEngineCoreProc, which is MoE-only
        # (vllm/v1/engine/core.py). No cross-DP collective fires either, so there is no
        # lockstep or dummy-batch requirement.
        #
        # Component DP (attention/embedding/mlp/lm_head DP, set in neuron_config) is a
        # different feature with its own check below (_V2_COMPONENT_DP_FIELDS),
        # independent of this gate and of disaggregated inference. See
        # test_component_dp_still_routes_to_v1.
        if getattr(parallel_config, "enable_expert_parallel", False):
            # Expert parallelism defaults to V1 outside
            # _V2_DEFAULT_MOE_ARCHITECTURES, but is not recorded unsupported, so
            # an explicit VLLM_USE_V2_MODEL_RUNNER=1 request is honored. EP with
            # data parallelism: see allow_wide_ep.
            if not v2_default_moe:
                dense_generate = False
            if (
                _parallel_degree(parallel_config, "data_parallel_size") > 1
                and not allow_wide_ep
            ):
                unsupported.append("expert parallelism with data parallelism")
        if _parallel_degree(parallel_config, "prefill_context_parallel_size") > 1:
            unsupported.append("prefill context parallelism")
        if _parallel_degree(parallel_config, "pipeline_parallel_size") > 1:
            unsupported.append("pipeline parallelism")
        if getattr(parallel_config, "enable_dbo", False):
            unsupported.append("dual batch overlap")
        if getattr(parallel_config, "enable_elastic_ep", False):
            unsupported.append("elastic expert parallelism")

    if scheduler_config is not None:
        scheduler_cls = getattr(scheduler_config, "scheduler_cls", None)
        scheduler_path = _scheduler_class_path(scheduler_cls)
        if scheduler_cls is not None and (
            scheduler_path not in V2_COMPATIBLE_SCHEDULER_CLASSES
        ):
            unsupported.append("custom scheduler")

    # These features would be served incorrectly by V2, so route them to V1
    # until the corresponding support lands.
    # The neuron_config lives in additional_config["neuron_config"] (a dict); read it defensively so a
    # partially-populated or absent config never raises here.
    additional = getattr(vllm_config, "additional_config", None)
    if (
        isinstance(additional, dict)
        and "neuron_config" in additional
        and not isinstance(additional["neuron_config"], dict)
    ):
        unsupported.append("malformed neuron_config")
    neuron_cfg = _neuron_config_dict(vllm_config)
    if neuron_cfg.get("decode_context_length_buckets") is not None:
        # The V2 runner serves decode context-length bucketing, also with
        # speculative decoding. It does not agree on the bucket across
        # data-parallel ranks that join cross-DP collectives (expert or
        # component parallelism), so those combinations stay on V1.
        if _parallel_degree(parallel_config, "data_parallel_size") > 1:
            if getattr(parallel_config, "enable_expert_parallel", False):
                unsupported.append(
                    "decode context-length bucketing with expert parallelism "
                    "across data-parallel ranks"
                )
            if _active_component_dp_fields(neuron_cfg):
                unsupported.append(
                    "decode context-length bucketing with component data "
                    "parallelism across data-parallel ranks"
                )

    # MRv2 supports dense disaggregated inference with tensor parallelism and
    # EAGLE3. Connector compatibility is validated during KV transfer setup.
    #
    # A request with a complete transferred prompt prefix can start decoding
    # directly. An incomplete prefix still requires segmented prefill.
    #
    # Embedding/LM-head component DP (_V2_COMPONENT_DP_FIELDS) runs on V2 by
    # default, also with EAGLE3: the idle-rank DP dummy also dispatches the
    # draft graph, whose embedding and LM head gather across the DP ranks.
    # Attention/MLP DP, alone or mixed with the served forms, stays unsupported.
    active_component_dp = _active_component_dp_fields(neuron_cfg)
    if active_component_dp - _V2_COMPONENT_DP_FIELDS:
        unsupported.append("component data parallelism")
    # On-device sampling is required (the compiled adapter returns sampled TOKENS, not logits). ABSENT =
    # enabled by default (do not reject); only an EXPLICIT None disables it. A pooling model samples
    # nothing.
    if (
        not is_pooling
        and "on_device_sampling_config" in neuron_cfg
        and neuron_cfg["on_device_sampling_config"] is None
    ):
        unsupported.append("CPU sampling (on-device sampling disabled)")
    if neuron_cfg.get("tensor_capture") is not None:
        unsupported.append("tensor capture")
    if neuron_cfg.get("tensor_replacement") is not None:
        unsupported.append("tensor replacement")
    # Giga-kernel decode (gk_decode, resolved by the platform in
    # _resolve_gk_decode) follows the default of its architecture, so GPT-OSS
    # GK decode runs on V2. The V2 runner runs the stateless decode graph for it
    # (see vllm_neuron/vllm/worker/v2/stateless_decode.py). That graph writes no
    # debug logits, so a GK server with debug logits stays on V1. Only the decode
    # engine selects gk_decode, so the prefill engines of the same deployment
    # keep their default runner.
    gk_decode = bool(neuron_cfg.get("gk_decode"))
    if gk_decode and neuron_cfg.get("debug_logits_dir") is not None:
        unsupported.append("debug logits with giga-kernel decode")
    if neuron_cfg.get("enable_structured_outputs", False):
        # Sync scheduling masks in the target graph, on the vocab shard of the TP
        # rank, so LM-head DP needs the cross-rank mask exchange that only the
        # stateless decode graph does. Async scheduling samples in a separate graph
        # (nn/split_sampling.py), which serves LM-head DP too. Jump-forward decoding
        # runs its own decode graph (vllm_neuron/vllm/worker/v2/jump_forward.py),
        # and the giga-kernel requirements turn giga-kernel decode off with it. The
        # verify graph has no mask input.
        if speculative_config is not None:
            unsupported.append("structured outputs with speculative decoding")
        async_scheduling = bool(getattr(scheduler_config, "async_scheduling", False))
        lm_head_dp_size = neuron_cfg.get("lm_head_dp_size", 1)
        if (
            not async_scheduling
            and not gk_decode
            and isinstance(lm_head_dp_size, int)
            and lm_head_dp_size > 1
        ):
            unsupported.append("structured outputs with LM-head data parallelism")
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    # A pooling model runs prefill graphs only, and its output is read back in
    # the same step. vLLM turns async scheduling off for pooling by default.
    if is_pooling:
        if getattr(scheduler_config, "async_scheduling", False):
            unsupported.append("pooling with async scheduling")
        if kv_transfer_config is not None:
            unsupported.append("pooling with KV transfer")
    # Prompt embeddings are an operand of the prefill graph only. A decode or
    # verify row that consumes the last prompt position (the decode bootstrap
    # after a KV transfer, or a speculative bootstrap row) has no embedding
    # operand.
    if model_config is not None and getattr(
        model_config, "enable_prompt_embeds", False
    ):
        if kv_transfer_config is not None:
            unsupported.append("prompt embeddings with KV transfer")
        if speculative_config is not None:
            unsupported.append("prompt embeddings with speculative decoding")
    # The opt-in NKI stochastic sampler is wired into the V1 runner only.
    if neuron_cfg.get("stochastic_sampling_backend", "cpu") == "nki":
        unsupported.append("NKI stochastic sampling")
    if model_config is not None:
        # Device eager is unsupported (the adapter's in-graph gathers are compiled-only). CPU-sim eager
        # is a test-only mode that never selects V2 through this policy.
        if getattr(model_config, "enforce_eager", False):
            unsupported.append("eager execution")
        # Sliding-window models default to V1 outside
        # _V2_DEFAULT_MOE_ARCHITECTURES, with or without EAGLE3, but are not
        # recorded unsupported: the V2 runner expresses windowed layers
        # (SlidingWindowSpec groups + host-trimmed block rows), so an explicit
        # VLLM_USE_V2_MODEL_RUNNER=1 request is honored.
        if _has_sliding_window(model_config) and not v2_default_moe:
            dense_generate = False
        if _serves_hybrid_on_v1(model_config):
            dense_generate = False
            unsupported.append("hybrid model with V1 recurrent state")
        elif _is_hybrid(model_config):
            # Model Runner V1 has no recurrent cache, so V2 is the default
            # runner of each hybrid model, also a Mixture-of-Experts,
            # expert-parallel or sliding-window one. A feature that V2 cannot
            # serve stays unsupported, and resolve_neuron_model_runner then
            # fails for the hybrid model (see _raise_if_v2_only).
            dense_generate = True

    return NeuronModelRunnerPolicy(dense_generate, tuple(unsupported))


def _neuron_config_dict(vllm_config: object) -> dict:
    """Return the nested Neuron configuration dictionary.

    Treat absent, malformed, or partially populated configuration data as no
    Neuron overrides.

    Args:
        vllm_config: Configuration object to inspect.

    Returns:
        The ``additional_config["neuron_config"]`` dictionary, or an empty
        dictionary when unavailable.
    """
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return {}
    neuron_cfg = additional.get("neuron_config")
    return neuron_cfg if isinstance(neuron_cfg, dict) else {}


def resolve_neuron_model_runner(vllm_config: "VllmConfig") -> bool:
    """Resolve the model-runner override against the Neuron policy.

    Args:
        vllm_config: Complete vLLM configuration to evaluate.

    Returns:
        ``True`` when the standalone runner should be used.
    """
    override = vllm_envs.VLLM_USE_V2_MODEL_RUNNER
    if override is not None:
        if not override:
            # V1 has no MTP path and no recurrent cache, so it cannot honor
            # the override for MTP or for a hybrid model.
            _raise_if_v2_only(vllm_config, None)
        if override:
            unsupported = get_neuron_model_runner_v2_policy(
                vllm_config
            ).unsupported_features
            if unsupported:
                logger.warning_once(
                    "VLLM_USE_V2_MODEL_RUNNER=1 forces Neuron Model Runner V2 "
                    "with unsupported features (%s); execution may fail.",
                    ", ".join(unsupported),
                )
        return override

    policy = get_neuron_model_runner_v2_policy(vllm_config)
    if not policy.default_enabled or policy.unsupported_features:
        _raise_if_v2_only(vllm_config, policy)
    if not policy.default_enabled:
        return False
    if policy.unsupported_features:
        logger.warning_once(
            "Neuron Model Runner V2 does not yet support %s; using V1.",
            ", ".join(policy.unsupported_features),
        )
        return False
    return True


def _raise_if_v2_only(
    vllm_config: object, policy: NeuronModelRunnerPolicy | None
) -> None:
    """Raise when a configuration selects V1, but V1 cannot serve it.

    Only Model Runner V2 serves MTP speculative decoding. Without this check,
    V1 builds and then fails with an unclear error.

    Only Model Runner V2 serves a hybrid model: V1 has no recurrent cache,
    and it fails on the first recurrent layer of the cache specification.
    A non-MTP speculator on a hybrid target gets its own message, because
    V2 does not serve it either.

    Args:
        vllm_config: Complete vLLM configuration to evaluate.
        policy: The V2 policy of the configuration, or ``None`` when
            ``VLLM_USE_V2_MODEL_RUNNER=0`` selects V1.

    Raises:
        ValueError: If the configuration uses MTP or a hybrid model and does
            not select V2.

    Example:
        >>> _raise_if_v2_only(cfg, policy)  # doctest: +SKIP
        Traceback (most recent call last):
        ...
        ValueError: Only Neuron Model Runner V2 serves MTP speculative decoding...
    """
    speculative_config = getattr(vllm_config, "speculative_config", None)
    method = getattr(speculative_config, "method", None)
    model_config = getattr(vllm_config, "model_config", None)
    if (
        method is not None
        and method != "mtp"
        and getattr(model_config, "is_hybrid", False)
    ):
        if policy is None:
            selection = "VLLM_USE_V2_MODEL_RUNNER=0 selects V1. "
        else:
            selection = ""
        raise ValueError(
            f"Neither Neuron model runner serves {method} speculative decoding "
            f"on a hybrid model. {selection}Model Runner V2 supports hybrid "
            "speculative decoding only with MTP, and Model Runner V1 cannot "
            "update recurrent state after speculative verification. Use MTP on "
            "Model Runner V2, or remove the speculative config."
        )
    if method == "mtp":
        if policy is None:
            raise ValueError(
                "Only Neuron Model Runner V2 serves MTP speculative decoding, but "
                "VLLM_USE_V2_MODEL_RUNNER=0 selects V1. Unset "
                "VLLM_USE_V2_MODEL_RUNNER, or remove the MTP speculative config."
            )
        if policy.unsupported_features:
            reason = "it does not support " + ", ".join(policy.unsupported_features)
            action = "Turn off these features, or remove the MTP speculative config."
        else:
            reason = "it is not the default runner for this model"
            action = (
                "Use a model that Model Runner V2 serves, or remove the MTP "
                "speculative config."
            )
        raise ValueError(
            f"Only Neuron Model Runner V2 serves MTP speculative decoding, and "
            f"{reason}. {action}"
        )
    if not _is_hybrid(model_config) or _serves_hybrid_on_v1(model_config):
        return
    if policy is None:
        raise ValueError(
            "Only Neuron Model Runner V2 serves a hybrid model, but "
            "VLLM_USE_V2_MODEL_RUNNER=0 selects V1. Model Runner V1 has no "
            "recurrent cache. Unset VLLM_USE_V2_MODEL_RUNNER."
        )
    if not policy.unsupported_features:
        # The policy makes V2 the default of each hybrid model.
        return
    raise ValueError(
        "Only Neuron Model Runner V2 serves a hybrid model, and it does not "
        "support " + ", ".join(policy.unsupported_features) + ". Model Runner "
        "V1 has no recurrent cache. Turn off these features."
    )


def cache_neuron_model_runner_decision(
    vllm_config: "VllmConfig",
) -> bool:
    """Cache the model-runner decision on the vLLM configuration.

    Args:
        vllm_config: Configuration that owns the cached server decision.

    Returns:
        The cached model-runner decision.

    Raises:
        TypeError: If an existing cached value is not a Boolean.
    """
    state = vars(vllm_config)
    # Keep the decision under the public property name. deepcopy/pickle retain
    # the instance dictionary, and the patched getter below reads this value
    # instead of recomputing policy in each process.
    key = "use_v2_model_runner"
    if key not in state:
        state[key] = resolve_neuron_model_runner(vllm_config)

    decision = state[key]
    if not isinstance(decision, bool):
        raise TypeError("VllmConfig.use_v2_model_runner must be a bool")
    return decision


def validate_neuron_model_runner(vllm_config: "VllmConfig") -> None:
    """Validate an explicit standalone-runner request.

    Args:
        vllm_config: Complete vLLM configuration to validate.

    Raises:
        ValueError: If the configuration contains unsupported features.
    """
    unsupported = get_neuron_model_runner_v2_policy(vllm_config).unsupported_features
    if unsupported:
        raise ValueError(
            "Neuron Model Runner V2 does not yet support: " + ", ".join(unsupported)
        )


def _run_engine_core_with_cached_neuron_decision(*args, **kwargs):
    """Run EngineCore after installing and caching the Neuron policy.

    Cache the decision before EngineCore normalizes data-parallel state.

    Args:
        *args (Any): Positional arguments for the EngineCore entry point.
        **kwargs (Any): Keyword arguments for the EngineCore entry point,
            including ``vllm_config``.

    Returns:
        Any: The original EngineCore entry point result.

    Raises:
        RuntimeError: If the patch no longer retains the original entry point.
    """
    # The CLI uses spawn, so runtime class patches from the server process are
    # not present in a newly started EngineCore process. The cached bool does
    # survive pickling, making this cache call a no-op for normal server starts.
    patch_vllm_config_for_neuron()
    cache_neuron_model_runner_decision(kwargs["vllm_config"])

    # The engine is a MessageQueue reader too: it reads one response queue for each worker.
    # Those readers are built while EngineCore builds its executor, which the call below
    # starts, so the reader default must change first. The worker processes are covered
    # separately by NeuronWorker.init_device, and the patch is idempotent.
    from vllm_neuron.vllm.patches.shm_reader_spin_patch import (
        apply_shm_reader_spin_patch,
    )

    apply_shm_reader_spin_patch(kwargs["vllm_config"].additional_config)

    from vllm.v1.engine.core import EngineCoreProc

    # EngineCore.__init__ runs the encoder output width probe, which Neuron encoders
    # cannot answer, so the patch must be in place before the call below builds it.
    from vllm_neuron.vllm.patches.ec_output_width_patch import (
        apply_ec_output_width_patch,
    )

    apply_ec_output_width_patch()

    original = getattr(
        EngineCoreProc,
        "_neuron_original_run_engine_core",
        EngineCoreProc.run_engine_core,
    )
    if original is _run_engine_core_with_cached_neuron_decision:
        raise RuntimeError("Neuron EngineCore entrypoint patch lost its original")
    return original(*args, **kwargs)


_run_engine_core_with_cached_neuron_decision._neuron_decision_patch = (  # type: ignore[attr-defined]
    True
)


def _patch_engine_core_entrypoint_for_neuron(engine_core_proc_cls: type) -> None:
    """Patch the EngineCore entry point to cache the Neuron decision.

    Args:
        engine_core_proc_cls: EngineCore process class to patch.
    """
    current = engine_core_proc_cls.run_engine_core
    if getattr(current, "_neuron_decision_patch", False):
        return

    # Save the unwrapped entrypoint once so repeated platform initialization
    # cannot build a wrapper chain or recurse.
    engine_core_proc_cls._neuron_original_run_engine_core = staticmethod(current)
    engine_core_proc_cls.run_engine_core = staticmethod(
        _run_engine_core_with_cached_neuron_decision
    )


_ENGINE_CORE_MODULE = "vllm.v1.engine.core"


class _EngineCorePatchLoader(Loader):
    """Delegate module loading and patch EngineCore before import returns."""

    def __init__(self, loader: Loader, finder: "_EngineCorePatchFinder"):
        self._loader = loader
        self._finder = finder

    def create_module(self, spec):
        create_module = getattr(self._loader, "create_module", None)
        return create_module(spec) if create_module is not None else None

    def exec_module(self, module) -> None:
        self._loader.exec_module(module)
        _patch_engine_core_entrypoint_for_neuron(module.EngineCoreProc)
        self._finder.uninstall()


class _EngineCorePatchFinder(MetaPathFinder):
    """Find EngineCore once and install a post-import patch loader."""

    _neuron_engine_core_finder = True

    def find_spec(self, fullname, path, target=None):
        if fullname != _ENGINE_CORE_MODULE:
            return None

        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _EngineCorePatchLoader(spec.loader, self)
        return spec

    def uninstall(self) -> None:
        if self in sys.meta_path:
            sys.meta_path.remove(self)


def patch_engine_core_for_neuron() -> None:
    """Patch EngineCore now or after its natural import.

    Keep configuration validation lazy by installing a one-shot finder when
    EngineCore has not yet been imported. Replace the spawn target before the
    importing caller reads ``EngineCoreProc.run_engine_core``.
    """
    module = sys.modules.get(_ENGINE_CORE_MODULE)
    if module is not None and hasattr(module, "EngineCoreProc"):
        _patch_engine_core_entrypoint_for_neuron(module.EngineCoreProc)
        return

    if any(
        getattr(finder, "_neuron_engine_core_finder", False) for finder in sys.meta_path
    ):
        return
    sys.meta_path.insert(0, _EngineCorePatchFinder())


_neuron_policy_patch_installed = False
_neuron_policy_import_hook_installed = False


def _apply_max_concurrent_batches(vllm_config_cls: type) -> None:
    """Let a performance run deepen the async batch queue, so the host gets more slack.

    ``max_concurrent_batches`` is a read-only property returning 2 for async scheduling at
    ``pipeline_parallel_size <= 1``, which leaves the host exactly one device step of slack. A
    host critical path longer than that makes the step period host-bound by construction.

    Opt-in, because deeper is not generally correct: the runner keeps one step of sampled tokens
    and reads it as the immediately preceding step, which only holds while one step is
    outstanding. Deeper, that slot goes stale and tokens come out wrong at scattered offsets
    while the rest of the sequence looks healthy. Whoever sets the variable owns proving their
    own output.

    Pipeline parallel keeps the upstream value, where the number must equal the pipeline depth.

    Args:
        vllm_config_cls: The ``VllmConfig`` class to patch.

    Example:
        >>> _apply_max_concurrent_batches(VllmConfig)  # doctest: +SKIP
    """
    requested_depth = neuron_envs.VLLM_NEURON_BATCH_QUEUE_DEPTH
    if requested_depth <= 0:
        # The common case, and every service and test. Upstream owns the depth.
        return
    if not (
        NEURON_MIN_BATCH_QUEUE_DEPTH <= requested_depth <= NEURON_MAX_BATCH_QUEUE_DEPTH
    ):
        # Above the maximum corrupts input_ids. Below the minimum removes the batch queue and
        # serialises every step. Both are worse than upstream, so serve upstream and say so.
        logger.error(
            "Neuron: VLLM_NEURON_BATCH_QUEUE_DEPTH=%d is outside the range the model runner "
            "serves (%d to %d). Below the minimum there is no batch queue at all, and above "
            "the maximum input_ids come out corrupted. Keeping the upstream depth.",
            requested_depth,
            NEURON_MIN_BATCH_QUEUE_DEPTH,
            NEURON_MAX_BATCH_QUEUE_DEPTH,
        )
        return

    existing = vllm_config_cls.__dict__.get("max_concurrent_batches")
    if not isinstance(existing, property):
        # Absent, or no longer a property. Either way there is nothing to wrap, and reading
        # .fget would raise. Guessing another name would be worse than leaving it to upstream.
        logger.debug(
            "Neuron: VllmConfig.max_concurrent_batches is %s, not a property. The "
            "batch-queue depth stays with upstream.",
            type(existing).__name__,
        )
        return
    if getattr(existing.fget, "_neuron_batch_queue_patch", False):
        return

    original_getter = existing.fget

    def max_concurrent_batches(vllm_config: "VllmConfig") -> int:
        # Test our own case first. The upstream getter reads use_v2_model_runner, which
        # resolves and caches the Neuron policy, so do not call it when the answer is ours.
        if (
            vllm_config.scheduler_config.async_scheduling
            and vllm_config.parallel_config.pipeline_parallel_size <= 1
        ):
            return requested_depth
        return original_getter(vllm_config)

    max_concurrent_batches._neuron_batch_queue_patch = True  # type: ignore[attr-defined]
    vllm_config_cls.max_concurrent_batches = property(
        max_concurrent_batches,
        doc=existing.__doc__,
    )


def _apply_neuron_policy_patch(vllm_config_cls: type) -> None:
    _apply_max_concurrent_batches(vllm_config_cls)
    use_model_runner_property = vllm_config_cls.__dict__["use_v2_model_runner"]
    if getattr(use_model_runner_property.fget, "_neuron_policy_patch", False):
        return

    # The getter is intentionally thin: policy is resolved once per server
    # config and every copied config observes that same cached decision.
    def use_model_runner(vllm_config: "VllmConfig") -> bool:
        return cache_neuron_model_runner_decision(vllm_config)

    use_model_runner._neuron_policy_patch = True  # type: ignore[attr-defined]
    vllm_config_cls.use_v2_model_runner = property(
        use_model_runner,
        doc=use_model_runner_property.__doc__,
    )
    # Upstream validation is GPU-specific; use the Neuron feature policy while
    # preserving the same VllmConfig validation entrypoint.
    vllm_config_cls._validate_v2_model_runner = validate_neuron_model_runner


def patch_vllm_config_for_neuron() -> None:
    """Install the Neuron model-runner policy on ``VllmConfig``.

    Defer the patch with an import audit hook when configuration modules are
    still participating in an import cycle.
    """
    global _neuron_policy_import_hook_installed, _neuron_policy_patch_installed

    if _neuron_policy_patch_installed:
        return

    try:
        from vllm.config.vllm import VllmConfig
    except (ImportError, AttributeError):
        if _neuron_policy_import_hook_installed:
            return
        _neuron_policy_import_hook_installed = True

        # Platform pre-registration can run while vllm.config.vllm is still
        # importing. Defer the patch until that module has defined VllmConfig.
        def _audit_hook(event, args):
            global _neuron_policy_patch_installed
            if _neuron_policy_patch_installed or event != "import":
                return
            module_name = str(args[0])
            if "vllm.config" not in module_name:
                return
            module = sys.modules.get("vllm.config.vllm")
            if module is not None and hasattr(module, "VllmConfig"):
                _apply_neuron_policy_patch(module.VllmConfig)
                _neuron_policy_patch_installed = True

        sys.addaudithook(_audit_hook)
        return

    _apply_neuron_policy_patch(VllmConfig)
    _neuron_policy_patch_installed = True
