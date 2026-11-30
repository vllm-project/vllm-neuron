# SPDX-License-Identifier: Apache-2.0
"""LoRA configuration checks that both Neuron model runners share."""

from typing import TYPE_CHECKING

import torch.nn as nn
from vllm.model_executor.models.interfaces import supports_lora

from vllm_neuron.vllm.lora.model import (
    LoRAModelConfig,
    check_lora_plan,
    lora_projection_names,
)

if TYPE_CHECKING:
    from vllm.config import LoRAConfig


def validate_lora_config(
    vllm_config,
    neuron_config,
    lora_config,
    *,
    dcp_size: int = 1,
    is_pooling: bool = False,
) -> None:
    """Reject a LoRA configuration that the Neuron LoRA path does not support.

    Do nothing when LoRA is not enabled in vLLM.

    Args:
        vllm_config (VllmConfig): The engine configuration.
        neuron_config (NeuronConfig): The resolved Neuron model configuration.
        lora_config (LoRAConfig | None): The vLLM LoRA configuration, or None
            when LoRA is not enabled.
        dcp_size: The decode-context parallel degree of the runner.
        is_pooling: Whether the runner serves a pooling model.

    Raises:
        ValueError: If LoRA is combined with a pooling model, or with a
            parallelism or decoding mode that the LoRA kernels do not support.
            :func:`check_model_supports_lora` and the model factory check the
            model.

    Example:
        >>> validate_lora_config(vllm_config, neuron_config, lora_config)  # doctest: +SKIP
    """
    if lora_config is None:
        return
    nc = neuron_config
    problems = []
    if dcp_size > 1:
        problems.append(f"decode context parallelism ({dcp_size})")
    if nc.attention_dp_size > 1:
        problems.append(f"attention_dp_size={nc.attention_dp_size}")
    if nc.mlp_dp_size > 1:
        problems.append(f"mlp_dp_size={nc.mlp_dp_size}")
    if vllm_config.speculative_config is not None:
        problems.append("speculative decoding")
    if nc.max_jump_forward_tokens > 0:
        problems.append("jump-forward decoding")
    if is_pooling:
        problems.append("a pooling model")
    if problems:
        raise ValueError(
            "Multi-LoRA on Neuron does not support: " + "; ".join(problems) + "."
        )


def check_model_supports_lora(model: nn.Module) -> None:
    """Raise if the model does not declare LoRA, or if LoRA cannot derive its LoRA plan.

    vLLM checks ``SupportsLoRA`` in ``LoRAModelRunnerMixin.load_lora_model``,
    which the Neuron runners do not use. Call it on the built model, before the
    weight load and before ``apply_lora_to_model``. It derives the LoRA plan of
    the model from ``get_lora_layout()``, the weight loaders and
    ``packed_modules_mapping`` (see :func:`~vllm_neuron.vllm.lora.model.lora_plan`),
    and keeps it on the model with the loaders. The weight load replaces the
    loaders, so this call must come first. A declaration error then costs no
    weight load. Each model checks its own limits, for example the dtype or the
    quantization.

    Args:
        model: The built model. It can be on the meta device.

    Raises:
        ValueError: If the model does not declare ``SupportsLoRA`` or
            ``get_lora_layout()``, or if LoRA cannot derive its LoRA weights
            (see :func:`~vllm_neuron.vllm.lora.model.lora_plan` and
            :func:`~vllm_neuron.vllm.lora.model.check_lora_plan`).

    Example:
        >>> check_model_supports_lora(model)  # doctest: +SKIP
    """
    name = model.__class__.__name__
    if not supports_lora(model):
        raise ValueError(
            f"{name} does not support LoRA yet. Disable LoRA, or use a model that "
            "declares SupportsLoRA."
        )
    check_lora_plan(model)


def build_lora_model_config(
    lora_config: "LoRAConfig", model: nn.Module
) -> LoRAModelConfig:
    """Check the model and build its LoRAModelConfig (slots, rank, targets, dtype).

    The function runs :func:`check_model_supports_lora` first. Then
    ``--max-loras``, ``--max-lora-rank``, ``--lora-target-modules`` and
    ``--lora-dtype`` set the slot count, the rank, the projections that get LoRA
    weights and the dtype of the LoRA weights. The LoRA modules of the model are
    the projections of its LoRA base weights (see
    :func:`~vllm_neuron.vllm.lora.model.lora_plan`), as upstream
    ``get_supported_lora_modules`` gives the linear layers of a model.

    Args:
        lora_config (LoRAConfig): The vLLM LoRA configuration.
        model: The built model, before the weight load. The registry class can
            be a factory that does not have the declarations.

    Returns:
        The slot count, the rank, the target modules and the dtype of the LoRA
        weights.

    Raises:
        ValueError: If :func:`check_model_supports_lora` rejects the model, or
            if ``--lora-target-modules`` is empty or has a name that the model
            does not support. The model factory rejects the LoRA dtypes that its
            kernels do not support.

    Example:
        >>> build_lora_model_config(lora_config, model).max_lora_rank  # doctest: +SKIP
        16
    """
    check_model_supports_lora(model)
    return LoRAModelConfig(
        max_loras=lora_config.max_loras,
        max_lora_rank=lora_config.max_lora_rank,
        target_modules=resolve_lora_target_modules(lora_config.target_modules, model),
        dtype=lora_config.lora_dtype,
    )


def resolve_lora_target_modules(
    target_modules: "list[str] | None", model: nn.Module
) -> list[str]:
    """Return the projections of ``model`` that ``--lora-target-modules`` selects.

    The LoRA modules of the model are the projections of its LoRA base
    weights. For None, return all of them. Otherwise, use
    ``vllm.lora.utils.is_in_target_modules``, as upstream does. A target
    selects all the projections of each ``packed_modules_mapping`` entry that
    has it, and the key of the entry selects them too. The result is a list of
    projection names, and ``apply_lora_to_model`` gives LoRA weights to each
    base weight with a selected projection. Thus a projection name that two
    base weights share selects both. This can be more than vLLM on GPU selects.
    The result has the order of the LoRA base weights of the model.

    Args:
        target_modules: The value of ``--lora-target-modules``, or None.
        model: A ``SupportsLoRA`` model (see ``lora_plan``).

    Returns:
        The selected projection names, without duplicates.

    Raises:
        ValueError: If the list is empty, or if a name is not a LoRA module of
            the model.

    Example:
        >>> resolve_lora_target_modules(["gate_proj"], llama_model)  # doctest: +SKIP
        ['gate_proj', 'up_proj']
    """
    # Import here: vllm.lora.utils loads the vLLM layers, and only LoRA needs it.
    from vllm.lora.utils import is_in_target_modules

    model_name = type(model).__name__
    packed = getattr(model, "packed_modules_mapping", None) or {}
    supported = lora_projection_names(model)
    if target_modules is None:
        return supported
    if not target_modules:
        raise ValueError(
            "--lora-target-modules is empty. Remove it to give LoRA weights to "
            "all the projections."
        )
    parents = [p for p, children in packed.items() if set(children) & set(supported)]
    accepted = list(dict.fromkeys(supported + parents))
    for name in target_modules:
        if name not in accepted:
            raise ValueError(
                f"--lora-target-modules has {name!r}, which is not a LoRA module "
                f"of {model_name}. Use names from {accepted}."
            )
    selected = {
        child
        for parent, children in packed.items()
        if is_in_target_modules(parent, target_modules, packed)
        for child in children
    }
    return [
        module
        for module in supported
        if module in selected or is_in_target_modules(module, target_modules, packed)
    ]
