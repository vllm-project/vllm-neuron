# SPDX-License-Identifier: Apache-2.0
"""Add per-slot LoRA weights to the base weights of a model.

Neuron models use functional ops, not ``nn.Linear`` modules, so LoRA is not a
module wrapper. A ``SupportsLoRA`` model lists the weights whose kernels apply
LoRA in ``get_lora_layout()``. It also declares ``packed_modules_mapping`` and,
if its module paths differ from the Hugging Face paths, ``hf_to_vllm_mapper``,
as on upstream vLLM. The framework derives the rest (see :func:`lora_plan`):

- The tensor-parallel spec of the weight loader of each base weight
  (``set_weight_loader``) gives the split. The adapter loader shards the LoRA
  weights with the same loader, so the LoRA weights have the same shards and
  padding as the base weight. ``check_lora_sharding`` tests each loader at
  startup.
- ``packed_modules_mapping`` gives the PEFT names, as on upstream vLLM.

LoRA needs these things from the spec (``TensorParallelSpec``) of each LoRA
base weight. Startup checks them before the weight load:

- The loader gives the weight as ``[in, out]`` (``is_storage_transposed=True``),
  and it shards dimension 0 (row-parallel) or 1 (column-parallel).
- The loader shards across the tensor-parallel group: ``num_shards`` is the TP
  size, and a rank override is the TP rank.
- The loader only selects, transposes and pads the checkpoint values. The
  adapter loader gives it the PEFT A or B tensors, so a loader that packs,
  quantizes or casts the values gives wrong LoRA weights. The self-test runs
  the loader on index-coded values, so a loader that packs or quantizes the
  values fails. ``logical_shape`` does not change this.
- The weight is not an expert weight (``experts`` is None). The adapter loader
  does not read expert LoRA weights.

``apply_lora_to_model`` adds the LoRA weights of all adapter slots to the
modules of the base weights as ``nn.Parameter(requires_grad=False)``:

- They move with ``model.to(device)``.
- They are inputs of the compiled graph, so new adapter weights do not need a
  recompile. Buffers are not used, because the compiler folds buffer values
  into the graph as constants.
- They appear in ``state_dict()``. Load the base checkpoint before
  ``apply_lora_to_model`` is called.
"""

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn

from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    SliceView,
    TensorParallelSpec,
    get_weight_loader,
    has_weight_loader,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LoRAProjection:
    """One adapter projection of a LoRA base weight, for example ``q_proj``.

    Args:
        name: The projection name in the adapter keys, for example ``"q_proj"``.
        lora_a: The module attribute of the per-slot A weight.
        parts: The ``(output columns on this rank, replicas)`` of each part of
            the projection in the B weight that the projections share. A plain
            projection has one part. A projection that the checkpoint fuses
            (for example the Phi-3 ``qkv_proj``) has several parts, in the row
            order of its adapter B. Rank ``r`` holds shard ``r // replicas`` of
            a part. A row-parallel projection has one part with 1 replica: all
            the output columns.
    """

    name: str
    lora_a: str
    parts: tuple[tuple[int, int], ...]

    def full_rows(self, world_size: int) -> int:
        """Return the rows of the adapter B of the projection, on all the ranks."""
        return sum(size * (world_size // replicas) for size, replicas in self.parts)


@dataclass(frozen=True)
class _LoRABaseWeight:
    """A base weight of a module and the per-slot LoRA weights that it gets.

    Args:
        base_weight: The module attribute of the base weight.
        lora_b: The module attribute of the per-slot B weight. The projections
            share it. Each projection owns the next columns, the sizes of its parts.
        projections: The adapter projections, one for each pair of PEFT keys,
            in the column order of the base weight.
        in_features: The logical input features of the weight on this rank.
        out_features: The logical output features of the weight on this rank.
        loader: The weight loader of the base weight. The adapter loader
            shards the LoRA weights with it.

    The dimensions come from the tensor-parallel spec of the loader, not from
    the stored base weight, which can be packed or quantized.
    """

    base_weight: str
    lora_b: str
    projections: tuple[_LoRAProjection, ...]
    in_features: int
    out_features: int
    loader: SafetensorsWeightLoader = field(compare=False, repr=False)

    @property
    def spec(self) -> TensorParallelSpec:
        """Return the tensor-parallel spec of the loader."""
        return self.loader.spec

    @property
    def parallel(self) -> Literal["column", "row"]:
        """Return ``"row"`` for a sharded input dimension, else ``"column"``."""
        return "row" if self.spec.shard_dim == 0 else "column"

    @property
    def experts(self) -> "tuple[int, int] | None":
        """Return ``(first expert, number of experts)`` on this rank, or None."""
        return self.spec.experts


# The derived LoRA weights of a model: the LoRA base weights of each module,
# by module name. It is not the public get_lora_layout() of the model.
_LoRAPlan = Mapping[str, Sequence[_LoRABaseWeight]]


@dataclass
class LoRAModelConfig:
    """Shape of the per-slot LoRA weights.

    Args:
        max_loras: Number of adapter slots. Slot 0, the base model, is added.
        max_lora_rank: Rank of the slot tensors.
        target_modules: The target projections. A target adds the LoRA
            weights of all the projections of its base weight. None means all
            the LoRA projections of the model.
        dtype: Dtype of the LoRA weights (``--lora-dtype``).
    """

    max_loras: int
    max_lora_rank: int
    target_modules: "list[str] | None" = None
    dtype: torch.dtype = torch.bfloat16


_PLAN_ATTR = "_neuron_lora_plan"


def _short_name(name: str) -> str:
    """Return the name without a ``_proj`` suffix, for the LoRA attribute names."""
    return name[: -len("_proj")] if name.endswith("_proj") and name != "_proj" else name


def _weight_stem(module_name: str, attr: str) -> str:
    """Return the module name of a weight: ``qkv_proj_weight`` gives ``qkv_proj``.

    A ``weight`` parameter gives the name of its module, as in ``nn.Linear``.
    """
    if attr.endswith("_weight") and attr != "_weight":
        return attr[: -len("_weight")]
    if attr == "weight" and module_name:
        return module_name.rpartition(".")[2]
    return attr


def _projections(
    model_name: str,
    name: str,
    stem: str,
    children: list,
    spec: TensorParallelSpec,
    out_features: int,
) -> tuple[tuple[_LoRAProjection, ...], str]:
    """Return the projections and the B attribute name of one LoRA base weight."""
    parts = spec.parts

    def a_name(child: str) -> str:
        return f"lora_{_short_name(child)}_A"

    if spec.shard_dim == 0:
        if len(children) != 1 or len(parts) != 1 or parts[0][1] != 1:
            raise ValueError(
                f"The row-parallel LoRA base weight {name} has the parts {parts} "
                f"and the projections {children}. Give a row-parallel weight one "
                "part with 1 replica, and one projection."
            )
        child = children[0]
        projection = _LoRAProjection(child, a_name(child), ((out_features, 1),))
        return (projection,), f"lora_{_short_name(child)}_B"
    groups = spec.groups or (
        (1,) * len(parts) if len(children) == len(parts) else (len(parts),)
    )
    if len(children) != len(groups) or sum(groups) != len(parts):
        raise ValueError(
            f"packed_modules_mapping of {model_name} gives {stem} the "
            f"{len(children)} projections {children}, but the weight loader of "
            f"{name} has {len(parts)} parts. Give one projection for each part, "
            "or one projection for a weight that the checkpoint fuses. For "
            "checkpoint tensors with different numbers of parts, give the groups "
            "of the tensor-parallel spec."
        )
    projections, offset = [], 0
    for child, count in zip(children, groups):
        projections.append(
            _LoRAProjection(child, a_name(child), parts[offset : offset + count])
        )
        offset += count
    shared = len(children) > 1
    lora_b = f"lora_{_short_name(stem if shared else children[0])}_B"
    return tuple(projections), lora_b


def _logical_dims(
    name: str, param: torch.Tensor, spec: TensorParallelSpec
) -> tuple[int, int]:
    """Return the logical ``(in_features, out_features)`` of a weight on this rank.

    ``spec.logical_shape`` gives them for a weight whose storage has another
    shape, for example a packed MX weight. Otherwise the parameter stores the
    logical weight, ``[in, out]`` or ``[experts, in, out]``. The size of the
    sharded dimension must equal the parts of the spec.

    Raises:
        ValueError: If the spec is not ``[in, out]`` storage
            (``is_storage_transposed=True``) with ``shard_dim`` 0 or 1, if a
            weight with an 8-bit dtype or another rank has no
            ``logical_shape``, or if the sharded dimension does not match the
            spec.
    """
    if not spec.is_storage_transposed or spec.shard_dim not in (0, 1):
        raise ValueError(
            f"The LoRA base weight {name} has the spec {spec}, but LoRA needs the "
            "[in_features, out_features] orientation (is_storage_transposed=True) "
            "with shard_dim 0 (row-parallel) or 1 (column-parallel)."
        )
    if spec.logical_shape is not None:
        in_features, out_features = spec.logical_shape
    else:
        ndim = 3 if spec.experts else 2
        if param.dim() != ndim or param.element_size() < 2:
            raise ValueError(
                f"The LoRA base weight {name} is stored as {tuple(param.shape)} "
                f"{param.dtype}, which is not the logical weight. Give the logical "
                "(in_features, out_features) of the weight on this rank in the "
                "logical_shape of its tensor-parallel spec. LoRA cannot use a "
                "loader that packs or quantizes the values."
            )
        if spec.experts and param.shape[0] != spec.experts[1]:
            raise ValueError(
                f"The expert weight {name} has {param.shape[0]} experts, but its "
                f"tensor-parallel spec gives {spec.experts[1]} on this rank."
            )
        in_features, out_features = param.shape[-2], param.shape[-1]
    sharded = out_features if spec.shard_dim == 1 else in_features
    parts = sum(size for size, _ in spec.parts)
    if sharded != parts:
        raise ValueError(
            f"The LoRA base weight {name} has {sharded} features on its sharded "
            f"dimension, but the parts of its tensor-parallel spec give {parts}. "
            "Correct the spec."
        )
    return in_features, out_features


def _base_weight(
    model_name: str, packed: Mapping, name: str, module: nn.Module
) -> _LoRABaseWeight:
    """Return the LoRA base weight of the parameter ``name``, from its loader."""
    module_name, _, attr = name.rpartition(".")
    param = getattr(module, attr)
    if not has_weight_loader(param):
        raise ValueError(
            f"The LoRA base weight {name} has no weight loader. Attach one with "
            "set_weight_loader. The weight load replaces the parameters and "
            "their loaders. Thus derive the LoRA plan before the weight load "
            "(check_model_supports_lora)."
        )
    loader = get_weight_loader(param)
    if loader.spec is None:
        raise ValueError(
            f"The weight loader of the LoRA base weight {name} has no "
            "tensor-parallel spec, so LoRA cannot shard its LoRA weights. Only "
            "sharding_weight_loader, fused_qkv_weight_loader, with_rank_override "
            "and an expert-parallel loader around an inner loader whose spec "
            "describes one expert record a spec. "
            "fused_qkv_weight_loader with a padded hidden size or with attention "
            "DP records no spec, and LoRA does not support it. For a custom "
            "transform, give the SafetensorsWeightLoader a spec "
            "(TensorParallelSpec)."
        )
    in_features, out_features = _logical_dims(name, param, loader.spec)
    stem = _weight_stem(module_name, attr)
    children = list(packed.get(stem, [stem]))
    if len(children) == 1 and children[0] != stem:
        raise ValueError(
            f"packed_modules_mapping of {model_name} maps {stem} to {children}. As "
            "on vLLM, an entry with one name maps a name to itself. To rename a "
            "projection, declare hf_to_vllm_mapper."
        )
    projections, lora_b = _projections(
        model_name, name, stem, children, loader.spec, out_features
    )
    return _LoRABaseWeight(attr, lora_b, projections, in_features, out_features, loader)


def _lora_base_weight_names(model: nn.Module) -> tuple[str, ...]:
    """Return the names that ``get_lora_layout()`` of the model gives."""
    model_name = type(model).__name__
    if getattr(type(model), "get_lora_layout", None) is None:
        raise ValueError(
            f"{model_name} declares SupportsLoRA, but it does not define "
            "get_lora_layout(). Define get_lora_layout() on the model class. It "
            "returns the names of the weights whose kernels apply LoRA, for "
            "example ('qkv_proj_weight', 'o_proj_weight')."
        )
    names = model.get_lora_layout()
    names = (names,) if isinstance(names, str) else tuple(names or ())
    if not names or not all(isinstance(n, str) and n for n in names):
        raise ValueError(
            f"get_lora_layout() of {model_name} returns {names!r}, but it must "
            "return one or more weight names, for example "
            "('qkv_proj_weight', 'o_proj_weight')."
        )
    return names


def _derive_plan(model: nn.Module) -> dict[str, tuple[_LoRABaseWeight, ...]]:
    """Derive the LoRA base weights of each module (see :func:`lora_plan`)."""
    model_name = type(model).__name__
    names = _lora_base_weight_names(model)
    packed = getattr(model, "packed_modules_mapping", None) or {}
    matched = {n: [] for n in names}
    selected = []
    for param_name, _ in model.named_parameters():
        hits = [n for n in names if param_name == n or param_name.endswith("." + n)]
        for n in hits:
            matched[n].append(param_name)
        if hits:
            selected.append(param_name)
    unmatched = [n for n, found in matched.items() if not found]
    if unmatched:
        raise ValueError(
            f"get_lora_layout() of {model_name} gives {unmatched}, but no parameter "
            "of the model has this name. Give the attribute names of the base "
            "weights, for example 'qkv_proj_weight', or a dotted suffix of the "
            "parameter names."
        )
    plan: dict[str, list[_LoRABaseWeight]] = {}
    for name in selected:
        module_name = name.rpartition(".")[0]
        weight = _base_weight(
            model_name, packed, name, model.get_submodule(module_name)
        )
        plan.setdefault(module_name, []).append(weight)
    derived = {p.name for ws in plan.values() for w in ws for p in w.projections}
    for parent, children in packed.items():
        present = [c for c in children if c in derived]
        if present and len(present) != len(children):
            raise ValueError(
                f"packed_modules_mapping of {model_name} packs {children} as "
                f"{parent}, but only {present} are LoRA projections. Add the base "
                f"weights of the other projections of {parent} to "
                "get_lora_layout()."
            )
    return {name: tuple(weights) for name, weights in plan.items()}


def lora_plan(model: nn.Module) -> _LoRAPlan:
    """Return the LoRA base weights of each module of a ``SupportsLoRA`` model.

    The plan comes from the declarations of the model:

    - ``get_lora_layout()`` gives the weights whose kernels apply LoRA. Each
      name matches the parameters with this name or this dotted suffix in
      ``named_parameters()``.
    - The tensor-parallel spec of the weight loader of each weight
      (``set_weight_loader``) gives the split and the logical dimensions.
      ``shard_dim=1`` is column-parallel, and ``shard_dim=0`` is row-parallel.
    - ``packed_modules_mapping`` gives the PEFT projections: the weight
      ``<name>_weight`` (or ``<name>.weight``) gets
      ``packed_modules_mapping[<name>]``, or ``[<name>]``. One projection for
      each part of the loader shares one B. One projection for several parts
      is a projection that the checkpoint fuses, as the vLLM Phi-3
      ``{"qkv_proj": ["qkv_proj"]}``.
    - The LoRA attribute names are ``lora_<p>_A`` for each projection ``p``,
      and ``lora_<p>_B`` for one projection or ``lora_<name>_B`` for a shared
      B, without a ``_proj`` suffix. For Llama, this gives ``lora_q_A``,
      ``lora_qkv_B``, ``lora_o_A`` and ``lora_o_B``.

    The first call derives the plan and keeps it on the model, with the
    loaders, because the weight load replaces the parameters and their
    loaders (``load_state_dict(assign=True)``). Make the first call on the
    built model, before the weight load. The runners do this in
    ``check_model_supports_lora``.

    Args:
        model: A ``SupportsLoRA`` model.

    Returns:
        The LoRA base weights of each module, by module name, in the order of
        ``named_parameters()``.

    Raises:
        ValueError: If the model has no ``get_lora_layout()``, if a name does
            not match a parameter, if a weight has no loader or a loader without
            a spec, if a weight is not ``[in, out]``, if the projections of a
            weight do not match the parts of its loader, or if only some
            projections of a packed module are LoRA projections.

    Example:
        >>> lora_plan(model)["model.layers.0.self_attn"][0].lora_b  # doctest: +SKIP
        'lora_qkv_B'
    """
    owner = getattr(model, "_orig_mod", model)
    plan = owner.__dict__.get(_PLAN_ATTR)
    if plan is None:
        plan = _derive_plan(owner)
        owner.__dict__[_PLAN_ATTR] = plan
    return plan


def lora_plan_modules(
    model: nn.Module,
) -> Iterator[tuple[str, nn.Module, Sequence[_LoRABaseWeight]]]:
    """Yield the name, the module and the LoRA base weights of each module of the plan.

    Args:
        model: A ``SupportsLoRA`` model (see :func:`lora_plan`).

    Yields:
        ``(module_name, module, base_weights)``, in plan order.

    Example:
        >>> for name, module, weights in lora_plan_modules(model):  # doctest: +SKIP
        ...     print(name, [w.lora_b for w in weights])
    """
    owner = getattr(model, "_orig_mod", model)
    for name, weights in lora_plan(model).items():
        yield name, owner.get_submodule(name), weights


def peft_module_name(
    module_name: str, weight: _LoRABaseWeight, projection: _LoRAProjection
) -> str:
    """Return the PEFT module name of a projection.

    The PEFT keys of the projection end with ``<name>.lora_A.weight`` and
    ``<name>.lora_B.weight``. For ``<module>.<stem>_weight``, the name is
    ``<module>.<projection>``. For ``<module>.weight`` (``nn.Linear`` style),
    the name is ``<parent of module>.<projection>``.

    Args:
        module_name: The name of the module that holds the base weight.
        weight: A LoRA base weight of the module (see :func:`lora_plan`).
        projection: A projection of the weight.

    Returns:
        The PEFT module name, without the PEFT prefix ``base_model.model.``.

    Example:
        >>> peft_module_name("model.layers.0.self_attn", weight, weight.projections[0])  # doctest: +SKIP
        'model.layers.0.self_attn.q_proj'
    """
    if weight.base_weight == "weight":
        module_name = module_name.rpartition(".")[0]
    return f"{module_name}.{projection.name}" if module_name else projection.name


def lora_projection_names(model: nn.Module) -> list[str]:
    """Return the names of all the LoRA projections of the model.

    Args:
        model: A ``SupportsLoRA`` model (see :func:`lora_plan`).

    Returns:
        The projection names, in plan order, without duplicates.

    Example:
        >>> lora_projection_names(model)  # doctest: +SKIP
        ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    """
    names = (
        p.name
        for weights in lora_plan(model).values()
        for weight in weights
        for p in weight.projections
    )
    return list(dict.fromkeys(names))


def lora_parameters(model: nn.Module) -> Iterator[torch.Tensor]:
    """Yield every per-slot LoRA weight that ``apply_lora_to_model`` added.

    Args:
        model: A ``SupportsLoRA`` model (see :func:`lora_plan`).

    Yields:
        The A and B weights that are present.

    Example:
        >>> num_lora_weights = len(list(lora_parameters(model)))  # doctest: +SKIP
    """
    for _, module, weights in lora_plan_modules(model):
        for weight in weights:
            for name in (*(p.lora_a for p in weight.projections), weight.lora_b):
                param = getattr(module, name, None)
                if param is not None:
                    yield param


def check_lora_plan(model: nn.Module) -> None:
    """Derive the LoRA plan of the model, and raise if it does not fit the model.

    The check reads only names and the dimensions of the plan, so it works on a
    model on the meta device, before the weight load.

    Args:
        model: A ``SupportsLoRA`` model (see :func:`lora_plan`).

    Raises:
        ValueError: If :func:`lora_plan` raises, or if a module gets an A or B
            attribute name two times or already has it.

    Example:
        >>> check_lora_plan(model)  # doctest: +SKIP
    """
    for module_name, module, weights in lora_plan_modules(model):
        lora_names = [
            name
            for weight in weights
            for name in (*(p.lora_a for p in weight.projections), weight.lora_b)
        ]
        clashes = sorted(
            {
                name
                for name in lora_names
                if lora_names.count(name) > 1 or getattr(module, name, None) is not None
            }
        )
        if clashes:
            raise ValueError(
                f"The LoRA weights of {module_name} use the attribute names "
                f"{clashes} two times, or {module_name} already has them (for "
                "example, because apply_lora_to_model ran two times). Give the "
                "base weights other names."
            )


def _check_loader_shards(
    name: str, weight: _LoRABaseWeight, tp_rank: int, world_size: int
) -> None:
    """Raise if the loader of a LoRA base weight does not shard as its spec says.

    The adapter loader gives the PEFT B of a column-parallel weight to the
    loader of the base weight, as one ``[rows, r]`` tensor for each projection.
    It gives the PEFT A of a row-parallel weight as one ``[r, columns]`` tensor.
    This check gives the loader the same inputs, with rows (or columns) that
    hold their own index. The output must be the rows (or columns) of this rank
    that the spec gives, with zeros only where the loader pads, and it must fit
    the logical dimensions. Thus a loader that changes the values, a spec that
    disagrees with its loader, and a padding that differs from the spec fail at
    startup.
    """
    spec = weight.spec
    trials = [0, 1] if spec.pad_shard else [0]  # 1: a short last shard.
    for short in trials:
        inputs, expected, offset = [], [], 0
        for p in weight.projections:
            if weight.parallel == "row":
                size = spec.parts[0][0]
                cols = size * world_size - short
                start = tp_rank * size
                expected += [
                    float(i + 1) if i < cols else 0.0
                    for i in range(start, start + size)
                ]
                inputs.append(
                    torch.arange(1, cols + 1, dtype=torch.float64).view(1, cols)
                )
                continue
            rows = p.full_rows(world_size) - short
            part_offset = 0
            for size, replicas in p.parts:
                start = part_offset + (tp_rank // replicas) * size
                expected += [
                    float(offset + i + 1) if i < rows else 0.0
                    for i in range(start, start + size)
                ]
                part_offset += size * (world_size // replicas)
            ids = torch.arange(offset + 1, offset + rows + 1, dtype=torch.float64)
            inputs.append(ids.view(rows, 1))
            offset += rows
        try:
            out = weight.loader.load([SliceView(t) for t in inputs], tp_rank)
        except Exception as err:
            raise ValueError(
                f"The weight loader of the LoRA base weight {name} fails on the "
                f"LoRA weights ({type(err).__name__}: {err}). LoRA can use only a "
                "loader that selects, transposes and pads the checkpoint rows, as "
                "the standard loaders do."
            ) from err
        if weight.parallel == "row":
            want_shape = (weight.in_features, 1)
            got = out[:, 0] if out.dim() == 2 else None
        else:
            want_shape = (1, weight.out_features)
            got = out[0] if out.dim() == 2 else None
        # The index values are integers below 2**53, so float64 holds them exactly.
        if tuple(out.shape) != want_shape or got is None or got.tolist() != expected:
            values = "" if got is None else f" and the values {_preview(got)}"
            raise ValueError(
                f"The weight loader of the LoRA base weight {name} does not shard "
                f"as its tensor-parallel spec says, on rank {tp_rank} of "
                f"{world_size}. For inputs that hold their own index, it gives the "
                f"shape {tuple(out.shape)}{values}. The spec gives {want_shape} "
                f"and {_preview(expected)}. Make the spec agree with the loader. "
                "LoRA cannot use a loader that packs, quantizes or reorders the "
                "values."
            )


def _preview(values) -> str:
    """Return the first values of a tensor or a list, for a message."""
    values = values.tolist() if isinstance(values, torch.Tensor) else values
    head = ", ".join(f"{v:g}" for v in values[:6])
    return f"[{head}{', ...' if len(values) > 6 else ''}]"


def check_lora_sharding(model: nn.Module, tp_rank: int, world_size: int) -> None:
    """Raise if the LoRA weights cannot have the same shards as their base weights.

    Call it at startup, on the built model, before the weight load (see
    :func:`lora_plan`). The checks:

    - Each ``replicas`` of the plan divides ``world_size``.
    - The weight loader of each base weight shards across the tensor-parallel
      group: ``num_shards`` is ``world_size``, and a rank override is
      ``tp_rank``. Attention DP and MLP DP shard across other groups.
    - The loader shards LoRA weights as its spec says, padding included. The
      check runs the loader on rows that hold their own index.
    - No base weight is an expert weight. This check runs first.

    Args:
        model: A ``SupportsLoRA`` model.
        tp_rank: The tensor-parallel rank of this worker.
        world_size: The tensor-parallel size.

    Raises:
        ValueError: If a check fails. The message names the base weight.

    Example:
        >>> check_lora_sharding(model, tp_rank=0, world_size=32)  # doctest: +SKIP
    """
    for module_name, _, weights in lora_plan_modules(model):
        for weight in weights:
            name = (
                f"{module_name}.{weight.base_weight}"
                if module_name
                else weight.base_weight
            )
            if weight.experts is not None:
                raise ValueError(
                    f"The LoRA base weight {name} is an expert weight, and LoRA does "
                    "not support expert weights. The adapter loader does not read "
                    "per-expert or 3-D MoE LoRA weights. Remove the weight from "
                    "get_lora_layout()."
                )
            for p in weight.projections:
                replicas = [r for _, r in p.parts]
                if any(world_size % r for r in replicas):
                    raise ValueError(
                        f"The weight loader of {name} gives {p.name} the replicas "
                        f"{replicas}, but each must divide the tensor-parallel size "
                        f"{world_size}. Correct the replicas of the loader."
                    )
            spec = weight.spec
            override = spec.rank_override
            if spec.num_shards != world_size or override not in (None, tp_rank):
                loader_rank = "" if override is None else f" for the rank {override}"
                raise ValueError(
                    f"The weight loader of the LoRA base weight {name} has "
                    f"{spec.num_shards} shards{loader_rank}, but the tensor-parallel "
                    f"size is {world_size} and the rank is {tp_rank}. LoRA supports "
                    "only a loader that shards across the tensor-parallel group. "
                    "Disable attention DP and MLP DP."
                )
            _check_loader_shards(name, weight, tp_rank, world_size)


def apply_lora_to_model(model: nn.Module, config: LoRAModelConfig) -> nn.Module:
    """Add zero-filled per-slot LoRA weights to the LoRA base weights of the model.

    Each weight has one slot for each adapter plus slot 0 for the base model.
    For each LoRA base weight with a target projection, add an A weight for
    each projection, [num_slots, in_features, max_lora_rank], and one B weight,
    [num_slots, max_lora_rank, out_features]. ``in_features`` and
    ``out_features`` are the logical dimensions of the base weight on this
    rank, padding included, from the tensor-parallel spec of its loader. An
    expert weight adds an
    expert axis: [num_slots, experts, in_features, max_lora_rank] and
    [num_slots, experts, max_lora_rank, out_features].

    Args:
        model: A ``SupportsLoRA`` model (see :func:`lora_plan`).
        config: Slot count, rank, target projections and dtype.

    Returns:
        ``model``, changed in place.

    Raises:
        ValueError: If the plan does not fit the model (see
            :func:`check_lora_plan`), if a target projection is not a LoRA
            projection, or if the list of target projections is empty.

    Example:
        >>> config = LoRAModelConfig(max_loras=4, max_lora_rank=16)
        >>> apply_lora_to_model(model, config)  # doctest: +SKIP
    """
    dtype = config.dtype
    check_lora_plan(model)
    num_slots = config.max_loras + 1  # slot 0 = base model dummy
    targets = None if config.target_modules is None else set(config.target_modules)
    attached_projections = set()
    attached_count = 0

    def zeros(*shape: int) -> nn.Parameter:
        return nn.Parameter(torch.zeros(*shape, dtype=dtype), requires_grad=False)

    for _, module, weights in lora_plan_modules(model):
        for weight in weights:
            projection_names = {p.name for p in weight.projections}
            if targets is not None and not projection_names & targets:
                continue
            attached_projections |= projection_names
            # The logical dims of the plan, not the stored shape (which can be
            # packed). An expert weight gets an expert axis after the slot axis.
            experts = (weight.experts[1],) if weight.experts else ()
            max_rank = config.max_lora_rank
            for projection in weight.projections:
                setattr(
                    module,
                    projection.lora_a,
                    zeros(num_slots, *experts, weight.in_features, max_rank),
                )
            setattr(
                module,
                weight.lora_b,
                zeros(num_slots, *experts, max_rank, weight.out_features),
            )
            attached_count += 1

    model_name = type(model).__name__
    missing = sorted(targets - attached_projections) if targets is not None else []
    if missing:
        raise ValueError(
            f"LoRA target modules {missing} are not LoRA projections of "
            f"{model_name}. Give LoRA target modules from "
            f"{lora_projection_names(model)}."
        )
    if not attached_projections:
        raise ValueError(
            f"{model_name} gets no LoRA weights, because the list of LoRA target "
            "modules is empty. Give one or more LoRA target modules."
        )

    logger.debug(
        "Applied LoRA to %d LoRA base weights (max_loras=%d, max_rank=%d, targets=%s)",
        attached_count,
        config.max_loras,
        config.max_lora_rank,
        config.target_modules,
    )

    return model


def compute_lora_contribution_single_select(
    x: torch.Tensor,  # [T, in]
    lora_A: torch.Tensor,  # [num_slots, in, rank]
    lora_B: torch.Tensor,  # [num_slots, rank, out]
    adapter_ids: torch.Tensor,  # [T] -- prefill: all identical (single request)
) -> torch.Tensor:
    """Return the LoRA output of a prefill step, in which all tokens use one adapter.

    A prefill step has one request, so the adapter of the first token is the
    adapter of all tokens. The function selects its A and B once and does two
    dense matmuls. A per-token einsum would load B again for each token.

    Args:
        x: Input, [T, in_features].
        lora_A: [num_slots, in_features, rank].
        lora_B: [num_slots, rank, out_features].
        adapter_ids: Slot of each token, [T].

    Returns:
        The LoRA output, [T, out_features].
    """
    A = torch.index_select(lora_A, 0, adapter_ids[:1]).squeeze(0)  # [in, rank]
    B = torch.index_select(lora_B, 0, adapter_ids[:1]).squeeze(0)  # [rank, out]
    return (x @ A) @ B  # [T, out]
