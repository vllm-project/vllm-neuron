# SPDX-License-Identifier: Apache-2.0
"""Read LoRA adapters and write them into the per-slot LoRA parameters.

The weights in this repo are stored as [in_features, out_features], which is
the transpose of the PyTorch [out, in] layout.

The LoRA plan of the model (``vllm_neuron.vllm.lora.model.lora_plan``) gives
the module, the per-slot weights and the adapter projections of each LoRA base
weight. The weight loader of the base weight shards the LoRA weights, so they
have the same shards and padding as the base weight:

- Column-parallel: A is full. The loader shards B on the output dimension.
- Row-parallel: the loader shards A on the input dimension. B is full.

The adapter keys go through the ``hf_to_vllm_mapper`` of the model, as on
upstream vLLM.
"""

import fcntl
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import threading
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load

from vllm_neuron import envs
from vllm_neuron.utils.weight_loader import SliceView
from vllm_neuron.vllm.lora.model import lora_plan_modules, peft_module_name

if TYPE_CHECKING:
    from vllm_neuron.vllm.lora.model import _LoRABaseWeight

logger = logging.getLogger(__name__)

# Full embedding weights that PEFT saves when the vocabulary was resized for
# training (with modules_to_save empty).
_EMBEDDING_KEY_RE = re.compile(r"\.(embed_tokens|lm_head)\.weight$")


def _pad_rank_to_max(t, rank_dim, actual_rank, max_lora_rank):
    """Zero-pad the rank dimension of a LoRA weight from ``actual_rank`` to ``max_lora_rank``.

    Do not remove this padding. The kernel always uses the full
    ``max_lora_rank`` width. The device copy of a slot is written only for the
    extent of the host write, so a write of ``[:actual_rank]`` leaves the
    padding on the device uninitialized. A full-width source tensor makes the
    write cover the whole slot, padding included.

    Args:
        t: The weight. A is [in, rank], B is [rank, out].
        rank_dim: The rank dimension: 1 for A, 0 for B.
        actual_rank: The rank of the adapter.
        max_lora_rank: The rank of the slot tensors.

    Returns:
        ``t`` padded with zeros to ``max_lora_rank`` on ``rank_dim``.
    """
    if actual_rank >= max_lora_rank:
        return t
    pad = max_lora_rank - actual_rank
    if rank_dim == t.dim() - 1:  # A: pad the last dimension.
        return F.pad(t, (0, pad))
    elif rank_dim == 0:  # B: pad dimension 0 (F.pad lists the last dimension first).
        return F.pad(t, (0, 0, 0, pad))
    raise ValueError(
        f"_pad_rank_to_max: unsupported rank_dim={rank_dim} for {t.dim()}-D tensor"
    )


# --- Helper functions ---


def _rename_adapter_keys(state_dict: dict, model: torch.nn.Module) -> dict:
    """Rename the adapter keys with the ``hf_to_vllm_mapper`` of the model.

    Upstream vLLM does the same (``WorkerLoRAManager._load_adapter`` and
    ``parse_fine_tuned_lora_name``): only the renames apply, and the PEFT prefix
    ``base_model.model.`` stays. A model whose module paths are the Hugging
    Face paths needs no mapper. ``get_rename_mapper`` removes the mappings to
    None, so the renames keep every key.
    """
    mapper = getattr(getattr(model, "_orig_mod", model), "hf_to_vllm_mapper", None)
    if mapper is None:
        return state_dict
    rename = mapper.get_rename_mapper()
    renamed = {}
    for key, value in state_dict.items():
        prefix = "base_model.model." if key.startswith("base_model.model.") else ""
        renamed[prefix + rename.map_name(key[len(prefix) :])] = value
    return renamed


def _find_key(state_dict: dict, peft_name: str, lora_part: str) -> "str | None":
    """Find the adapter key that ends with ``<peft_name>.<lora_part>.weight``.

    PEFT adds a prefix, for example ``base_model.model.``.
    """
    suffix = f"{peft_name}.{lora_part}.weight"
    dotted_suffix = "." + suffix
    for key in state_dict:
        if key == suffix or key.endswith(dotted_suffix):
            return key
    return None


def _projection_keys(
    state_dict: dict, peft_name: str, adapter_dir: str
) -> "tuple[str | None, str | None]":
    """Return the lora_A key and the lora_B key of a projection, or two Nones.

    Raises:
        ValueError: If the adapter has only one of the two weights.
    """
    a_key = _find_key(state_dict, peft_name, "lora_A")
    b_key = _find_key(state_dict, peft_name, "lora_B")
    if (a_key is None) != (b_key is None):
        found, missing = ("lora_A", "lora_B") if a_key else ("lora_B", "lora_A")
        raise ValueError(
            f"LoRA adapter {adapter_dir} has a {found} weight for {peft_name}, but no "
            f"{missing} weight. Use an adapter with both weights for each "
            "projection."
        )
    return a_key, b_key


_WRITE_SINK = threading.local()


def _assign(param: torch.Tensor, index: tuple, src: torch.Tensor) -> None:
    """Write ``src`` into ``param.data[index]``, or record the write while ``load_adapter_to_slot``
    collects them to assemble whole-slot blocks."""
    sink = getattr(_WRITE_SINK, "writes", None)
    if sink is not None:
        sink.append((param, index, src))
    else:
        param.data[index] = src


def _slot_blocks(writes: list) -> dict:
    """Turn the recorded writes into one host block for each parameter slot.

    Each write must cover the whole slot (``param.shape[1:]``). The loaders pad
    the rank to ``max_lora_rank`` and shard to this rank, so a smaller write
    means that the adapter was made for a model with other dimensions.

    Returns:
        ``{id(param): (param, block)}``.

    Raises:
        ValueError: If a write does not cover the whole slot.
    """
    blocks = {}
    for param, _, src in writes:
        slot_shape = tuple(param.shape[1:])
        if tuple(src.shape) != slot_shape:
            raise ValueError(
                f"LoRA weight of shape {tuple(src.shape)} does not fit a slot of "
                f"shape {slot_shape}. The adapter was made for a model with other "
                "dimensions, or for another tensor-parallel layout."
            )
        blocks[id(param)] = (param, src.to(param.dtype))
    return blocks


def _sharded_b(
    weight: "_LoRABaseWeight",
    b_inputs: "list[torch.Tensor]",
    scaling: float,
    tp_rank: int,
) -> torch.Tensor:
    """Return the B rows of this rank, scaled, as [rank, out].

    The weight loader of the base weight shards the PEFT B weights, one
    ``[rows, rank]`` tensor for each projection. It shards them as it shards
    the checkpoint rows of the base weight: the same rows, parts, replicas and
    padding. ``check_lora_sharding`` tests this at startup. The function
    scales only the rows of this rank. Scaling the full B in every TP
    worker took most of the time of a dynamic adapter load.
    """
    rows = weight.loader.load([SliceView(b) for b in b_inputs], tp_rank)
    # No division: column-parallel has no cross-rank reduction.
    return rows * scaling


def _load_column_parallel(
    module: torch.nn.Module,
    weight: "_LoRABaseWeight",
    keys: "list[tuple[str | None, str | None]]",
    state_dict: dict,
    slot_idx: int,
    scaling: float,
    max_lora_rank: int,
    tp_rank: int,
    world_size: int,
) -> bool:
    """Load the LoRA weights of a column-parallel base weight: A full, B sharded.

    Each projection writes its own A. The loader of the base weight shards the
    B of all the projections into the shared B. A projection that the adapter
    does not have gets zero rows, so it keeps zeros in its B columns.

    Returns:
        True if the adapter has a weight for at least one projection.

    Raises:
        ValueError: If a B weight of the adapter has another number of rows
            than the projection on all the ranks. A padding loader also accepts
            fewer rows, as for the base weight.
    """
    present = [(p, a_key) for p, (a_key, _) in zip(weight.projections, keys) if a_key]
    if not present:
        return False
    B_param = getattr(module, weight.lora_b)

    # Stored layouts: lora_A [rank, in], lora_B [out, rank]. Cast A while it is
    # contiguous, then transpose to [in, rank].
    lora_As = [(getattr(module, p.lora_a), state_dict[a_key]) for p, a_key in present]
    lora_As = [(param, w.to(param.dtype).t().contiguous()) for param, w in lora_As]
    actual_rank = lora_As[0][1].shape[1]

    b_dtype = next(state_dict[b].dtype for _, b in keys if b is not None)
    b_inputs = []
    for projection, (_, b_key) in zip(weight.projections, keys):
        rows = projection.full_rows(world_size)
        if b_key is None:
            b_inputs.append(torch.zeros(rows, actual_rank, dtype=b_dtype))
            continue
        w_B = state_dict[b_key]
        # A padding loader takes a shorter checkpoint, as for the base weight.
        padded_ok = weight.spec.pad_shard and 0 < w_B.shape[0] <= rows
        if w_B.shape[0] != rows and not padded_ok:
            raise ValueError(
                f"LoRA B weight {b_key} has {w_B.shape[0]} output features, but the "
                f"model has {rows} for {projection.name} on {world_size} ranks. Use "
                "an adapter for this model."
            )
        b_inputs.append(w_B)
    lora_B = _sharded_b(weight, b_inputs, scaling, tp_rank).to(B_param.dtype)

    lora_B = _pad_rank_to_max(lora_B, 0, actual_rank, max_lora_rank)
    rank = lora_B.shape[0]
    with torch.no_grad():
        for A_param, lora_A in lora_As:
            lora_A = _pad_rank_to_max(lora_A, 1, actual_rank, max_lora_rank)
            _assign(
                A_param,
                (slot_idx, slice(None, lora_A.shape[0]), slice(None, rank)),
                lora_A,
            )
        _assign(
            B_param,
            (slot_idx, slice(None, rank), slice(None, lora_B.shape[1])),
            lora_B,
        )
    return True


def _load_row_parallel(
    module: torch.nn.Module,
    weight: "_LoRABaseWeight",
    keys: "list[tuple[str | None, str | None]]",
    state_dict: dict,
    slot_idx: int,
    scaling: float,
    max_lora_rank: int,
    tp_rank: int,
    world_size: int,
) -> bool:
    """Load the LoRA weights of a row-parallel base weight: A sharded, B full.

    Returns:
        True if the adapter has the weights of the projection.

    Raises:
        ValueError: If the A weight of the adapter has another number of
            columns than the base weight on all the ranks. A padding loader also
            accepts fewer columns, as for the base weight.
    """
    ((a_key, b_key),) = keys
    if a_key is None:
        return False
    A_param = getattr(module, weight.projections[0].lora_a)
    B_param = getattr(module, weight.lora_b)

    # Stored layouts: lora_A [rank, in], lora_B [out, rank]. The loader of the
    # base weight shards A on its in dim before the cast, as it shards the base
    # weight. Thus only the slice of this rank gets a cast. Scale and cast the
    # full B while it is contiguous, then transpose it.
    w_A = state_dict[a_key]
    columns = weight.spec.parts[0][0] * world_size
    padded_ok = weight.spec.pad_shard and 0 < w_A.shape[1] <= columns
    if w_A.shape[1] != columns and not padded_ok:
        raise ValueError(
            f"LoRA A weight {a_key} has {w_A.shape[1]} input features, but the model "
            f"has {columns} on {world_size} ranks. Use an adapter for this model."
        )
    lora_A_sharded = (
        weight.loader.load([SliceView(w_A)], tp_rank).to(A_param.dtype).contiguous()
    )
    lora_B = (
        (state_dict[b_key] * scaling).to(B_param.dtype).t().contiguous()
    )  # [rank, out] -- FULL

    actual_rank = lora_A_sharded.shape[1]
    lora_A_sharded = _pad_rank_to_max(lora_A_sharded, 1, actual_rank, max_lora_rank)
    lora_B = _pad_rank_to_max(lora_B, 0, actual_rank, max_lora_rank)
    actual_rank = lora_A_sharded.shape[1]

    with torch.no_grad():
        _assign(
            A_param,
            (slot_idx, slice(None, lora_A_sharded.shape[0]), slice(None, actual_rank)),
            lora_A_sharded,
        )
        _assign(
            B_param,
            (slot_idx, slice(None, actual_rank), slice(None, lora_B.shape[1])),
            lora_B,
        )
    return True


def _is_private_dir(path: str) -> bool:
    """Return True if ``path`` is a directory that only this user can access.

    The staging directory is on a shared tmpfs. Another user could create it
    first and put files in it, so the cache is used only when this user owns it,
    it is not a symlink, and its mode gives no group or other access.
    """
    st = os.lstat(path)
    return (
        stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077
    )


def _is_own_file(path: str) -> bool:
    """Return True if ``path`` is a regular file, not a symlink, of this user."""
    st = os.lstat(path)
    return stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()


@functools.cache
def _warn_not_staged(reason: str) -> None:
    """Log once for each reason that LoRA files are read in place."""
    logger.warning(
        "LoRA adapter files are read in place, not staged in host RAM: %s.", reason
    )


def _stage_local(path: str) -> str:
    """Return a copy of ``path`` in host RAM (tmpfs). Make the copy once for each host.

    All TP workers on a host load the same adapter at the same time. The first
    worker copies the file into ``VLLM_NEURON_LORA_LOCAL_CACHE_DIR`` under a file
    lock, so the network file is read once for each host. The other workers wait
    on the lock and use the copy. The cache key includes the path, the size and
    the modification time, so a changed file is copied again. The directory keeps
    at most ``VLLM_NEURON_LORA_LOCAL_CACHE_MAX`` copies and at most
    ``VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB`` in total, and removes the least
    recently used copies first. A file larger than the size limit is read in
    place. The copies are in host RAM, so the size limit bounds the memory that
    they use. A bf16 adapter on all projections is about 5.2 MB per rank for
    Llama-3.1-8B (335 MB at rank 64) and about 26 MB per rank for a 70B model
    (13 GB at rank 512). Set ``VLLM_NEURON_LORA_LOCAL_CACHE_DIR=""`` to read
    ``path`` directly. If the directory is not owned by this user, or other
    users can access it, read ``path`` directly. On an error, return ``path``.

    Args:
        path: Adapter weight file.

    Returns:
        The path of the staged copy, or ``path``.
    """
    cache_dir = envs.VLLM_NEURON_LORA_LOCAL_CACHE_DIR
    if not cache_dir:
        return path
    tmp = None
    try:
        st = os.stat(path)
        key = hashlib.sha1(
            f"{os.path.abspath(path)}:{st.st_size}:{st.st_mtime_ns}".encode()
        ).hexdigest()
        dst = os.path.join(cache_dir, key + os.path.splitext(path)[1])
        # Check the directory after makedirs, so that a directory that this call
        # creates is checked too.
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        if not _is_private_dir(cache_dir):
            _warn_not_staged(f"{cache_dir} is not a private directory of this user")
            return path
        max_bytes = int(envs.VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB * 1e9)
        if st.st_size > max_bytes:
            _warn_not_staged(
                f"{path} ({st.st_size / 1e9:.1f} GB) is larger than "
                "VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB"
            )
            return path
        if os.path.lexists(dst):
            # The directory check already stops planted files. The file check
            # still stops one if the directory check is ever weakened.
            if not _is_own_file(dst):
                _warn_not_staged(f"{dst} is not a regular file of this user")
                return path
            os.utime(dst)  # Update the recency for pruning.
            return dst
        with open(dst + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                if not os.path.exists(dst):
                    # Make space before the copy, so the limits hold at all times.
                    _prune_local_cache(cache_dir, st.st_size, max_bytes)
                    tmp = f"{dst}.tmp.{os.getpid()}"
                    shutil.copyfile(path, tmp)
                    os.replace(tmp, dst)
                    tmp = None
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        return dst
    except OSError as e:
        logger.warning(
            "Cannot stage LoRA file %s in host RAM (%s). Reading it directly.", path, e
        )
        return path
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.remove(tmp)


def _writer_alive(pid_text: str) -> bool:
    """Return whether the process that writes a partial copy still exists."""
    try:
        os.kill(int(pid_text), 0)
    except (ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True


def _prune_local_cache(cache_dir: str, incoming_bytes: int, max_bytes: int) -> None:
    """Remove the least recently used staged copies, to make space for a new one.

    After the call, one more copy of ``incoming_bytes`` fits in both limits:
    ``VLLM_NEURON_LORA_LOCAL_CACHE_MAX`` files and ``max_bytes`` in total.
    Removing a file that another worker has memory-mapped is safe. The mapping
    keeps the data. A partial copy (``<name>.tmp.<pid>``) whose writer process no
    longer exists (for example, a worker that was killed during the copy) is
    removed. A partial copy of a live writer counts toward the size limit.
    """
    max_files = envs.VLLM_NEURON_LORA_LOCAL_CACHE_MAX
    entries = []
    in_progress_bytes = 0
    for name in os.listdir(cache_dir):
        full = os.path.join(cache_dir, name)
        if name.endswith(".lock"):
            continue
        try:
            st = os.stat(full)
        except OSError:
            continue
        if ".tmp." in name:
            if _writer_alive(name.rsplit(".tmp.", 1)[1]):
                in_progress_bytes += st.st_size
            else:
                try:
                    os.remove(full)
                except OSError:
                    pass
            continue
        entries.append((st.st_mtime, st.st_size, full))
    entries.sort()
    count = len(entries)
    total = in_progress_bytes + sum(size for _, size, _ in entries)
    for _, size, full in entries:
        if count < max_files and total + incoming_bytes <= max_bytes:
            break
        for f in (full, full + ".lock"):
            try:
                os.remove(f)
            except OSError:
                pass
        count -= 1
        total -= size


def load_adapter_to_slot(
    model: torch.nn.Module,
    adapter_dir: str,
    slot_idx: int,
    max_lora_rank: int,
    tp_rank: int = 0,
    world_size: int = 1,
) -> dict:
    """Load one adapter into one slot of the per-slot LoRA parameters.

    All TP workers on a host load and shard the adapter at the same time. The
    host tensor work therefore uses one torch CPU thread for each worker, because
    multi-threaded CPU ops in all workers at once use more threads than the host
    has cores. The previous thread count is restored before the function returns.
    Each parameter slot is written whole from a zero-padded host block, so the
    slot does not need to be set to zeros first.

    Args:
        model: Model with the per-slot LoRA parameters.
        adapter_dir: PEFT adapter directory.
        slot_idx: Slot to write.
        max_lora_rank: Rank of the slot tensors.
        tp_rank: Tensor-parallel rank of this worker.
        world_size: Tensor-parallel world size.

    Returns:
        ``{id(param): (param, block)}`` for each parameter that was written. The
        caller sets the other parameters of the slot to zeros.
    """
    # All TP workers on a host load the adapter at once, so use one CPU thread
    # each to avoid oversubscribing the host. Restored in finally. Loading runs
    # synchronously in execute_model.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _WRITE_SINK.writes = []
        try:
            _load_adapter_to_slot_impl(
                model, adapter_dir, slot_idx, max_lora_rank, tp_rank, world_size
            )
            writes = _WRITE_SINK.writes
        finally:
            _WRITE_SINK.writes = None
        blocks = _slot_blocks(writes)
    finally:
        torch.set_num_threads(prev_threads)
    with torch.no_grad():
        for param, block in blocks.values():
            param.data[slot_idx] = block.to(param.device)
    return blocks


def _read_adapter_config(adapter_dir: str, max_lora_rank: int) -> tuple[int, float]:
    """Read and check ``adapter_config.json`` of a PEFT adapter.

    Args:
        adapter_dir: PEFT adapter directory.
        max_lora_rank: Rank of the slot tensors.

    Returns:
        The rank of the adapter and the scaling of its B weights.

    Raises:
        ValueError: If the adapter uses a PEFT feature that this loader does not
            apply, or if its rank is larger than ``max_lora_rank``.
    """
    with open(os.path.join(adapter_dir, "adapter_config.json"), "r") as f:
        adapter_config = json.load(f)

    unsupported = []
    if adapter_config.get("use_dora"):
        unsupported.append("use_dora")
    for key in ("rank_pattern", "alpha_pattern", "modules_to_save"):
        if adapter_config.get(key):
            unsupported.append(key)
    if adapter_config.get("bias", "none") != "none":
        unsupported.append(f"bias={adapter_config['bias']!r}")
    if "r" not in adapter_config:
        unsupported.append("no 'r' (rank)")
    if unsupported:
        raise ValueError(
            f"LoRA adapter {adapter_dir} uses PEFT settings that Neuron does not "
            f"support: {', '.join(unsupported)}."
        )

    rank = adapter_config["r"]
    if rank > max_lora_rank:
        raise ValueError(
            f"Adapter rank {rank} is larger than --max-lora-rank {max_lora_rank} "
            f"(adapter: {adapter_dir}). Increase --max-lora-rank, or use an "
            "adapter with a lower rank."
        )
    alpha = adapter_config.get("lora_alpha", rank)
    if adapter_config.get("use_rslora"):
        return rank, alpha / rank**0.5
    return rank, alpha / rank


def _load_adapter_to_slot_impl(
    model: torch.nn.Module,
    adapter_dir: str,
    slot_idx: int,
    max_lora_rank: int,
    tp_rank: int = 0,
    world_size: int = 1,
) -> None:
    """Read one adapter and write its weights into ``slot_idx``.

    Raises:
        ValueError: If the adapter config is not supported, if the adapter has
            weights for a module that has no LoRA weights, or if it has
            no weights for the LoRA target modules.
    """
    adapter_rank, scaling = _read_adapter_config(adapter_dir, max_lora_rank)

    weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(adapter_dir, "adapter_model.bin")
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    else:
        # Memory-map a host RAM copy (see _stage_local). Page faults on a network
        # file system are about 10x slower. The loaders slice before they read
        # data, so each TP worker reads only the pages that it needs.
        staged = _stage_local(weights_path)
        try:
            state_dict = safetensors_load(staged, device="cpu")
        except FileNotFoundError:
            # Another worker can prune the staged copy before this one opens it.
            if staged == weights_path:
                raise
            state_dict = safetensors_load(weights_path, device="cpu")

    state_dict = _rename_adapter_keys(state_dict, model)
    loaded_count = 0
    used_keys, untargeted_keys, untargeted_projections, target_names = (
        set(),
        set(),
        set(),
        [],
    )
    for module_name, module, weights in lora_plan_modules(model):
        for weight in weights:
            if weight.experts is not None:
                # check_lora_sharding stops this at startup.
                raise ValueError(
                    f"{module_name}.{weight.base_weight} is an expert weight, and LoRA "
                    "does not support expert weights."
                )
            peft_names = [
                peft_module_name(module_name, weight, p) for p in weight.projections
            ]
            if getattr(module, weight.lora_b, None) is None:
                # Not a target: apply_lora_to_model added no weights. As on
                # vLLM, the weights of the adapter for it are not used.
                for projection, peft_name in zip(weight.projections, peft_names):
                    pair = _projection_keys(state_dict, peft_name, adapter_dir)
                    if pair[0] is not None:
                        untargeted_keys.update(pair)
                        untargeted_projections.add(projection.name)
                continue
            target_names.extend(peft_names)
            keys = [_projection_keys(state_dict, n, adapter_dir) for n in peft_names]
            used_keys.update(key for pair in keys for key in pair if key)
            load = (
                _load_row_parallel
                if weight.parallel == "row"
                else _load_column_parallel
            )
            loaded = load(
                module,
                weight,
                keys,
                state_dict,
                slot_idx,
                scaling,
                max_lora_rank,
                tp_rank,
                world_size,
            )
            loaded_count += int(loaded)

    if not target_names:
        raise ValueError(
            f"The model has no LoRA weights, so LoRA adapter {adapter_dir} cannot "
            "load. Call apply_lora_to_model before the adapter load."
        )
    _check_all_keys_in_plan(state_dict, used_keys | untargeted_keys, adapter_dir)
    if loaded_count == 0 and untargeted_projections:
        raise ValueError(
            f"LoRA adapter {adapter_dir} has weights only for the projections "
            f"{sorted(untargeted_projections)}, which are not LoRA target modules. "
            "Add them to the LoRA target modules (--lora-target-modules), or use "
            "an adapter for the target modules."
        )
    if loaded_count == 0:
        raise ValueError(
            f"LoRA adapter {adapter_dir} has no weights for the LoRA target "
            "modules. The loader reads the keys that end with "
            f"'{target_names[0]}.lora_A.weight' and '{target_names[0]}.lora_B.weight', "
            "and the keys of the other target projections. Use an adapter for this "
            "model."
        )
    # One warning for each adapter, from the first rank only.
    if untargeted_projections and tp_rank == 0:
        _warn_untargeted_weights_ignored(
            adapter_dir, tuple(sorted(untargeted_projections))
        )
    logger.debug(
        "Loaded LoRA adapter %s into slot %d (rank=%d, scaling=%.3f, %d LoRA base weights)",
        adapter_dir,
        slot_idx,
        adapter_rank,
        scaling,
        loaded_count,
    )


@functools.cache
def _warn_embeddings_ignored(adapter_dir: str, keys: tuple) -> None:
    """Log once for each adapter that its full embedding weights are not used."""
    logger.warning(
        "LoRA adapter %s has full embedding weights %s. The base model "
        "embeddings are used instead, so tokens added to the vocabulary for "
        "the adapter are not supported.",
        adapter_dir,
        list(keys),
    )


@functools.cache
def _warn_untargeted_weights_ignored(adapter_dir: str, names: tuple) -> None:
    """Log once for each adapter that its weights for non-target projections are not used."""
    logger.warning(
        "LoRA adapter %s has weights for the projections %s, which are not LoRA "
        "target modules. The loader does not use these weights. To use them, add "
        "the projections to the LoRA target modules (--lora-target-modules).",
        adapter_dir,
        list(names),
    )


def _check_all_keys_in_plan(state_dict: dict, plan_keys: set, adapter_dir: str):
    """Raise if the adapter has a weight for a module that has no LoRA weights.

    ``plan_keys`` holds the keys of the target projections and of the other
    LoRA projections of the model. A weight for another module
    would otherwise be ignored, and the adapter output would be wrong. Full
    ``embed_tokens``/``lm_head`` weights, which PEFT saves after a vocabulary
    resize, are not applied, with a warning. A trained head
    (``modules_to_save``) is rejected earlier.
    """
    unused, embeddings = [], []
    for key in state_dict:
        if key in plan_keys:
            continue
        if _EMBEDDING_KEY_RE.search(key):
            embeddings.append(key)
        else:
            unused.append(key)
    if embeddings:
        _warn_embeddings_ignored(adapter_dir, tuple(embeddings))
    if unused:
        raise ValueError(
            f"LoRA adapter {adapter_dir} has weights for modules that do not have "
            f"LoRA weights in the model, for example {unused[0]!r}. Use an adapter "
            "for this model. For a custom model, check get_lora_layout() and "
            "packed_modules_mapping. If the module paths differ from the Hugging "
            "Face paths, declare hf_to_vllm_mapper."
        )
