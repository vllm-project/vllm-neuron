# SPDX-License-Identifier: Apache-2.0
"""LoRA adapter slot manager for Neuron.

The manager has the same external contract as the vLLM ``WorkerLoRAManager``
(``add_adapter``, ``remove_adapter``, ``set_active_adapters``,
``list_adapters``). It writes adapter weights directly into the per-slot LoRA
parameters on the model, because Neuron models use plain ``nn.Parameter``
tensors and functional ops, not ``LoRALinear`` modules.
"""

import logging
import os
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence

import torch
from torch import nn

from vllm.exceptions import LoRAAdapterNotFoundError
from vllm.lora.request import LoRARequest
from vllm_neuron.vllm.lora.checkpoint import load_adapter_to_slot
from vllm_neuron.vllm.lora.model import lora_parameters

logger = logging.getLogger(__name__)


class NeuronLoRAManager:
    """Keep LoRA adapters in the HBM slots of the model, with LRU eviction.

    Slot 0 is the base model. It always holds zeros, so it adds no LoRA
    contribution. Slots 1 to ``max_loras`` hold adapters. The manager keys each
    adapter by its ``lora_int_id``. When no slot is free, the manager evicts the
    least recently used adapter.

    Args:
        model: A ``SupportsLoRA`` model, after ``apply_lora_to_model``.
        max_loras: Number of adapter slots (slot 0 is not included).
        max_lora_rank: Rank of the slot tensors. Adapters with a smaller rank
            are zero-padded.
        tp_rank: Tensor-parallel rank of this worker.
        world_size: Tensor-parallel world size.

    Example:
        >>> manager = NeuronLoRAManager(model, max_loras=4, max_lora_rank=64)
        >>> manager.set_active_adapters([LoRARequest("sql", 1, "/adapters/sql")])
        >>> manager.build_adapter_ids([1, 0], torch.device("cpu"))
        tensor([1, 0])
    """

    def __init__(
        self,
        model: nn.Module,
        max_loras: int,
        max_lora_rank: int,
        tp_rank: int = 0,
        world_size: int = 1,
    ):
        if max_loras < 1:
            raise ValueError(f"max_loras must be at least 1, got {max_loras}.")
        self.model = model
        self.max_loras = max_loras
        self.max_lora_rank = max_lora_rank
        self.tp_rank = tp_rank
        self.world_size = world_size

        self._id_to_slot: dict[int, int] = {}
        # The name and the lora_path of the last load of each adapter id. The
        # record stays after an eviction. remove_adapter deletes it. Upstream
        # /v1/unload_lora_adapter does not call remove_lora, so a server keeps
        # one small record for each adapter id that it loads.
        self._last_load: dict[int, tuple[str, str]] = {}
        # Resident adapter ids, from least to most recently used.
        self._lru: OrderedDict[int, int] = OrderedDict()
        self._free_slots: list[int] = list(range(1, max_loras + 1))

    @property
    def capacity(self) -> int:
        """Return the number of adapter slots."""
        return self.max_loras

    def list_adapters(self) -> set[int]:
        """Return the ids of the resident adapters."""
        return set(self._id_to_slot)

    def add_adapter(self, lora_request: LoRARequest) -> bool:
        """Load an adapter into a slot, if it is not resident.

        With ``load_inplace=True`` (``/v1/load_lora_adapter``), the manager loads
        a resident adapter again from its ``lora_path`` into its slot, as the
        vLLM ``WorkerLoRAManager`` does.

        Args:
            lora_request: The adapter to load.

        Returns:
            True if the manager loaded the adapter, or loaded it again in place.
            False if the adapter was resident and the request does not set
            ``load_inplace``.

        Raises:
            ValueError: If the ``lora_int_id`` belongs to another adapter, also
                after an eviction (see ``remove_adapter``). Also if vLLM cannot
                resolve the adapter path, or if the loader rejects the adapter.
                A rejected in-place load keeps the old weights.
        """
        return self._add(lora_request, load_inplace=lora_request.load_inplace)

    def _add(
        self,
        lora_request: LoRARequest,
        load_inplace: bool,
        lora_path: "str | None" = None,
    ) -> bool:
        """Make an adapter resident. If ``load_inplace``, load a resident one again.

        ``lora_path`` replaces the ``lora_path`` of the request, if it is given.
        """
        lora_id = lora_request.lora_int_id
        lora_name = lora_request.lora_name
        lora_path = lora_request.lora_path if lora_path is None else lora_path
        last = self._last_load.get(lora_id)
        if last is not None and last[0] != lora_name:
            # A reused id with another name would serve the wrong weights. The
            # id belongs to its adapter until remove_adapter, also after an
            # eviction, so the rule does not depend on the eviction order.
            raise ValueError(
                f"lora_int_id {lora_id} was loaded for adapter '{last[0]}', but "
                f"the request names '{lora_name}'. Give each adapter its own "
                f"lora_int_id, or remove adapter '{last[0]}' after its requests "
                "finish."
            )

        if lora_id in self._id_to_slot:
            self._lru.move_to_end(lora_id)
            if not load_inplace:
                return False
            # The path resolves first, so a bad path keeps the old weights.
            adapter_path = self._resolve_adapter_path(lora_name, lora_path)
            slot = self._id_to_slot[lora_id]
            # A step in flight can still read the old weights, as in an eviction.
            self._wait_for_device()
            # The loader checks the whole adapter before it writes the slot, so a
            # rejected adapter keeps the old weights, as upstream does.
            blocks = self._load_to_slot(adapter_path, slot)
            self._zero_uncovered(slot, blocks)
            self._last_load[lora_id] = (lora_name, lora_path)
            logger.debug(
                "Loaded adapter '%s' (id=%d) again into slot %d",
                lora_name,
                lora_id,
                slot,
            )
            return True

        # Resolve the path before a slot is taken, so a bad path evicts nothing.
        adapter_path = self._resolve_adapter_path(lora_name, lora_path)
        slot = self._allocate_slot()
        try:
            blocks = self._load_to_slot(adapter_path, slot)
            self._zero_uncovered(slot, blocks)
        except Exception:
            # A free slot must hold zeros.
            self._zero_slot(slot)
            self._free_slots.append(slot)
            raise

        self._id_to_slot[lora_id] = slot
        self._last_load[lora_id] = (lora_name, lora_path)
        self._lru[lora_id] = slot
        logger.debug(
            "Loaded adapter '%s' (id=%d) into slot %d", lora_name, lora_id, slot
        )
        return True

    def remove_adapter(self, lora_id: int) -> bool:
        """Remove an adapter and set its slot to zeros.

        The manager forgets the name and the path of the last load, also of an
        evicted adapter. Thus another adapter can then use the id, and a later
        request with the id loads its own ``lora_path``. Remove an adapter
        after its requests finish: the next step of a running request of the
        adapter loads it again, and the id then belongs to the adapter again.

        Args:
            lora_id: Id of the adapter to remove.

        Returns:
            True if the manager knew the adapter, also an evicted adapter. False
            if it did not know the id.
        """
        known = self._last_load.pop(lora_id, None) is not None
        if lora_id not in self._id_to_slot:
            return known
        slot = self._id_to_slot.pop(lora_id)
        self._lru.pop(lora_id, None)
        self._wait_for_device()
        self._zero_slot(slot)
        self._free_slots.append(slot)
        logger.debug("Removed adapter id=%d from slot %d", lora_id, slot)
        return True

    def remove_all_adapters(self) -> None:
        """Remove all resident adapters, and forget the last loads of all adapters."""
        for lora_id in list(self._id_to_slot):
            self.remove_adapter(lora_id)
        self._last_load.clear()

    def set_active_adapters(
        self,
        lora_requests: Iterable[LoRARequest | None],
        mapping: object = None,
        protected_ids: Iterable[int] = (),
    ) -> None:
        """Make all adapters of a batch resident before the forward pass.

        The adapters of the batch, and the adapters in ``protected_ids``, are never
        evicted to make space for the adapters of the batch.

        A step does not load a resident adapter again, even with
        ``load_inplace=True``. The API server keeps that flag on the request of
        each later prompt, and on the prompts of an older version too. Only
        ``add_adapter`` loads an adapter in place. A step loads an evicted
        adapter from the path of its last load, which can be newer than the
        ``lora_path`` of an older prompt.

        Args:
            lora_requests: The adapters of the batch. None entries are ignored.
            mapping: Not used. ``build_adapter_ids`` maps tokens to slots. The
                argument is kept for the vLLM manager contract.
            protected_ids: Ids of adapters that live requests outside the batch
                use (for example decodes that a prefill step does not schedule).

        Raises:
            RuntimeError: If the batch uses more distinct adapters than there
                are slots.
            ValueError: If the ``lora_int_id`` of a request belongs to another
                adapter (see ``add_adapter``).
        """
        requests = [r for r in lora_requests if r is not None]
        distinct_ids = {r.lora_int_id for r in requests if r.lora_int_id != 0}
        if len(distinct_ids) > self.max_loras:
            raise RuntimeError(
                f"The batch uses {len(distinct_ids)} distinct LoRA adapters, but "
                f"only {self.max_loras} adapter slots exist. Increase --max-loras, "
                "or use fewer distinct adapters in one batch."
            )
        # Mark the protected and batch adapters as most recently used first, so
        # that a new load cannot evict them.
        for lora_id in (*protected_ids, *(r.lora_int_id for r in requests)):
            if lora_id in self._lru:
                self._lru.move_to_end(lora_id)
        for r in requests:
            if r.lora_int_id == 0:
                continue
            # _add rejects a request that names another adapter, so the path
            # of the last load is always the path of this adapter.
            last = self._last_load.get(r.lora_int_id)
            self._add(
                r, load_inplace=False, lora_path=None if last is None else last[1]
            )

    def get_slot_for_id(self, lora_int_id: int) -> int:
        """Return the slot of an adapter id, or 0 (base) if it is not resident."""
        return self._id_to_slot.get(lora_int_id, 0)

    def build_adapter_ids(
        self, token_lora_ids: Sequence[int], device: torch.device
    ) -> torch.Tensor:
        """Map a per-token list of adapter ids to slot indices.

        Args:
            token_lora_ids: The ``lora_int_id`` of each token. Id 0 is the base model.
            device: Device of the result.

        Returns:
            An int64 tensor with one slot index for each token.
        """
        slot_ids = [self.get_slot_for_id(lora_id) for lora_id in token_lora_ids]
        return torch.tensor(slot_ids, dtype=torch.int64, device=device)

    def _allocate_slot(self) -> int:
        """Return a free slot. If no slot is free, evict the least recently used adapter.

        An evicted slot keeps its old contents. The caller overwrites it.
        """
        if self._free_slots:
            return self._free_slots.pop(0)
        evicted_id, evicted_slot = self._lru.popitem(last=False)
        del self._id_to_slot[evicted_id]
        logger.debug("Evicted adapter id=%d from slot %d", evicted_id, evicted_slot)
        self._wait_for_device()
        return evicted_slot

    def _wait_for_device(self) -> None:
        """Wait until the device has finished the steps already queued.

        A slot that held an adapter can still be read by a step that is in flight
        (for example with async scheduling). Waiting before the slot is
        overwritten makes the write independent of how the runtime orders a host
        write against a running graph. Only eviction, removal and an in-place
        load call this.
        """
        param = next(iter(self._lora_params()), None)
        if param is not None and param.device.type == "neuron":
            torch.neuron.synchronize()

    def _resolve_adapter_path(self, lora_name: str, lora_path: str) -> str:
        """Return the local adapter directory for the ``lora_path`` of a request.

        As the vLLM ``WorkerLoRAManager`` does, resolve the path with
        ``get_adapter_absolute_path``. It expands ``~`` and makes an existing
        relative path absolute. It treats another relative path as a Hugging
        Face Hub repo ID, and downloads the repo to the local cache.

        Raises:
            ValueError: If vLLM cannot resolve the path, or if the resolved
                directory has no ``adapter_config.json``. The message has the
                text of ``LoRAAdapterNotFoundError``, so ``/v1/load_lora_adapter``
                gives 404, as on upstream vLLM.
        """
        # Import here: vllm.lora.utils loads the vLLM layers, and only LoRA needs it.
        from vllm.lora.utils import get_adapter_absolute_path

        try:
            adapter_dir = get_adapter_absolute_path(lora_path) if lora_path else ""
        except FileNotFoundError as err:
            # No Hub access (HF_HUB_OFFLINE=1 or no network), and the repo is not
            # in the local cache.
            raise ValueError(
                _adapter_not_found_message(
                    lora_name,
                    lora_path,
                    f"vLLM cannot resolve the path: {str(err).rstrip('.')}.",
                )
            ) from err
        if adapter_dir and os.path.isfile(
            os.path.join(adapter_dir, "adapter_config.json")
        ):
            return adapter_dir
        raise ValueError(
            _adapter_not_found_message(
                lora_name,
                lora_path,
                f"The path resolves to '{adapter_dir}', which has no "
                "adapter_config.json.",
            )
        )

    def _load_to_slot(self, adapter_dir: str, slot_idx: int) -> dict:
        """Load the adapter weights from ``adapter_dir`` into ``slot_idx``.

        Returns:
            The parameter blocks that the load wrote, keyed by ``id(param)``.
        """
        return load_adapter_to_slot(
            model=self.model,
            adapter_dir=adapter_dir,
            slot_idx=slot_idx,
            max_lora_rank=self.max_lora_rank,
            tp_rank=self.tp_rank,
            world_size=self.world_size,
        )

    def _lora_params(self) -> Iterator[torch.Tensor]:
        """Yield every per-slot LoRA parameter of the model."""
        return lora_parameters(self.model)

    def _zero_slot(self, slot_idx: int) -> None:
        """Set ``slot_idx`` of every LoRA parameter to zeros."""
        with torch.no_grad():
            for param in self._lora_params():
                param.data[slot_idx] = torch.zeros_like(param.data[slot_idx])

    def _zero_uncovered(self, slot_idx: int, blocks: dict) -> int:
        """Set ``slot_idx`` to zeros in each LoRA parameter that the load did not write.

        Returns:
            The number of parameters set to zeros.
        """
        count = 0
        with torch.no_grad():
            for param in self._lora_params():
                if id(param) not in blocks:
                    param.data[slot_idx] = torch.zeros_like(param.data[slot_idx])
                    count += 1
        return count


def _adapter_not_found_message(lora_name: str, lora_path: str, reason: str) -> str:
    """Return the error message for an adapter that the manager cannot find."""
    return (
        f"{LoRAAdapterNotFoundError(lora_name, lora_path)}. {reason} Give the "
        "adapter directory or a Hugging Face Hub repo ID as the lora_path, for "
        f"example --lora-modules {lora_name}=/path/to/adapter."
    )
