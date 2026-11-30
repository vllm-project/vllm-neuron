# SPDX-License-Identifier: Apache-2.0
"""Base speculator of draft models that read target hidden states.

EAGLE3 and MTP drafts read hidden states of the target step and run in one
draft graph (:class:`.draft_adapter.NeuronHiddenStateDraftAdapter`). This
module holds what they share: the draft configuration, the draft build and
weight load, and the draft graph. The subclasses choose the draft model class
and the target hidden states it reads.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import torch

from vllm_neuron import envs
from vllm_neuron.metrics import MODEL_LOAD_SIZE, MODEL_LOAD_TIME
from vllm_neuron.model.neuron_config import NeuronConfig, OnDeviceSamplingConfig

from ..speculator import NeuronSpeculator
from .draft_adapter import NeuronHiddenStateDraftAdapter

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)


class NeuronHiddenStateDraftSpeculator(NeuronSpeculator):
    """Build, load, and bind a draft model that reads target hidden states.

    Args:
        vllm_config: Engine configuration with a ``speculative_config``.
        device: Device of the draft weights and graph.
        num_spec_tokens: Draft positions ``K`` per row.

    Attributes:
        kv_fill_only: Whether the draft graph only writes the draft KV cache.
            True for a pure KV producer of disaggregated inference, whose
            drafts are never used locally.
        model: The loaded draft model, or ``None`` before ``load``.
        layer_names: Attention layer names of the draft model.
        aliases_target_head_before_load: Whether the draft takes the target's
            embedding and LM head before its weight load (see
            :meth:`_build_and_load_draft`).
    """

    aliases_target_head_before_load = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        num_spec_tokens: int,
    ) -> None:
        spec = vllm_config.speculative_config
        self.vllm_config = vllm_config
        self.device = device
        self.num_spec_tokens = num_spec_tokens
        self.draft_model_config = spec.draft_model_config
        self.draft_model_path = spec.model
        kv_cfg = vllm_config.kv_transfer_config
        self.kv_fill_only = bool(
            kv_cfg is not None and kv_cfg.is_kv_producer and not kv_cfg.is_kv_consumer
        )
        self.model: Any = None
        self.layer_names: list[str] = []

    def _build_and_load_draft(
        self,
        model_cls: type,
        hf_config,
        target_model: torch.nn.Module,
        target_num_layers: int,
        *,
        metric_name: str,
    ) -> torch.nn.Module:
        """Build the draft model on ``meta``, load its weights, and publish it.

        The draft layer indices continue after the target layers, so the draft
        KV-cache layer names do not collide with the target's. With
        ``VLLM_NEURON_CPU_COMPILE``, only the small constants that the trace
        bakes in load, such as the KV-cache scales.

        Args:
            model_cls: Registered draft model class. It builds with
                ``from_configs(config, start_layer_idx, neuron_config)``.
            hf_config: Draft model configuration.
            target_model: The loaded target model. A draft that shares its
                embedding and LM head takes them from this model.
            target_num_layers: Number of target decoder layers.
            metric_name: Model label of the load-time and load-size metrics.

        Returns:
            The loaded draft model.

        Example:
            >>> model = speculator._build_and_load_draft(  # doctest: +SKIP
            ...     model_cls, hf_config, target, 64, metric_name="/models/draft"
            ... )
        """
        # Drafts are greedy, independent of the request sampling parameters.
        neuron_config = NeuronConfig(
            on_device_sampling_config=OnDeviceSamplingConfig(all_greedy=True)
        )
        with torch.device("meta"):
            model = model_cls.from_configs(
                config=hf_config,
                start_layer_idx=target_num_layers,
                neuron_config=neuron_config,
            )
        model.num_speculative_tokens = self.num_spec_tokens
        model.kv_fill_only = self.kv_fill_only
        # A draft that shares target weights takes them while it is still on
        # meta, so the load skips them and allocates no copies. A CPU-compile
        # load moves the draft to meta, which would move the shared target
        # tensors too, so that path shares them after the load instead.
        if self.aliases_target_head_before_load and not envs.VLLM_NEURON_CPU_COMPILE:
            model.alias_target_head(target_model)

        load_start = time.perf_counter()
        if envs.VLLM_NEURON_CPU_COMPILE:
            if hasattr(model, "load_weights_lite"):
                model.load_weights_lite(
                    self.draft_model_path,
                    torch.device("cpu"),
                    self.vllm_config.load_config.download_dir,
                )
            else:
                logger.warning(
                    "The %s draft has no load_weights_lite, so the CPU compile "
                    "loads none of its constants. The trace bakes the default "
                    "values, for example of the KV-cache scales, and the graph "
                    "can differ from the one compiled on the device.",
                    model_cls.__name__,
                )
            model = model.to("meta")
            load_end = time.perf_counter()
        else:
            model.load_weights(
                self.draft_model_path,
                self.device,
                self.vllm_config.load_config.download_dir,
            )
            model = model.to(self.device)
            load_end = time.perf_counter()
            MODEL_LOAD_TIME.labels(model_name=metric_name).set(load_end - load_start)
            # Count only the bytes that the draft owns, not shared target weights.
            # An EAGLE3 draft owns all of its weights, so it counts every byte.
            shared = {id(p) for p in target_model.parameters()}
            MODEL_LOAD_SIZE.labels(model_name=metric_name).set(
                sum(p.nbytes for p in model.parameters() if id(p) not in shared)
            )
        self._weight_load_intervals = [(load_start, load_end)]
        self.model = model
        self.layer_names = [layer.name for layer in model.get_kv_spec().layers]
        return model

    def build_adapter(self) -> NeuronHiddenStateDraftAdapter:
        """Return a new, uncompiled draft-graph adapter."""
        return NeuronHiddenStateDraftAdapter(self.model)

    def decode_window_positions(self) -> int:
        """Return ``2 * K``: ``K + 1`` verify positions, then ``K - 1`` draft steps."""
        return 2 * self.num_spec_tokens
