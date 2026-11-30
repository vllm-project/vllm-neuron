# SPDX-License-Identifier: Apache-2.0
"""EAGLE3 speculator for the V2 Neuron model runner.

Choose the target layers whose hidden states the EAGLE3 draft reads, and load
the draft. The draft model itself is the Neuron ``Eagle3LlamaForCausalLM`` or
``PEagleLlamaForCausalLM`` implementation. The draft load and the draft graph
are shared with MTP (see :mod:`..hidden_state.speculator`).
"""

from __future__ import annotations

import logging

import torch

from ..hidden_state.speculator import NeuronHiddenStateDraftSpeculator
from .eagle3_utils import _draft_model_architecture, resolve_aux_hidden_state_layers

logger = logging.getLogger(__name__)


class NeuronEagle3Speculator(NeuronHiddenStateDraftSpeculator):
    """Build, load, and bind the EAGLE3 draft model of the V2 runner.

    Args:
        vllm_config: Engine configuration with an EAGLE3 ``speculative_config``.
        device: Device of the draft weights and graph.
        num_spec_tokens: Draft positions ``K`` per row.

    Example:
        The V2 runner calls the speculator in this order:

        >>> spec = NeuronEagle3Speculator(vllm_config, device, 3)  # doctest: +SKIP
        >>> layers = spec.aux_hidden_state_layers(target)  # doctest: +SKIP
        >>> spec.load(target, num_target_layers, target_hidden_size)  # doctest: +SKIP
        >>> kv_spec = spec.get_kv_spec()  # doctest: +SKIP
        >>> spec.bind_kv_cache(kv_caches)  # doctest: +SKIP
        >>> serving, capture = spec.compile_adapter(  # doctest: +SKIP
        ...     eager=False,
        ...     backend=envs.get_compile_backend_name(),
        ...     fullgraph=True,
        ...     options={},
        ...     capture=True,
        ... )
    """

    def aux_hidden_state_layers(self, target_model: torch.nn.Module) -> tuple[int, ...]:
        """Return the auxiliary target layers for this draft checkpoint.

        See :func:`.eagle3_utils.resolve_aux_hidden_state_layers`.
        """
        return resolve_aux_hidden_state_layers(
            self.draft_model_config.hf_config, target_model
        )

    def load(
        self,
        target_model: torch.nn.Module,
        target_num_layers: int,
        target_hidden_size: int,
        target_hidden_pad_groups: int = 1,
    ) -> torch.nn.Module:
        """Build the draft model on ``meta``, load its weights, and publish it.

        The draft layer indices continue after the target layers, so the draft
        KV-cache layer names do not collide with the target's.

        Args:
            target_model: The loaded target model.
            target_num_layers: Number of target decoder layers.
            target_hidden_size: The target's (possibly padded) hidden size.
            target_hidden_pad_groups: Padding layout of the target hidden
                dimension.

        Returns:
            The loaded draft model.
        """
        from vllm_neuron.model.registry import get_models

        hf_config = self.draft_model_config.hf_config
        arch = _draft_model_architecture(
            self.draft_model_config.architecture, hf_config
        )
        model_cls = dict(get_models())[arch]

        # Keep the checkpoint width before padding it to the target's width.
        if getattr(hf_config, "unpadded_hidden_size", None) is None:
            hf_config.unpadded_hidden_size = hf_config.hidden_size
        if target_hidden_size != hf_config.hidden_size:
            hf_config.hidden_size = target_hidden_size
        # The draft reads the target's auxiliary hidden states, so its input
        # projection must use the target's padding layout.
        hf_config.target_hidden_pad_groups = target_hidden_pad_groups
        logger.info(
            "Draft hidden layout: unpadded=%d padded=%d target_hidden_pad_groups=%d",
            hf_config.unpadded_hidden_size,
            hf_config.hidden_size,
            target_hidden_pad_groups,
        )
        model = self._build_and_load_draft(
            model_cls,
            hf_config,
            target_model,
            target_num_layers,
            metric_name=self.draft_model_path,
        )
        logger.info(
            "Loaded the %s draft model %s (K=%d, kv_fill_only=%s)",
            arch,
            self.draft_model_path,
            self.num_spec_tokens,
            self.kv_fill_only,
        )
        return model
