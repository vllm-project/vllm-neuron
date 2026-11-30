# SPDX-License-Identifier: Apache-2.0
"""Draft-model plumbing shared by the speculators of the V2 runner.

A speculator owns the draft model of one speculative method. The runner calls
it in this order: choose the target hidden states that feed the draft
(``aux_hidden_state_layers``, or the final hidden states when
``requires_final_hidden_states`` is set), load the draft with the target model
(``load(target_model, ...)``), let it share target weights
(``share_target_weights``) and check the sharing
(``check_target_weights_shared``), describe and bind its KV cache, then build
and compile its draft graph. This module holds the steps that do not depend
on the method.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from vllm_neuron.model.kv_cache import KVSpec


class NeuronSpeculator:
    """Base of the V2 speculators.

    Subclasses set ``num_spec_tokens``, ``draft_model_path`` and
    ``kv_fill_only``, set ``model``, ``layer_names`` and
    ``_weight_load_intervals`` in ``load``, and implement ``load`` and
    ``build_adapter``. A speculator that reads auxiliary target layers also
    implements ``aux_hidden_state_layers``.

    Attributes:
        model: The loaded draft model, or ``None`` before ``load``.
        layer_names: Attention layer names of the draft model.
        supports_hybrid_cache: Whether the speculator keeps the recurrent state
            of a hybrid target model. The runner rejects a hybrid target with a
            speculator that does not.
        requires_final_hidden_states: Whether the draft reads the target's
            final hidden states instead of auxiliary layers. The runner then
            calls the target's ``enable_mtp_hidden_states``.
        _weight_load_intervals: ``perf_counter`` intervals of the draft weight
            load. The runner excludes them from the initialization time.
    """

    model: Any = None
    layer_names: list[str]
    supports_hybrid_cache: bool = False
    requires_final_hidden_states: bool = False
    _weight_load_intervals: Sequence[tuple[float, float]] = ()

    def share_target_weights(self, target_model: torch.nn.Module) -> None:
        """Point draft weights that the checkpoint omits at the target's.

        The default draft owns all of its weights, so this does nothing.

        Args:
            target_model: The loaded target model.
        """
        del target_model

    def check_target_weights_shared(self, target_model: torch.nn.Module) -> None:
        """Check the weights that the draft shares with the target.

        The default draft shares no weights, so this does nothing.

        Args:
            target_model: The loaded target model.
        """
        del target_model

    def get_kv_spec(self) -> KVSpec:
        """Return the draft model's KV-cache layer specification."""
        return self.model.get_kv_spec()

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the draft layers' entries of ``kv_caches`` to the draft model.

        Args:
            kv_caches: ``[key_cache, value_cache]`` per KV-cache layer name.
        """
        self.model.bind_kv_cache(kv_caches)

    def build_adapter(self) -> torch.nn.Module:
        """Return a new, uncompiled draft-graph adapter."""
        raise NotImplementedError

    def decode_window_positions(self) -> int:
        """Return the window positions a verify step uses past a row's count.

        A verify row at computed count ``n`` writes its tokens at positions
        ``n`` onward, and the draft graph of the step reads the same block
        table. The decode context-length bucket of the step must hold
        ``n`` plus this many positions.
        """
        raise NotImplementedError

    def draft_bucket_name(self, padded_num_tokens: int) -> str:
        """Return the metric bucket name of a draft graph.

        Args:
            padded_num_tokens: Token count of the target graph of the step.

        Returns:
            ``draft_fused_s{tokens}``, the V1 EAGLE draft name.
        """
        return f"draft_fused_s{padded_num_tokens}"

    def compile_adapter(
        self,
        *,
        eager: bool,
        backend: str,
        fullgraph: bool,
        options: dict,
        capture: bool,
    ) -> tuple[torch.nn.Module, torch.nn.Module | None]:
        """Build the draft-graph adapter and compile it like the target adapter.

        Args:
            eager: Return the adapter uncompiled, for CPU eager execution.
            backend: ``torch.compile`` backend of the serving graph.
            fullgraph: Whether to require a single graph. Use the target
                adapter's setting.
            options: Backend options, shared with the target adapter.
            capture: Whether to also build a graph-capture adapter for
                parallel compilation.

        Returns:
            ``(serving_adapter, capture_adapter)``. ``capture_adapter`` is
            ``None`` unless ``capture`` is set and ``eager`` is not.
        """
        adapter = self.build_adapter()
        if eager:
            return adapter, None
        capture_adapter = None
        if capture:
            capture_adapter = torch.compile(
                adapter,
                backend="neuron_libtorch_graph_capture",
                fullgraph=fullgraph,
                options=options,
            )
        serving = torch.compile(
            adapter, backend=backend, fullgraph=fullgraph, options=options
        )
        return serving, capture_adapter

    def draft_metadata(self, attn_metadata: dict[str, Any]) -> dict[str, Any]:
        """Select the draft layers' entries of per-layer attention metadata.

        Args:
            attn_metadata: Attention metadata per layer name, built for the
                target step.

        Returns:
            The entries of the draft layers, keyed by layer name.

        Raises:
            KeyError: If a draft layer has no metadata, which means it is not
                in a KV-cache group.
        """
        return {name: attn_metadata[name] for name in self.layer_names}
