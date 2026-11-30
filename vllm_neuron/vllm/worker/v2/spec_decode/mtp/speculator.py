# SPDX-License-Identifier: Apache-2.0
"""Load a multi-token-prediction (MTP) draft model for the V2 model runner.

An MTP draft is one extra decoder layer of the target checkpoint. It reads the
target's final hidden states, not auxiliary layers, and runs in the draft
graph that EAGLE3 also uses (see :mod:`..hidden_state`). A hybrid target keeps
its recurrent state through the verify checkpoints, so this speculator
supports hybrid targets.

The draft architecture names a registered Neuron model that implements
:class:`vllm_neuron.model.interfaces.MTPDraftModel`. Its
``alias_target_head(target_model)`` points the weights that it shares with the
target at the target's, so that HBM holds one copy of each vocabulary matrix.

This speculator sets no draft-width limit of its own: vLLM checks the width
against the draft configuration's ``n_predict``, and a model that cannot serve
a width rejects it itself.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from vllm_neuron.model.interfaces import MTPDraftModel

from ..hidden_state.speculator import NeuronHiddenStateDraftSpeculator

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)

# The members of MTPDraftModel, to name the missing ones in an error.
_MTP_DRAFT_MEMBERS = (
    "shared_target_weights",
    "from_configs",
    "load_weights",
    "alias_target_head",
    "get_kv_spec",
    "bind_kv_cache",
)


class NeuronMTPSpeculator(NeuronHiddenStateDraftSpeculator):
    """Load an MTP draft layer and run it through the hidden-state draft graph.

    Args:
        vllm_config: Engine configuration with an MTP ``speculative_config``.
        device: Device of the draft weights and graph.
        num_spec_tokens: Draft positions ``K`` per row.

    Raises:
        NotImplementedError: If ``num_spec_tokens`` is not a positive integer,
            or the target is not a hybrid model, or the engine uses expert
            parallelism across data-parallel ranks.
        ValueError: If the draft architecture is not a registered MTP model.

    Example:
        >>> spec = NeuronMTPSpeculator(vllm_config, device, 3)  # doctest: +SKIP
        >>> spec.load(target, target_num_layers=64, target_hidden_size=5120)  # doctest: +SKIP
    """

    supports_hybrid_cache = True
    requires_final_hidden_states = True
    # The draft takes the target's embedding and LM head before its load, so
    # HBM never holds a second copy (see _build_and_load_draft).
    aliases_target_head_before_load = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        num_spec_tokens: int,
    ) -> None:
        if (
            not isinstance(num_spec_tokens, int)
            or isinstance(num_spec_tokens, bool)
            or num_spec_tokens < 1
        ):
            raise NotImplementedError(
                "The MTP draft width is not a positive integer. "
                f"Set num_speculative_tokens to 1 or more; got {num_spec_tokens!r}."
            )
        super().__init__(vllm_config, device, num_spec_tokens)
        # The runner builds the speculator before the target weights load, so
        # these checks fail before that long load.
        self._check_target(vllm_config)
        self._model_cls = self._resolve_draft_model_class()

    @staticmethod
    def _check_target(vllm_config: VllmConfig) -> None:
        """Reject the targets and the parallel layouts that MTP cannot serve.

        MTP is validated only with a hybrid target (Qwen3.8), so a dense
        target fails here until it is tested.

        Nothing in the MTP draft, the verify graph or the recurrent state
        commit depends on how the target computes its MLP. The verify graph
        also serves Mixture-of-Experts targets with EAGLE3. Thus a
        Mixture-of-Experts target is served, also with expert parallelism
        inside one data-parallel rank.

        Expert parallelism across data-parallel ranks is rejected. An idle
        rank then runs the target graph as a dummy, but not the draft graph
        (``NeuronModelRunnerV2._draft_dp_collectives_active``), because an
        EAGLE3 draft is dense. The MTP draft of a Mixture-of-Experts target
        can have an expert layer, whose collectives then have no partner on
        the idle rank.

        Args:
            vllm_config: Engine configuration with an MTP draft.

        Raises:
            NotImplementedError: If the target is not a hybrid model, or the
                engine uses expert parallelism across data-parallel ranks.
        """
        model_config = vllm_config.model_config
        if not getattr(model_config, "is_hybrid", False):
            raise NotImplementedError(
                "MTP speculative decoding is validated only with a hybrid target "
                "model, such as Qwen3.8, and this target is not hybrid. Remove "
                "the MTP speculative config."
            )
        parallel_config = vllm_config.parallel_config
        if (
            getattr(parallel_config, "enable_expert_parallel", False)
            and getattr(parallel_config, "data_parallel_size", 1) > 1
        ):
            raise NotImplementedError(
                "MTP speculative decoding does not support expert parallelism "
                "across data-parallel ranks. An idle rank does not run the draft "
                "graph, so an expert layer of the draft has no collective partner. "
                "Turn off expert parallelism, or set data_parallel_size to 1."
            )

    def _resolve_draft_model_class(self) -> type:
        """Return the registered MTP model class of the draft architecture.

        Returns:
            The draft model class.

        Raises:
            ValueError: If the draft architecture is not a registered MTP model.
        """
        from vllm_neuron.model.registry import get_models

        architecture = self.draft_model_config.architecture
        model_cls = dict(get_models()).get(architecture)
        if model_cls is None:
            raise ValueError(
                f"The MTP draft architecture {architecture!r} is not a registered "
                "Neuron model. Register a model class that implements "
                "vllm_neuron.model.interfaces.MTPDraftModel."
            )
        # A runtime protocol checks attributes, so the class object passes when
        # the class defines every member.
        if not isinstance(model_cls, MTPDraftModel):
            missing = [
                name
                for name in _MTP_DRAFT_MEMBERS
                if getattr(model_cls, name, None) is None
            ]
            raise ValueError(
                f"The registered {architecture} class is not a Neuron MTP model: "
                f"it does not define {', '.join(missing)}. Implement "
                "vllm_neuron.model.interfaces.MTPDraftModel."
            )
        return model_cls

    def share_target_weights(self, target_model: torch.nn.Module) -> None:
        """Point the draft weights shared with the target at the target's.

        vLLM loads the MTP draft from the target checkpoint, so both hold the
        same vocabulary matrices. The draft load already shares them on a
        device. This call shares them after a CPU-compile load, and keeps the
        sharing if the load replaced them.

        Args:
            target_model: The loaded target model.

        Example:
            >>> speculator.share_target_weights(target)  # doctest: +SKIP
        """
        self.model.alias_target_head(target_model)

    def check_target_weights_shared(self, target_model: torch.nn.Module) -> None:
        """Check that each weight shared with the target is the target's.

        Args:
            target_model: The loaded target model.

        Raises:
            RuntimeError: If a shared draft weight is not a target parameter.
                The draft would then read weights that it never loaded.

        Example:
            >>> speculator.check_target_weights_shared(target)  # doctest: +SKIP
        """
        target_parameters = {id(p) for p in target_model.parameters()}
        not_shared = [
            name
            for name in self.model.shared_target_weights
            if id(self.model.get_parameter(name)) not in target_parameters
        ]
        if not_shared:
            raise RuntimeError(
                f"The MTP draft weights {not_shared} are not the target's after "
                "share_target_weights. Check that alias_target_head assigns the "
                "target's parameter objects, and that shared_target_weights "
                f"names the parameters it assigns; got {not_shared}."
            )

    def load(
        self,
        target_model: torch.nn.Module,
        target_num_layers: int,
        target_hidden_size: int,
        target_hidden_pad_groups: int = 1,
    ) -> torch.nn.Module:
        """Build the MTP layer after the target layers and load its weights.

        Args:
            target_model: The loaded target model. The draft takes its
                embedding and LM head before the weight load.
            target_num_layers: Number of target decoder layers. The draft layer
                index continues after them, so the KV-cache names do not
                collide.
            target_hidden_size: Hidden size of the target model.
            target_hidden_pad_groups: Padding layout of the target hidden
                dimension. MTP supports one group only.

        Returns:
            The loaded draft model.

        Raises:
            NotImplementedError: If the hidden layouts differ.

        Example:
            >>> model = speculator.load(  # doctest: +SKIP
            ...     target, target_num_layers=64, target_hidden_size=5120
            ... )
        """
        hidden_size = self.draft_model_config.hf_text_config.hidden_size
        if hidden_size != target_hidden_size:
            raise NotImplementedError(
                "The target and MTP hidden sizes differ. "
                f"Use the same size; got {target_hidden_size} and {hidden_size}."
            )
        if target_hidden_pad_groups != 1:
            raise NotImplementedError(
                "The MTP target hidden layout has multiple groups. "
                f"Use one group; got {target_hidden_pad_groups}."
            )
        # vLLM sets the MTP draft path to the target checkpoint path. Use a
        # separate metric label, so that the draft does not overwrite the
        # target metrics.
        model = self._build_and_load_draft(
            self._model_cls,
            self.draft_model_config.hf_config,
            target_model,
            target_num_layers,
            metric_name=f"{self.draft_model_path}:mtp",
        )
        logger.info(
            "Loaded the %s MTP draft model %s (K=%d, kv_fill_only=%s)",
            self.draft_model_config.architecture,
            self.draft_model_path,
            self.num_spec_tokens,
            self.kv_fill_only,
        )
        return model
