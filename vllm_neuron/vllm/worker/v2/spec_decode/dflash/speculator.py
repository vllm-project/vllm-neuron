# SPDX-License-Identifier: Apache-2.0
"""DFlash speculator for the V2 Neuron model runner.

Own the draft model of DFlash speculative decoding: build and load it, choose
the target layers whose hidden states it reads, point its embedding and LM
head at the target's, describe and bind its KV cache, and build its draft
graph. The draft model is the Neuron ``DFlashQwen3ForCausalLM``
implementation, the same model the V1 runner serves.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import torch

from vllm_neuron import envs
from vllm_neuron.metrics import MODEL_LOAD_SIZE, MODEL_LOAD_TIME
from vllm_neuron.model.neuron_config import NeuronConfig, OnDeviceSamplingConfig
from vllm_neuron.vllm.spec_decode.dflash import (
    dflash_aux_hidden_state_layers,
    dflash_checkpoint_block_size,
    validate_dflash_config,
)

from ..speculator import NeuronSpeculator
from .draft_adapter import NeuronDFlashDraftAdapter

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)


class NeuronDFlashSpeculator(NeuronSpeculator):
    """Build, load, and bind the DFlash draft model of the V2 runner.

    Args:
        vllm_config: Engine configuration with a DFlash ``speculative_config``.
        device: Device of the draft weights and graph.
        num_spec_tokens: Draft positions ``K`` per row. Must equal the
            checkpoint's ``block_size - 1``.

    Attributes:
        kv_fill_only: Always ``False``: the DFlash draft graph has no
            KV-fill-only mode.
        model: The loaded draft model, or ``None`` before :meth:`load`.
        layer_names: Attention layer names of the draft model.

    Raises:
        AssertionError: If one step verifies more than 256 tokens.
        ValueError: If ``num_spec_tokens`` does not match the checkpoint.
    """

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
        self.kv_fill_only = False
        hf_config = self.draft_model_config.hf_config
        validate_dflash_config(
            num_spec_tokens, vllm_config.scheduler_config.max_num_seqs, hf_config
        )
        self.block_len = dflash_checkpoint_block_size(hf_config)
        self.model: Any = None
        self.layer_names: list[str] = []

    def aux_hidden_state_layers(self, target_model: torch.nn.Module) -> tuple[int, ...]:
        """Return the target layers whose input hidden states feed the draft.

        See :func:`vllm_neuron.vllm.spec_decode.dflash.dflash_aux_hidden_state_layers`.

        Args:
            target_model: The loaded target model. Not read: the layers
                follow from the checkpoint and the target layer count.
        """
        del target_model
        return dflash_aux_hidden_state_layers(
            self.draft_model_config.hf_config,
            self.vllm_config.model_config.hf_text_config.num_hidden_layers,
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
        KV-cache layer names do not collide with the target's. The checkpoint
        has no embedding or LM head; :meth:`share_target_weights` supplies them.

        Args:
            target_model: The loaded target model. The DFlash draft takes its
                weights after the load, in :meth:`share_target_weights`.
            target_num_layers: Number of target decoder layers.
            target_hidden_size: The target's (possibly padded) hidden size.
            target_hidden_pad_groups: Padding layout of the target hidden
                dimension. Only the tail-padded layout (1) is supported.

        Returns:
            The loaded draft model.

        Raises:
            NotImplementedError: If the target deinterleaves its padded hidden
                dimension.
            ValueError: If the draft architecture is not in the registry.
        """
        from vllm_neuron.model.registry import get_models

        del target_model
        if target_hidden_pad_groups != 1:
            raise NotImplementedError(
                f"The target deinterleaves its padded hidden dim into "
                f"{target_hidden_pad_groups} groups, which the DFlash draft does "
                f"not follow. Serve this target without DFlash speculation."
            )
        arch = self.draft_model_config.architecture
        models = dict(get_models())
        if arch not in models:
            raise ValueError(
                f"DFlash draft architecture {arch!r} is not in the vLLM Neuron "
                f"model registry. Supported architectures: {sorted(models)}"
            )
        hf_config = self.draft_model_config.hf_config
        if getattr(hf_config, "unpadded_hidden_size", None) is None:
            hf_config.unpadded_hidden_size = hf_config.hidden_size
        if target_hidden_size != hf_config.hidden_size:
            hf_config.hidden_size = target_hidden_size
        # Drafts are greedy, independent of the request sampling parameters.
        neuron_config = NeuronConfig(
            on_device_sampling_config=OnDeviceSamplingConfig(all_greedy=True)
        )
        with torch.device("meta"):
            model = models[arch].from_configs(
                config=hf_config,
                start_layer_idx=target_num_layers,
                neuron_config=neuron_config,
            )
        model.num_speculative_tokens = self.num_spec_tokens

        load_start = time.perf_counter()
        if envs.VLLM_NEURON_CPU_COMPILE:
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
            MODEL_LOAD_TIME.labels(model_name=self.draft_model_path).set(
                load_end - load_start
            )
            MODEL_LOAD_SIZE.labels(model_name=self.draft_model_path).set(
                sum(p.nbytes for p in model.parameters())
            )
        self._weight_load_intervals = [(load_start, load_end)]
        logger.info(
            "Loaded the %s draft model %s (K=%d)",
            arch,
            self.draft_model_path,
            self.num_spec_tokens,
        )
        self.model = model
        self.layer_names = [layer.name for layer in model.get_kv_spec().layers]
        return model

    def share_target_weights(self, target_model: torch.nn.Module) -> None:
        """Point the draft embedding and LM head at the target's weights.

        Args:
            target_model: The loaded target model.
        """
        self.model.alias_target_head(target_model)

    def build_adapter(self) -> NeuronDFlashDraftAdapter:
        """Return a new, uncompiled draft-graph adapter."""
        return NeuronDFlashDraftAdapter(self.model)

    def decode_window_positions(self) -> int:
        """Return ``K + 1 + block_size``.

        A row emits up to ``K + 1`` tokens, and the query block of
        ``block_size`` tokens starts after them.
        """
        return self.num_spec_tokens + 1 + self.block_len

    def draft_bucket_name(self, padded_num_tokens: int) -> str:
        """Return ``dflash_block{block_size}``, the V1 DFlash draft name.

        Args:
            padded_num_tokens: Token count of the target graph of the step.
                Not read: every DFlash draft graph shares one name.
        """
        del padded_num_tokens
        return f"dflash_block{self.block_len}"
