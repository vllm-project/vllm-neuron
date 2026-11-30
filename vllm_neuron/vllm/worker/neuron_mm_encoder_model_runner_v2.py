# SPDX-License-Identifier: Apache-2.0
"""Model runner of an EPD encoder-only pool on the V2 Neuron runner.

An encoder-only pool (VE, ``--mm-encoder-only``) encodes the multimodal items
into its on-device encoder cache. As an EC producer it advertises where each
embedding lives, so that the language-only pool pulls it over NIXL. It runs no
language model: no KV cache, sampler, or prefill and decode graphs. Mirrors
upstream ``MMEncoderModelRunner``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.outputs import ModelRunnerOutput, make_empty_encoder_model_runner_output
from vllm.v1.utils import record_function_or_nullcontext

from .neuron_model_runner import VeEncoderProducerAsyncOutput
from .neuron_model_runner_v2 import NeuronModelRunnerV2

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig


class NeuronMMEncoderModelRunnerV2(NeuronModelRunnerV2):
    """Encoder-only variant of the V2 Neuron model runner.

    Each step encodes the scheduled items and returns a token-less output. The
    scheduler gives every request ``max_tokens=1``, so that output finishes it.

    Args:
        vllm_config: The vLLM configuration of an encoder-only pool.
        device: The Neuron device of this rank.

    Raises:
        ValueError: If the configuration has no encoder section, or if a
            language-model data-parallel collective is active.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        if self._mm_cache is None:
            raise ValueError(
                "An encoder-only pool needs additional_config.encoder_neuron_config."
            )
        if self._dp_collectives_active():
            raise ValueError(
                "An encoder-only pool runs no language model, so it does not "
                "support language-model data parallelism."
            )

    def get_kv_cache_spec(self) -> dict[str, Any]:
        """Return no KV cache layers: an encoder-only pool has no attention."""
        return {}

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig
    ) -> dict[str, list[torch.Tensor]]:
        """Record the empty KV cache configuration. Allocate nothing."""
        self._kv_cache_config = kv_cache_config
        return {}

    def execute_model(
        self, scheduler_output: SchedulerOutput, kv_caches: Any = None
    ) -> ModelRunnerOutput | VeEncoderProducerAsyncOutput:
        """Encode this step's items and return the token-less output.

        Forked from the encode-finish branch of
        ``NeuronModelRunner.execute_model``. An EC producer attaches the
        locator of each resident item, and the embeddings must be in HBM
        before the router acknowledges the request. The synchronous path
        drains the device queue here. With async scheduling the drain runs in
        ``get_output``, so the next request's host work overlaps this
        request's encoder graph.

        Args:
            scheduler_output: The scheduler output of this step.
            kv_caches: Unused.

        Returns:
            The token-less ``ModelRunnerOutput``, or an async output that
            drains the device queue before it returns it.
        """
        cache = self._mm_cache
        for req_id in scheduler_output.finished_req_ids:
            cache.remove_request(req_id)
        cache.free_encoder_cache(
            getattr(scheduler_output, "free_encoder_mm_hashes", None)
        )
        for new_req in scheduler_output.scheduled_new_reqs:
            cache.add_request(new_req.req_id, getattr(new_req, "mm_features", None))

        output = make_empty_encoder_model_runner_output(scheduler_output)
        if scheduler_output.total_num_scheduled_tokens == 0:
            return output
        if getattr(scheduler_output, "scheduled_encoder_inputs", None):
            with record_function_or_nullcontext(
                "neuron_model_runner: execute_mm_encoder"
            ):
                self._encoder_runner.execute_mm_encoder(scheduler_output)

        ec = self._ec_connector
        if ec is None or not ec.is_producer:
            return output
        # Attach the locator now, on the submit thread, so it reflects this
        # step's cache state. It reads host-side block metadata only.
        ec.attach_locator(output, scheduler_output, cache.blocks, cache.mm_features)
        if self.use_async_scheduling:
            return VeEncoderProducerAsyncOutput(output, self)
        # Read one element of the embedding buffer and of the tag tensor. The
        # reads queue after the encoder graph, so both writes are in HBM before
        # the consumer can pull them.
        _ = cache.blocks.buffer[0, 0, 0].detach().to("cpu")
        _ = cache.blocks.mm_hash_tags[0].detach().to("cpu")
        return output

    def sample_tokens(
        self, grammar_output: GrammarOutput | None = None
    ) -> ModelRunnerOutput:
        """Not used: ``execute_model`` returns the output of every step.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError(
            "An encoder-only pool returns its output from execute_model."
        )
