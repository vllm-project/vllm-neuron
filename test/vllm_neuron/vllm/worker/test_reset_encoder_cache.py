# SPDX-License-Identifier: Apache-2.0
"""The Neuron worker resets its encoder cache when a pause clears the caches.

vLLM's EngineCore ends ``pause_generation(clear_cache=True)`` with
``collective_rpc("reset_encoder_cache")`` on every worker. Without the method
the pause failed for every model, so a weight refresh could not start.

CPU only; no Neuron device.
"""

from types import SimpleNamespace

from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


def _worker(encoder_cache):
    worker = NeuronWorker.__new__(NeuronWorker)
    worker.model_runner = SimpleNamespace(encoder_cache=encoder_cache)
    return worker


def test_a_worker_without_an_encoder_cache_has_nothing_to_reset():
    _worker(None).reset_encoder_cache()


def test_the_reset_frees_every_cached_encoder_output():
    cache = EncoderCacheBlocks(num_blocks=5, block_size=4, fat_dim=8)
    free = cache.num_free_blocks
    cache.allocate("image-a", [4, 4])
    cache.mark_written("image-a")
    assert cache.contains("image-a")
    assert cache.num_free_blocks == free - 2

    _worker(cache).reset_encoder_cache()

    assert not cache.contains("image-a")
    assert cache.num_free_blocks == free
