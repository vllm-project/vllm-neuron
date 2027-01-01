# SPDX-License-Identifier: Apache-2.0
"""BlockEncoderCacheManager keeps the scheduler and a whole-block device cache in step. CPU only.

The test drives the manager the way vLLM's scheduler does
(``check_and_update_cache``, ``can_allocate``, ``allocate``,
``free_encoder_input`` after prefill, ``free`` at the end,
``get_freed_mm_hashes`` each step) with random clip lengths, and simulates the
device: an item takes ``ceil(n / 32)`` of the ``num_blocks - 1`` usable blocks,
and its blocks are released only when the scheduler reports the hash as freed.
It checks that the device never overflows, that evictions happen, that no
evicted item is still referenced, that the slot counters match the rows held,
and that everything is free when idle. The stock manager (exact embeddings) is
the control: it overflows the same device.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/indic_transcribe/test/unit -v
"""

import importlib.util
import pathlib
import random
import sys
import types

from vllm.v1.core.encoder_cache_manager import EncoderCacheManager


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_indic_transcribe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

BlockEncoderCacheManager = _local_src.load(
    "encoder_cache_manager"
).BlockEncoderCacheManager

BLOCK = 32


class Req:
    def __init__(self, rid, mm_hash, n):
        self.request_id = rid
        self.mm_features = [types.SimpleNamespace(identifier=mm_hash)]
        self._n = n

    def get_num_encoder_embeds(self, i):
        return self._n


def blocks(n):
    return -(-n // BLOCK)


def simulate(manager_cls, num_blocks, n_requests, seed, max_running=16, reuse_p=0.05):
    rng = random.Random(seed)
    m = (
        manager_cls(cache_size=BLOCK * (num_blocks - 1))
        if manager_cls is EncoderCacheManager
        else manager_cls(cache_size=BLOCK * (num_blocks - 1), block_size=BLOCK)
    )
    device = {}  # mm_hash -> blocks held on the device
    used = 0
    running = []  # [req, prefill_steps_left, decode_steps_left]
    waiting = []
    hashes = []
    evictions = 0
    max_used = 0
    for k in range(n_requests):
        if hashes and rng.random() < reuse_p:
            h, n = rng.choice(hashes)  # same audio again (an encoder cache hit)
        else:
            n = rng.randint(1, 384)  # 1..12 blocks, like 0.1..30.7 s clips
            h = f"h{k}"
            hashes.append((h, n))
        waiting.append(Req(f"r{k}", h, n))
    step = 0
    while waiting or running:
        step += 1
        # Admit new requests (the scheduler allocates right after can_allocate).
        while waiting and len(running) < max_running:
            r = waiting[0]
            if m.check_and_update_cache(r, 0):
                pass
            elif m.can_allocate(
                r, 0, encoder_compute_budget=10_000, num_embeds_to_schedule=0
            ):
                m.allocate(r, 0)
            else:
                break
            waiting.pop(0)
            running.append([r, rng.randint(1, 2), rng.randint(1, 40)])
        # Worker: free what the scheduler evicted, then encode new items.
        for h in m.get_freed_mm_hashes():
            assert h in device, h
            used -= device.pop(h)
            evictions += 1
        for r, p, _ in running:
            if p == 0:
                continue  # prefill done: the encoder output is in the KV cache now
            h = r.mm_features[0].identifier
            # A request in prefill still reads its encoder output: it must be referenced
            # (so it cannot be evicted) and still be on the device.
            assert h in m.cached and r.request_id in m.cached[h], (
                "prefilling request lost its entry"
            )
            if h not in device:
                device[h] = blocks(r._n)
                used += device[h]
        max_used = max(max_used, used)
        # Steps advance; prefill finished -> encoder input freed; done -> request freed.
        nxt = []
        for item in running:
            r, p, d = item
            if p > 0:
                item[1] -= 1
                if item[1] == 0:
                    m.free_encoder_input(r, 0)
                nxt.append(item)
            elif d > 1:
                item[2] -= 1
                nxt.append(item)
            else:
                m.free(r)
        running = nxt
        # Counters: free = budget - rows held; freeable = free + rows of unreferenced entries.
        rows = {h: blocks(n) * BLOCK for h, n in hashes}
        if manager_cls is BlockEncoderCacheManager:
            held = sum(rows[h] for h in m.cached)
            assert m.num_free_slots == m.cache_size - held
            assert m.num_freeable_slots == m.num_free_slots + sum(m.freeable.values())
            assert set(m.freeable) <= set(m.cached) and all(
                not m.cached[h] for h in m.freeable
            )
    assert not any(m.cached[h] for h in m.cached), "references left when idle"
    if manager_cls is BlockEncoderCacheManager:
        assert m.num_freeable_slots == m.cache_size, "not all freeable when idle"
    return {
        "evictions": evictions,
        "max_used": max_used,
        "overflow": max_used > num_blocks - 1,
        "device_items": len(device),
        "steps": step,
    }


def test_block_manager_random():
    for seed in range(20):
        for nb in (40, 64, 1024):
            r = simulate(BlockEncoderCacheManager, nb, 2400, seed)
            assert not r["overflow"], r
            assert r["evictions"] > 0, r


def test_stock_manager_overflows():
    # Control: the stock manager (exact embeddings) overflows the whole-block device.
    r = simulate(EncoderCacheManager, 64, 2400, 0)
    assert r["overflow"], r
