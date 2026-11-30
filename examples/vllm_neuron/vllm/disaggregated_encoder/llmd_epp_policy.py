# SPDX-License-Identifier: Apache-2.0
"""A placement policy that lets llm-d's Endpoint Picker (EPP) place every call.

Every VE, PD, P and D call goes to the gateway named "epp" (Envoy in front of
the EPP, see llmd_gateway.py), tagged with its profile: encode for a VE call,
decode for a PD or D call, prefill for the P call of the 3-way shape. The
Router never learns which engine served a call, and needs not: the VE's answer
carries its own EC locator, and P's answer carries the KV handoff for D.

Encode calls: the request's items in prompt order, split into one contiguous
chunk per VE (fewer when the request has fewer items than there are VEs), with
sizes that differ by at most one item. Each chunk carries a VE id as its
placement hint, which the EPP weighs above load and below a cache hit
(llmd_gateway.py). Chunk k hints VE (r + k) mod n, where r advances by one per
request. So a request with as many items as VEs keeps one chunk on each VE, as
with rendezvous hashing: both VE queues then hold the same requests in the same
order, and the chunks of a request finish together. A request with fewer chunks
than VEs leaves a different VE out each time, so no VE idles while another
queues. The EPP still moves a chunk to the VE that holds most of its items, and
places a lone chunk (a one-item request) by load and cache. Each VE call stays
a batch.

epd_common.py starts the gateway and passes both flags for
EPDTopology.build(placement="epp")::

    python3 examples/vllm_neuron/vllm/disaggregated_encoder/server.py ... \\
        --placement-gateway epp=http://127.0.0.1:18900 \\
        --placement-policy \\
        examples.vllm_neuron.vllm.disaggregated_encoder.llmd_epp_policy:EppPolicy

If the gateway or the EPP fails, the call fails with an HTTP error; nothing
falls back to the reference policy.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

from vllm_neuron.vllm.disaggregated_encoder.placement import (
    PlacementContext,
    PlacementItem,
    Target,
)

# The --placement-gateway name this policy sends its calls through.
GATEWAY = "epp"

_DECODE = Target.via(GATEWAY, "decode")
_PREFILL = Target.via(GATEWAY, "prefill")


class EppPolicy:
    """Send every call through the EPP gateway, one encode call per VE-sized chunk."""

    def __init__(self) -> None:
        # r, the VE that the next request's first chunk hints. The Router calls
        # place_encode on its event loop, so no lock is needed.
        self._first_ve = itertools.count()

    def place_encode(
        self, items: Sequence[PlacementItem], ctx: PlacementContext
    ) -> dict[Target, list[str]]:
        hashes = [item.mm_hash for item in items]
        num_ves = len(ctx.ve_ids)
        chunks = min(len(hashes), num_ves)
        if chunks <= 1:
            # One chunk: nothing to spread, so the EPP places it by load.
            return {Target.via(GATEWAY, "encode"): hashes}
        # The first `extra` chunks take one more item.
        size, extra = divmod(len(hashes), chunks)
        first = next(self._first_ve)
        placement: dict[Target, list[str]] = {}
        start = 0
        for k in range(chunks):
            end = start + size + (k < extra)
            ve = ctx.ve_ids[(first + k) % num_ves]
            placement[Target.via(GATEWAY, "encode", hint=ve)] = hashes[start:end]
            start = end
        return placement

    def select_pd(self, ctx: PlacementContext) -> Target:
        return _DECODE

    def select_prefill(self, ctx: PlacementContext) -> Target | None:
        # The 3-way shape: the EPP's prefill profile picks the P.
        return _PREFILL if ctx.p_ids else None
