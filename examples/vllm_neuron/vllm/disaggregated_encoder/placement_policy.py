# SPDX-License-Identifier: Apache-2.0
"""An example placement policy for the EPD Router's --placement-policy flag.

The Router's default is ReferencePlacementPolicy in
vllm_neuron/vllm/disaggregated_encoder/placement.py: rendezvous hashing for
VEs, round-robin for PDs. This toy policy shows the contract with different
choices, and the EPD tutorial and the flag tests use it:

    python3 examples/vllm_neuron/vllm/disaggregated_encoder/server.py ... \\
        --placement-policy \\
        examples.vllm_neuron.vllm.disaggregated_encoder.placement_policy:OneEncoderPolicy
"""

from __future__ import annotations

from collections.abc import Sequence

from vllm_neuron.vllm.disaggregated_encoder.placement import (
    PlacementContext,
    PlacementItem,
    Target,
)
from vllm_neuron.vllm.disaggregated_encoder.routing import hrw_pick


class OneEncoderPolicy:
    """Every item on the first VE; the PD by hashing the request's first item.

    Requests that open with the same image or video reach the same PD. A
    text-only request hashes its request id instead.
    """

    def place_encode(
        self, items: Sequence[PlacementItem], ctx: PlacementContext
    ) -> dict[Target, list[str]]:
        return {Target(ctx.ve_ids[0]): [item.mm_hash for item in items]}

    def select_pd(self, ctx: PlacementContext) -> Target:
        key = ctx.mm_hashes[0] if ctx.mm_hashes else ctx.request_id
        return Target(hrw_pick(key, ctx.pd_ids))

    def select_prefill(self, ctx: PlacementContext) -> Target | None:
        return None
