# SPDX-License-Identifier: Apache-2.0

"""EPD Router orchestration: preprocess once → place each item with the placement policy → dispatch to VE → drive PD."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any

import httpx
from pydantic import ValidationError
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
    DeltaMessage,
    UsageInfo,
)
from vllm.entrypoints.serve.engine.protocol import ErrorInfo, ErrorResponse
from vllm_neuron.vllm.disaggregated_encoder.mm_serde_compat import (
    import_mm_serde,
)
from vllm_neuron.vllm.disaggregated_encoder import shm_transport
from vllm_neuron.vllm.disaggregated_encoder.codec import (
    Detokenizer,
    align_placeholders_to_tokens,
)
from vllm_neuron.vllm.disaggregated_encoder.protocol import (
    EncodeResult,
    PreprocessedItem,
    PreprocessedRequest,
    VeReady,
)
from vllm_neuron.vllm.disaggregated_encoder.router_metrics import (
    SERIAL_PHASE_KEYS,
    SPLIT_SERIAL_PHASE_KEYS,
    TOTAL_KEY,
    RecordWriter,
    RouterPhaseRecorder,
)
from vllm_neuron.vllm.disaggregated_encoder.placement import (
    Destination,
    EncodeCall,
    PlacementError,
    Placer,
)
from vllm_neuron.utils.mm_utils import get_epd_kwargs

mm_serde = import_mm_serde()


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from transformers import PretrainedConfig
    from vllm.renderers.base import BaseRenderer
    from vllm_neuron.vllm.disaggregated_encoder.placement import PlacementPolicy
    from vllm_neuron.vllm.disaggregated_encoder.routing import (
        PdRegistry,
        VeRegistry,
    )

logger = logging.getLogger(__name__)

# The P request merges these keys into its kv_transfer_params. P then keeps the
# KV for D and returns the D handoff params.
P_KV_TRANSFER_PARAMS: dict[str, Any] = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "remote_engine_id": None,
    "remote_block_ids": None,
    "remote_host": None,
    "remote_port": None,
}


async def _sse_data_frames(chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """Yield each SSE frame payload, buffering across chunks to the \\n\\n boundary
    (httpx does not guarantee one chunk per frame)."""
    buf = ""
    async for chunk in chunks:
        buf += chunk.decode("utf-8")
        while "\n\n" in buf:
            frame, buf = buf.split("\n\n", 1)
            if frame.startswith("data: "):
                yield frame[len("data: ") :]


def split_encode_posts(calls: Sequence[EncodeCall]) -> list[EncodeCall]:
    """Split the encode calls of one request into its /encode POSTs.

    A VE request with several video shards can return without the EC locator of
    one shard. Such a request needs one encoder step for each shard. One video
    item (a shard, or a video that the processor did not split) fills at most
    one vision bucket, which is one encoder step. So each video item goes in its
    own POST, to the destination of its call (a VE, or the gateway). The other
    items of a call share one POST, as before.

    Args:
        calls: The encode calls of one request, from the placement policy.

    Returns:
        One EncodeCall for each POST. Its call_id keeps the VE request ids
        unique: the call's own id for the POST of the non-video items, plus
        ``/v{k}`` for video item ``k`` of that call.

    Example:
        >>> split_encode_posts([EncodeCall(ve0, [image_a, video_b, video_c], "ve-0")])  # doctest: +SKIP
        [EncodeCall(ve0, [image_a], 've-0'), EncodeCall(ve0, [video_b], 've-0/v0'),
         EncodeCall(ve0, [video_c], 've-0/v1')]
    """
    posts: list[EncodeCall] = []
    for call in calls:
        others = [item for item in call.items if item.modality != "video"]
        if others:
            posts.append(EncodeCall(call.destination, others, call.call_id))
        videos = [item for item in call.items if item.modality == "video"]
        posts.extend(
            EncodeCall(call.destination, [item], f"{call.call_id}/v{k}")
            for k, item in enumerate(videos)
        )
    return posts


def error_payload(
    message: str, err_type: str, request_id: str, *, code: int
) -> dict[str, Any]:
    """Build the router's error envelope: a vLLM ErrorInfo (code = HTTP status)
    plus a router-level request_id so clients can correlate the failure."""
    envelope = ErrorResponse(
        error=ErrorInfo(message=message, type=err_type, code=code)
    ).model_dump()
    envelope["request_id"] = request_id
    return envelope


class UnsupportedRequestError(ValueError):
    """A client request that the 3-way shape cannot serve.

    The Router writes the message, so the client gets it with a 400 status.
    """


def classify_error(exc: BaseException) -> tuple[int, str, str]:
    """Map a router/upstream exception to (http_code, err_type, message)."""
    if isinstance(exc, PlacementError):
        return 500, "placement_error", "placement policy failed"
    if isinstance(exc, httpx.HTTPError):
        return 502, "upstream_error", "upstream request failed"
    if isinstance(exc, UnsupportedRequestError):
        return 400, "invalid_request_error", str(exc)
    if isinstance(exc, (ValidationError, ValueError)):
        return 400, "invalid_request_error", "bad request"
    return 500, "internal_error", "internal error"


def build_pd_request(
    pre: PreprocessedRequest,
    ready: Mapping[str, VeReady],
    sampling: Mapping[str, Any],
    hf_config: "PretrainedConfig",
    *,
    request_id: str | None = None,
    stream: bool = False,
    stream_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Router→PD GenerateRequest body for /inference/v1/generate.

    Args:
        pre: The preprocessed request (token ids + items).
        ready: Map of mm_hash to VeReady (the VE locators to pull from).
        sampling: SamplingParams dict (max_tokens, temperature, ...).
        hf_config: Model config used to slim each item's mm kwargs to the
            LM-relevant subset (see get_epd_kwargs).
        request_id: Optional request_id to propagate through PD.

    Returns:
        A GenerateRequest-shaped dict.

    Notes:
        features.kwargs_data ships only the LM-relevant mm kwargs; encoder-only
        tensors (e.g. pixel_values) are pulled over NIXL by PD.
    """
    mm_hashes: dict[str, list[str]] = {}
    placeholders: dict[str, list[dict[str, int]]] = {}
    kwargs_encoded: dict[str, list[str]] = {}
    all_hashes: list[str] = []
    for it in pre.items:
        m = it.modality
        mm_hashes.setdefault(m, []).append(it.mm_hash)
        placeholders.setdefault(m, []).append(
            {"offset": it.offset, "length": it.length}
        )
        item = get_epd_kwargs(hf_config, it.mm_kwargs_item)
        kwargs_encoded.setdefault(m, []).append(mm_serde.encode_mm_kwargs_item(item))
        all_hashes.append(it.mm_hash)

    body: dict[str, Any] = {
        "token_ids": list(pre.prompt_token_ids),
        "features": {
            "mm_hashes": mm_hashes,
            "mm_placeholders": placeholders,
            "kwargs_data": kwargs_encoded,
        },
        "sampling_params": {
            **sampling,
            "extra_args": {
                **(sampling.get("extra_args") or {}),
                "kv_transfer_params": {
                    "ec_locator": {h: ready[h].locator for h in all_hashes},
                },
            },
        },
    }
    if stream:
        body["stream"] = True
        body["stream_options"] = dict(stream_options or {"include_usage": True})
    if request_id is not None:
        body["request_id"] = request_id
    return body


def build_p_request(body: Mapping[str, Any]) -> dict[str, Any]:
    """Build the P body of the 3-way shape from a PD body.

    P runs the prefill and samples one token. P then keeps the KV for D and
    returns the D handoff params. The body gets ``max_tokens=1``,
    ``min_tokens=0``, and no stream. The keys of
    P_KV_TRANSFER_PARAMS go into ``sampling_params.extra_args.
    kv_transfer_params``, next to the ec_locator.

    The top-level ``kv_transfer_params`` field is not used: vLLM serving puts
    it in place of the extra_args copy, and the ec_locator is then lost.

    Args:
        body: A body from build_pd_request.

    Returns:
        A new dict. body does not change.

    Example:
        >>> build_p_request(pd_body)["sampling_params"]["max_tokens"]  # doctest: +SKIP
        1
    """
    # Copy only the levels that change. The other values stay shared with body.
    p_body = dict(body)
    p_body.pop("stream", None)
    p_body.pop("stream_options", None)
    sampling = p_body["sampling_params"] = dict(p_body["sampling_params"])
    sampling["max_tokens"] = 1
    sampling["min_tokens"] = 0
    extra_args = sampling["extra_args"] = dict(sampling.get("extra_args") or {})
    extra_args["kv_transfer_params"] = {
        **(extra_args.get("kv_transfer_params") or {}),
        **P_KV_TRANSFER_PARAMS,
    }
    return p_body


def build_d_request(
    body: Mapping[str, Any], kv_transfer_params: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the D body of the 3-way shape from a PD body and the P handoff.

    D gets the same token ids and features (the LM-only kwargs, for M-RoPE),
    the client sampling and the client stream flags. Its
    ``sampling_params.extra_args.kv_transfer_params`` is the handoff that P
    returned. D gets no ec_locator.

    Args:
        body: A body from build_pd_request.
        kv_transfer_params: The kv_transfer_params of the P response.

    Returns:
        A new dict. body does not change.
    """
    # Copy only the levels that change. The other values stay shared with body.
    d_body = dict(body)
    kv_params = dict(kv_transfer_params)
    kv_params.pop("ec_locator", None)
    sampling = d_body["sampling_params"] = dict(d_body["sampling_params"])
    extra_args = sampling["extra_args"] = dict(sampling.get("extra_args") or {})
    extra_args["kv_transfer_params"] = kv_params
    return d_body


def to_chat_logprobs(logprobs: dict[str, Any]) -> dict[str, Any]:
    """Map ``/inference/v1/generate`` logprobs to the OpenAI chat-completion shape.

    The generate protocol carries integer token ids and no token text. The chat shape
    names each candidate by a ``token_id:N`` placeholder string, the form
    ``return_tokens_as_token_ids`` produces.
    """

    def _entry(candidate: dict[str, Any]) -> dict[str, Any]:
        return {
            "token": f"token_id:{candidate['token_id']}",
            "logprob": candidate["logprob"],
            "bytes": None,
        }

    return {
        "content": [
            {
                **_entry(position),
                "top_logprobs": [
                    _entry(candidate) for candidate in position["top_logprobs"]
                ],
            }
            for position in logprobs["content"]
        ]
    }


class _DecodeSlot:
    """One request's claim on the Router's decode gate (decode_slots).

    acquire waits for a free slot and records the wait as decode_wait_ms.
    release is idempotent, so a request releases its slot as soon as the PD
    finishes, and again, harmlessly, in its finally block. Without a gate (and
    always in the 3-way shape) both do nothing.
    """

    __slots__ = ("_gate", "_held")

    def __init__(self, gate: asyncio.Semaphore | None) -> None:
        self._gate = gate
        self._held = False

    async def acquire(self, recorder: RouterPhaseRecorder) -> None:
        if self._gate is None:
            return
        t0 = time.perf_counter()
        await self._gate.acquire()
        self._held = True
        recorder.set("decode_wait_ms", (time.perf_counter() - t0) * 1000.0)

    def release(self) -> None:
        if self._held:
            self._held = False
            self._gate.release()


def _descriptors(items: "Sequence[PreprocessedItem]") -> list[str]:
    """Return the pixel descriptors of items. Items without one are skipped."""
    return [it.pixel_descriptor for it in items if it.pixel_descriptor is not None]


class Router:
    """Full EPD orchestration: preprocess → route → dispatch → wait → drive PD.

    The Router drives the 2-way shape (VE + PD), or the 3-way shape (VE + P +
    D) when it gets p_registry. In the 3-way shape, pd_registry holds the D
    engines: the engines that generate the client output.

    Args:
        renderer: A vLLM renderer from build_renderer.
        ve_registry: The static set of Vision Encoders.
        pd_registry: The static set of Prefill/Decode servers (round-robin), or
            the D engines of the 3-way shape.
        post_encode: Async callable (base_url, [PreprocessedItem], request_id) ->
            dict that POSTs a batched multi-image GenerateRequest to a VE and
            returns the decoded JSON (ec_locator carries one locator per mm_hash).
        post_generate: Async callable (base_url, body) -> dict that POSTs the full
            request body to a PD and returns the decoded GenerateResponse.
        post_generate_stream: Async-iterator callable (base_url, body) yielding raw
            SSE bytes from PD when body["stream"] is True.

            For a call through a gateway (a logical target), each of the three
            also gets the keywords headers= (extra request headers) and
            model= (the model name the body must carry). A direct engine call
            gets neither, so callables that predate gateways keep working.
        preproc_pool: Separate-process preprocessing pool (worker count via
            VLLM_NEURON_EPD_PREPROC_WORKERS).
        record_writer: Optional RecordWriter for the per-request phase records.
            None measures the phases and writes nothing.
        placement_policy: Chooses the VE for each distinct item and the PD for
            each request (see placement.py). None builds the reference policy:
            HRW over the VE ids, round-robin over the PD ids.
        p_registry: The P engines of the 3-way shape (kv_producer, ec_consumer,
            round-robin). None selects the 2-way shape. post_generate sends the
            P request too.
        gateways: Gateway name to base URL, for a policy's logical targets
            (Target.via; see placement.py). None: only engine ids resolve.
        gateway_model: The model name a gateway call carries in its body
            (the EPP rejects a body without one).
        decode_slots: Hold a PD call while this many are in flight, and send
            it when one finishes. Set it to the decode slots of the pool
            (engines times max_num_seqs), so that a gateway that picks the
            least loaded engine always finds a free one, and a request waits
            for the first engine to free a slot, not for an engine picked
            among full ones. None sends every call at once, as before. The
            2-way shape only: in the 3-way shape the wait would come after P,
            and P keeps a request's KV cache only for its kv_lease_duration
            (30 s by default) unless a D renews it.

    Raises:
        ValueError: If decode_slots is given with a P pool (p_registry).

    Staged items: the preprocessing pool stages the pixels of each item in its
    own shm slot. Each slot must get exactly one read, or the shm ring stops
    freeing (see shm_transport). The Router sends each descriptor to a VE. On
    each path where no VE reads a descriptor, the Router reads and drops it: a
    failure or a cancel before the POST, a failed POST, and a duplicate item
    that the Router does not send to a VE.
    """

    def __init__(
        self,
        renderer: "BaseRenderer",
        ve_registry: "VeRegistry",
        pd_registry: "PdRegistry",
        post_encode: "Callable[[str, Sequence[PreprocessedItem], str], Awaitable[dict[str, Any]]]",
        post_generate: "Callable[[str, Mapping[str, Any]], Awaitable[dict[str, Any]]]",
        post_generate_stream: "Callable[[str, Mapping[str, Any]], AsyncIterator[bytes]]",
        preproc_pool: Any,
        record_writer: RecordWriter | None = None,
        placement_policy: "PlacementPolicy | None" = None,
        p_registry: "PdRegistry | None" = None,
        gateways: "Mapping[str, str] | None" = None,
        gateway_model: str | None = None,
        decode_slots: int | None = None,
    ):
        if decode_slots and p_registry is not None:
            raise ValueError(
                "decode_slots is for the 2-way shape. In the 3-way shape the "
                "wait would come after P, and P keeps a request's KV cache only "
                "for its kv_lease_duration unless a D renews it."
            )
        self._p_registry = p_registry
        # The serial terms and the first-token term of the record: PD in 2-way,
        # D in 3-way.
        if p_registry is None:
            self._serial_keys = SERIAL_PHASE_KEYS
            self._first_token_key = "pd_first_token_ms"
        else:
            self._serial_keys = SPLIT_SERIAL_PHASE_KEYS
            self._first_token_key = "d_first_token_ms"
        self._renderer = renderer
        self._ve_registry = ve_registry
        self._pd_registry = pd_registry
        self._post_encode = post_encode
        self._post_generate = post_generate
        self._post_generate_stream = post_generate_stream
        self._preproc_pool = preproc_pool
        self._record_writer = record_writer
        self._decode_gate = asyncio.Semaphore(decode_slots) if decode_slots else None
        self._placer = Placer(
            placement_policy,
            ve_registry,
            pd_registry,
            p_registry=p_registry,
            gateways=gateways,
            model=gateway_model,
        )

    def _new_recorder(
        self, *, stream: bool, request_id: str = ""
    ) -> RouterPhaseRecorder:
        """Build a phase recorder bound to this Router's record writer and shape."""
        return RouterPhaseRecorder(
            request_id,
            stream=stream,
            writer=self._record_writer,
            serial_keys=self._serial_keys,
        )

    async def encode_request(
        self,
        messages: "Sequence[Mapping[str, Any]]",
        *,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        request_id: str = "",
        debug_prompt_token_ids: "Sequence[int] | None" = None,
        recorder: RouterPhaseRecorder | None = None,
    ) -> EncodeResult:
        """Preprocess a request, route each media item to a VE, and await ready acks.

        Args:
            messages: OpenAI chat messages for one conversation.
            chat_template_kwargs: Extra chat-template kwargs.
            request_id: Router-level request id. Propagated to each VE POST as
                "{request_id}/enc/{call}", where call is the VE id (or
                "gateway/encode/<n>" for a gateway call), plus "/v{k}" for video
                item k of that call (split_encode_posts), so VE-side logs
                correlate back to the originating Router request.
            recorder: Where to store the preprocess, route and VE terms. A
                direct caller may omit it; the record is then not emitted.
            debug_prompt_token_ids: Validation-only override. When provided, the
                media items (and their placeholders) are still extracted from
                messages via the renderer -- so encode fires exactly as in
                production -- but the prompt token ids driven to PD are replaced
                with these. Used by logit-validation teacher forcing, where the
                caller supplies a grown [rendered prompt][forced suffix]
                sequence whose prefix matches the rendered prompt.

        Returns:
            An EncodeResult with the preprocessed request and the per-item VE ready acks.
            Text-only requests return an empty ready map.

        Batching: the placement policy maps each distinct mm_hash to a call (a VE, or the
        gateway). The images of one call share one /encode POST, and each video shard
        gets its own POST (see split_encode_posts). The VE returns one EC locator per
        mm_hash in the POST.
        """
        recorder = recorder or self._new_recorder(stream=False)
        t_preproc = time.perf_counter()
        pre = await self._preproc_pool.render(
            messages, chat_template_kwargs=chat_template_kwargs
        )
        await_ms = (time.perf_counter() - t_preproc) * 1000.0
        # The caller cannot see when a worker starts, so the worker reports its
        # own work; the remainder of the observed span is the wait plus IPC.
        timing = pre.preproc_timing or {}
        render_ms = timing.get("render_ms")
        stage_ms = timing.get("stage_ms")
        recorder.set("preproc_render_ms", render_ms)
        recorder.set("preproc_stage_ms", stage_ms)
        recorder.set(
            "preproc_wait_ms",
            None
            if render_ms is None or stage_ms is None
            else await_ms - render_ms - stage_ms,
        )
        # Until the VE batches start, no engine owns the staged items: a failure
        # in this block (a teacher-forcing mismatch, a placement-policy error, a
        # cancel) drops them all.
        try:
            if debug_prompt_token_ids is not None:
                # Validation-only teacher-forcing override. Swap the prompt tokens
                # driven to PD, then realign placeholder offsets onto the new stream
                # (the renderer's offsets were computed against its own layout, which
                # can differ -- see align_placeholders_to_tokens).
                pre = align_placeholders_to_tokens(pre, debug_prompt_token_ids)
            if not pre.items:
                # Text-only: no route or VE work. A measured zero, so the terms sum.
                recorder.set("route_ms", 0.0)
                recorder.set("ve_gather_ms", 0.0)
                return EncodeResult(pre=pre, ready={})

            t_route = time.perf_counter()

            # Dispatch once per distinct mm_hash: duplicate media in one request
            # shares a cache entry, so re-encoding it is wasted work.
            unique: dict[str, PreprocessedItem] = {}
            for item in pre.items:
                unique.setdefault(item.mm_hash, item)
            # The placement policy maps each distinct mm_hash to a call, and the
            # answer is validated before any VE call. Items on the same VE share
            # one /encode POST, except video items, which each get their own POST
            # (split_encode_posts); a gateway call goes wherever the gateway
            # sends it.
            calls, place_encode_ms = self._placer.place_request(unique, pre, request_id)
            recorder.set("route_ms", (time.perf_counter() - t_route) * 1000.0)
            recorder.set("place_encode_ms", place_encode_ms)
        except BaseException:
            self._consume_staged(_descriptors(pre.items))
            raise

        async def _encode_batch(index: int, call: "EncodeCall") -> list[VeReady]:
            items = call.items
            call_request_id = (
                f"{request_id}/enc/{call.call_id}"
                if request_id
                else f"enc/{call.call_id}"
            )
            staged = unsent.pop(index)
            try:
                resp = await self._post_encode(
                    call.destination.base_url,
                    items,
                    call_request_id,
                    **call.destination.call_kwargs(request_id and call_request_id),
                )
            except BaseException:
                # The VE can fail before it reads the items. An extra read of
                # an item that the VE read only adds to its read count.
                self._consume_staged(staged)
                raise
            ec_locator = (resp.get("kv_transfer_params") or {}).get("ec_locator") or {}
            readies: list[VeReady] = []
            for it in items:
                locator = ec_locator.get(it.mm_hash)
                if not locator:
                    raise httpx.HTTPError(
                        f"VE {call.call_id} response for {it.mm_hash} missing EC locator "
                        f"(got {len(ec_locator)} locators for {len(items)} items): {resp!r}"
                    )
                readies.append(VeReady(mm_hash=it.mm_hash, locator=dict(locator)))
            return readies

        # Each item has its own staged slot, but a VE gets one copy for each
        # mm_hash. No engine reads the other copies.
        self._consume_staged(
            _descriptors([it for it in pre.items if unique[it.mm_hash] is not it])
        )
        # The descriptors of each POST until it starts (_encode_batch). A call
        # can become more than one POST (one for each video shard), so the key
        # is the POST's index.
        posts = split_encode_posts(calls)
        unsent = {i: _descriptors(post.items) for i, post in enumerate(posts)}
        # The POSTs run in parallel, so the serial term is the gather wall-clock:
        # a max over the branches, never their sum.
        try:
            with recorder.span("ve_gather_ms"):
                batches = await asyncio.gather(
                    *(_encode_batch(i, post) for i, post in enumerate(posts))
                )
        except BaseException:
            # A cancel can stop a batch before its POST starts.
            for staged in unsent.values():
                self._consume_staged(staged)
            unsent.clear()
            raise
        acks = [ack for batch in batches for ack in batch]
        return EncodeResult(pre=pre, ready={ack.mm_hash: ack for ack in acks})

    async def generate_request(
        self,
        messages: "Sequence[Mapping[str, Any]]",
        sampling: Mapping[str, Any],
        *,
        model: str,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        request_id: str = "",
        debug_prompt_token_ids: "Sequence[int] | None" = None,
    ) -> dict[str, Any]:
        """Full pipeline: encode media → build PD body → post to PD.

        Args:
            messages: OpenAI chat messages for one conversation.
            sampling: SamplingParams dict for PD (max_tokens, temperature, ...).
            model: Model name to stamp on the OpenAI response body.
            chat_template_kwargs: Extra chat-template kwargs.
            request_id: Router-level request id, propagated to VE calls and PD.
            debug_prompt_token_ids: Validation-only override forwarded to
                encode_request -- drive PD with these exact tokens (teacher
                forcing) while still encoding the image from messages.

        Returns:
            An OpenAI ChatCompletion-shaped dict. PD's raw token_ids are
            detokenized on the router using the renderer's tokenizer. Per-token
            logprobs are passed through whenever PD returns them (i.e. the client
            requested them via sampling).
        """
        recorder = self._new_recorder(stream=False, request_id=request_id)
        slot = _DecodeSlot(self._decode_gate)
        try:
            encode = await self.encode_request(
                messages,
                chat_template_kwargs=chat_template_kwargs,
                request_id=request_id,
                debug_prompt_token_ids=debug_prompt_token_ids,
                recorder=recorder,
            )
            pd, body = await self._generate_target(
                encode, sampling, recorder, request_id=request_id
            )
            logger.debug(
                "EPD Router → PD: request_id=%s pd=%s tokens=%d items=%d",
                request_id or "<none>",
                pd.label,
                len(encode.pre.prompt_token_ids),
                len(encode.pre.items),
            )
            # One POST spans the generation, so pd_first_token_ms stays None.
            await slot.acquire(recorder)
            pd_response = await self._post_generate(
                pd.base_url, body, **pd.call_kwargs(request_id)
            )
            slot.release()
            recorder.stop(TOTAL_KEY)
            return self._detokenize_pd_response(
                pd_response,
                prompt_token_count=len(encode.pre.prompt_token_ids),
                request_id=request_id,
                model=model,
                skip_special_tokens=sampling.get("skip_special_tokens", True),
            )
        finally:
            slot.release()
            # Emit on failure too: that is when the split matters most.
            recorder.emit()

    async def stream_generate_request(
        self,
        messages: "Sequence[Mapping[str, Any]]",
        sampling: Mapping[str, Any],
        model: str,
        *,
        stream_options: Mapping[str, Any] | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        request_id: str = "",
    ) -> AsyncIterator[bytes]:
        """Drive one request end-to-end and re-emit PD's tokens-only SSE as
        OpenAI chat.completion.chunk frames"""
        recorder = self._new_recorder(stream=True, request_id=request_id)
        slot = _DecodeSlot(self._decode_gate)
        tokenizer = self._renderer.get_tokenizer()
        skip_special_tokens = sampling.get("skip_special_tokens", True)
        spaces_between_special_tokens = sampling.get(
            "spaces_between_special_tokens", True
        )
        detokenizers: dict[int, Detokenizer] = {}
        first_role_sent: set[int] = set()
        completion_id = f"chatcmpl-{request_id or 'epd'}"
        created = int(time.time())

        def _frame(
            choices: list[ChatCompletionResponseStreamChoice],
            *,
            usage: UsageInfo | None = None,
        ) -> bytes:
            frame = ChatCompletionStreamResponse(
                id=completion_id,
                object="chat.completion.chunk",
                created=created,
                model=model,
                choices=choices,
            )
            # Only set usage on the final frame; leaving it unset keeps it off
            # the per-token frames (exclude_unset), matching upstream.
            if usage is not None:
                frame.usage = usage
            # Match upstream serving_chat: exclude_unset keeps explicit
            # finish_reason=None on per-token frames while dropping fields we
            # never set (logprobs, stop_reason, token_ids, ...).
            data = frame.model_dump_json(exclude_unset=True)
            return f"data: {data}\n\n".encode()

        try:
            encode = await self.encode_request(
                messages,
                chat_template_kwargs=chat_template_kwargs,
                request_id=request_id,
                recorder=recorder,
            )
            pd, body = await self._generate_target(
                encode,
                sampling,
                recorder,
                request_id=request_id,
                stream=True,
                stream_options=stream_options,
            )
            logger.debug(
                "EPD Router → PD (stream): request_id=%s pd=%s tokens=%d items=%d",
                request_id or "<none>",
                pd.label,
                len(encode.pre.prompt_token_ids),
                len(encode.pre.items),
            )
            recorder.start(self._first_token_key)
            # The wait for a decode slot counts toward the first token, as a
            # queue wait inside the PD would.
            await slot.acquire(recorder)
            content_seen = False
            async for payload in _sse_data_frames(
                self._post_generate_stream(
                    pd.base_url, body, **pd.call_kwargs(request_id)
                )
            ):
                if payload == "[DONE]":
                    # The finally below frees the slot before the client gets
                    # the Router's own [DONE].
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    logger.warning("PD stream: unparsable payload %r", payload)
                    continue
                # PD error frames come as `{"error": ..., ...}` without `choices`.
                if data.get("error") is not None and "choices" not in data:
                    yield f"data: {json.dumps(data, separators=(',', ':'))}\n\n".encode()
                    continue

                out_choices: list[ChatCompletionResponseStreamChoice] = []
                frame_has_content = False
                for c in data.get("choices") or []:
                    idx = c.get("index", 0)
                    delta_ids = list(c.get("token_ids") or [])
                    finish_reason = c.get("finish_reason")
                    det = detokenizers.get(idx)
                    if det is None:
                        det = detokenizers[idx] = Detokenizer(
                            tokenizer,
                            skip_special_tokens=skip_special_tokens,
                            spaces_between_special_tokens=spaces_between_special_tokens,
                        )
                    delta_text = det.decode_delta(delta_ids)
                    delta_kwargs: dict[str, Any] = {}
                    if idx not in first_role_sent:
                        delta_kwargs["role"] = "assistant"
                        first_role_sent.add(idx)
                    if delta_text:
                        delta_kwargs["content"] = delta_text
                        frame_has_content = True
                    delta = DeltaMessage(**delta_kwargs)
                    out_choices.append(
                        ChatCompletionResponseStreamChoice(
                            index=idx, delta=delta, finish_reason=finish_reason
                        )
                    )

                if out_choices:
                    # The bench times TTFT at the first content, so a role-only
                    # frame does not stop the clock. Only the first one does.
                    if frame_has_content and not content_seen:
                        content_seen = True
                        recorder.stop(self._first_token_key)
                        recorder.stop(TOTAL_KEY)
                    yield _frame(out_choices)
                elif data.get("usage"):
                    yield _frame([], usage=UsageInfo(**data["usage"]))
        except Exception as exc:
            logger.exception("streaming router failed for %s", request_id)
            code, err_type, message = classify_error(exc)
            payload = error_payload(message, err_type, request_id, code=code)
            yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()
        finally:
            slot.release()
            # Emit on failure or client disconnect too.
            recorder.emit()

        yield b"data: [DONE]\n\n"

    def validate_sampling(self, sampling: Mapping[str, Any]) -> None:
        """Reject sampling that the 3-way shape cannot serve.

        D loads the prompt KV from P. A request with prompt logprobs makes D
        skip the KV load and run the multimodal prefill itself, but a D has no
        vision encoder. P also returns the KV handoff of one sequence only, so
        n must be 1. The 2-way shape accepts all sampling.

        Raises:
            UnsupportedRequestError: If the 3-way shape cannot serve sampling.
        """
        if self._p_registry is None:
            return
        n = sampling.get("n")
        if n is not None and n != 1:
            raise UnsupportedRequestError(
                f"The 3-way E/P/D shape supports n=1 only, got n={n}. Send one "
                "request for each sample."
            )
        for key in ("prompt_logprobs", "prompt_logprob_token_ids"):
            if sampling.get(key) is not None:
                raise UnsupportedRequestError(
                    f"The 3-way E/P/D shape does not support {key}. The D "
                    "engine loads the prompt KV from the P engine, so it does "
                    "not compute the prompt logits."
                )

    def _pick_prefill_endpoint(
        self, encode: EncodeResult, request_id: str
    ) -> "Destination":
        """Pick the P engine of a 3-way request. This is the only P pick.

        The placement policy chooses it (select_prefill). If the policy answers
        None, the Router walks the P pool round-robin. The Router calls it after
        the VE gather, before the P POST.
        """
        chosen = self._placer.choose_prefill(encode.pre, request_id)
        if chosen is not None:
            return chosen
        endpoint = self._p_registry.next()
        return Destination(endpoint.id, endpoint.base_url)

    def _pick_decode_endpoint(
        self, encode: EncodeResult, request_id: str
    ) -> "Destination":
        """Pick the engine that generates the client output: a PD, or a D.

        This is the only PD pick and the only D pick. The placement policy
        chooses it (select_pd over the pd_registry ids, which are the D ids in
        the 3-way shape). The 2-way shape calls it after the VE gather. The
        3-way shape calls it after P returns.
        """
        return self._placer.choose_pd(encode.pre, request_id)

    async def _generate_target(
        self,
        encode: EncodeResult,
        sampling: Mapping[str, Any],
        recorder: RouterPhaseRecorder,
        *,
        request_id: str,
        stream: bool = False,
        stream_options: Mapping[str, Any] | None = None,
    ) -> "tuple[Destination, dict[str, Any]]":
        """Return the destination and the body of the generate call of a request.

        2-way shape: pick the PD, and build the PD body. 3-way shape: build the
        P body, pick P and run P (p_ms). Then build the D body from the KV
        handoff that P returned, and pick D. The P build and the P pick are in
        build_pd_ms, and the D build and the D pick are in residual_ms.

        Raises:
            httpx.HTTPError: If the P call fails, or if P returns no
                kv_transfer_params.
        """
        with recorder.span("build_pd_ms"):
            body = build_pd_request(
                encode.pre,
                encode.ready,
                sampling,
                request_id=request_id or None,
                stream=stream,
                stream_options=stream_options,
                hf_config=self._renderer.model_config.hf_config,
            )
            if self._p_registry is None:
                return self._pick_decode_endpoint(encode, request_id), body
            p_body = build_p_request(body)
            p = self._pick_prefill_endpoint(encode, request_id)
        logger.debug(
            "EPD Router → P: request_id=%s p=%s tokens=%d",
            request_id or "<none>",
            p.label,
            len(encode.pre.prompt_token_ids),
        )
        with recorder.span("p_ms"):
            p_response = await self._post_generate(
                p.base_url, p_body, **p.call_kwargs(request_id)
            )
        kv_params = p_response.get("kv_transfer_params")
        if not isinstance(kv_params, Mapping) or not kv_params:
            raise httpx.HTTPError(
                f"P {p.label} returned no kv_transfer_params for "
                f"{request_id or '<none>'}. Make sure that the P engine runs with "
                "a kv_producer --kv-transfer-config."
            )
        return self._pick_decode_endpoint(encode, request_id), build_d_request(
            body, kv_params
        )

    def _consume_staged(self, descriptors: list[str]) -> None:
        """Read and drop staged items that no engine reads. Never raises.

        A drop read attaches the shm segment (one time for each segment),
        checks the HMAC and counts the read. It takes microseconds for each
        item, so it runs on the event loop.
        """
        shm_transport.consume_descriptors(descriptors)

    def _detokenize_pd_response(
        self,
        pd_response: dict,
        *,
        prompt_token_count: int,
        request_id: str,
        model: str,
        skip_special_tokens: bool,
    ) -> dict:
        """Detokenize PD's tokens-only GenerateResponse into OpenAI ChatCompletion shape.

        PD's per-token logprobs are passed through whenever present -- PD only
        returns them when the client requested logprobs via sampling -- so no
        separate opt-in flag is needed.
        """
        tokenizer = self._renderer.get_tokenizer()
        choices: list[ChatCompletionResponseChoice] = []
        completion_tokens = 0
        for c in pd_response.get("choices") or []:
            token_ids = list(c.get("token_ids") or [])
            completion_tokens += len(token_ids)
            content = Detokenizer(
                tokenizer, skip_special_tokens=skip_special_tokens
            ).decode_delta(token_ids)
            choices.append(
                ChatCompletionResponseChoice(
                    index=c.get("index", 0),
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason=c.get("finish_reason", "stop"),
                    token_ids=token_ids,
                )
            )
        response = ChatCompletionResponse(
            id=pd_response.get("request_id") or request_id or "epd-router",
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=choices,
            usage=UsageInfo(
                prompt_tokens=prompt_token_count,
                completion_tokens=completion_tokens,
                total_tokens=prompt_token_count + completion_tokens,
            ),
        )
        body = response.model_dump(exclude_unset=True, exclude_none=True)
        # Pass through PD's per-token logprobs when present (grafted after the
        # pydantic dump so the response shape is untouched when PD omits them).
        for out_choice, pd_choice in zip(
            body["choices"], pd_response.get("choices") or []
        ):
            logprobs = pd_choice.get("logprobs")
            if logprobs is not None:
                out_choice["logprobs"] = to_chat_logprobs(logprobs)
        return body


async def post_encode(
    client: "httpx.AsyncClient",
    base_url: str,
    items: "Sequence[PreprocessedItem]",
    request_id: str,
    *,
    headers: Mapping[str, str] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """POST a batched multi-image GenerateRequest to {base_url}/inference/v1/generate.

    Args:
        client: An httpx.AsyncClient.
        base_url: The VE's (or the gateway's) http://host:port base URL.
        items: The preprocessed items to encode together on this VE.
        request_id: Router-side id to embed in the VE request for log
            correlation.
        headers: Extra request headers (a gateway call's profile header).
        model: A model name for the body, which a gateway requires.

    Returns:
        The decoded JSON GenerateResponse from the VE (its kv_transfer_params.
        ec_locator carries one locator per item mm_hash).
    """
    mm_hashes: dict[str, list[str]] = {}
    placeholders: dict[str, list[dict[str, int]]] = {}
    kwargs_encoded: dict[str, list[str]] = {}
    offset = 0
    for it in items:
        m = it.modality
        # The VE prompt is placeholder tokens only. Without an is_embed mask on
        # the wire, the VE counts the placeholder length as encoder tokens, so
        # send the embeds and not the timestamp tokens of a video.
        length = it.num_embeds if it.num_embeds is not None else it.length
        mm_hashes.setdefault(m, []).append(it.mm_hash)
        placeholders.setdefault(m, []).append({"offset": offset, "length": length})
        kwargs_encoded.setdefault(m, []).append(it.pixel_descriptor)
        offset += length
    body: dict[str, Any] = {
        "request_id": request_id,
        "token_ids": [0] * offset,
        "features": {
            "mm_hashes": mm_hashes,
            "mm_placeholders": placeholders,
            "kwargs_data": kwargs_encoded,
        },
        "sampling_params": {"max_tokens": 1},
    }
    if model is not None:
        body["model"] = model
    resp = await client.post(
        f"{base_url}/inference/v1/generate", json=body, headers=headers
    )
    resp.raise_for_status()
    return resp.json()


def _with_model(body: Mapping[str, Any], model: str | None) -> dict[str, Any]:
    return dict(body) if model is None else {**body, "model": model}


async def post_generate(
    client: "httpx.AsyncClient",
    base_url: str,
    body: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """POST a full GenerateRequest body to a PD and return the parsed JSON.

    headers and model are for a call through a gateway, as in post_encode.
    """
    resp = await client.post(
        f"{base_url}/inference/v1/generate",
        json=_with_model(body, model),
        headers=headers,
    )
    resp.raise_for_status()
    return resp.json()


async def post_generate_stream(
    client: "httpx.AsyncClient",
    base_url: str,
    body: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    model: str | None = None,
) -> AsyncIterator[bytes]:
    """POST a streaming GenerateRequest and yield raw SSE bytes.

    headers and model are for a call through a gateway, as in post_encode.

    The httpx.stream context is held open for the generator's lifetime; the
    caller must fully iterate (or aclose) to release the pooled connection.
    """
    async with client.stream(
        "POST",
        f"{base_url}/inference/v1/generate",
        json=_with_model(body, model),
        headers=headers,
    ) as resp:
        resp.raise_for_status()
        async for chunk in resp.aiter_bytes():
            yield chunk
