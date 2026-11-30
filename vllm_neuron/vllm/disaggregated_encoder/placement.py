# SPDX-License-Identifier: Apache-2.0
"""The seam between the EPD Router and a placement policy.

The Router owns the mechanism: HTTP, the /encode POSTs (one for the images of
each VE, and one for each video shard), the EC locators, the PD body and the
stream. A placement policy owns two decisions: which VE encodes each distinct
media item, and which PD serves the request. A policy answers with ids and gets
no endpoint or transport handle, so it cannot move data.

The Router asks in two steps and validates each answer before the call it
governs:

1. place_encode, before any VE call. The answer must map Targets that name
   live VEs to sequences of str mm_hashes, with every distinct mm_hash of the
   request exactly once. A VE given an empty list gets no POST. A bad answer
   sends nothing.
2. select_pd and select_prefill, after the VE gather and just before the PD
   call. select_pd must return a Target that names a live PD, and
   select_prefill must return None (check_prefill). A bad answer sends nothing
   to a PD. Asking here keeps the PD choice in the order in which requests
   reach the PDs.

In the 3-way shape (VE + P + D), the Router asks select_prefill just before
the P call and select_pd (which names a D) just before the D call, after P
returns. select_prefill may return a Target that names a live P, or None to
keep the Router's round-robin over the P pool.

A rejected answer, or an exception from a policy method, is a PlacementError.
The server reports it as error type placement_error with code 500.

ReferencePlacementPolicy (rendezvous hashing for VEs, round-robin for PDs) is
the Router's default.

A policy may also answer with a logical target, Target.via(gateway, profile):
"send this call to the gateway and let it pick the engine". The Router's
resolver turns a target into a Destination, the URL and headers of the call.
RegistryResolver, the default, resolves an engine id through the pools and a
gateway name through the gateways it was given (--placement-gateway), and
tags each gateway call with the profile header that llm-d's Endpoint Picker
schedules by.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from vllm_neuron.vllm.disaggregated_encoder.routing import hrw_pick, hrw_rank

if TYPE_CHECKING:
    from vllm_neuron.vllm.disaggregated_encoder.protocol import (
        PreprocessedItem,
        PreprocessedRequest,
    )
    from vllm_neuron.vllm.disaggregated_encoder.routing import (
        PdRegistry,
        VeRegistry,
    )


# The header that names the gateway profile of a call, as llm-d's Coordinator
# sets it, and the profile each kind of call carries.
PROFILE_HEADER = "x-llm-d-epp-profile"
PROFILE_BY_ROLE = {"ve": "encode", "pd": "decode", "p": "prefill"}
# The header that carries a logical target's placement hint: the id of the
# engine the policy prefers. The gateway may weigh it, or ignore it.
HINT_HEADER = "x-vllm-neuron-epd-hint"


@dataclass(frozen=True, slots=True)
class Target:
    """Where the Router sends one piece of work.

    A concrete target names a live VE, PD, P or D by id. A logical target
    names a gateway and a profile ("encode" for a VE call, "decode" for a PD
    or D call, "prefill" for a P call) instead: the gateway picks the engine,
    per call. A logical target may carry a hint: the id of the engine the
    policy prefers, which the call sends in HINT_HEADER for the gateway to
    weigh. Logical targets that differ only in hint are separate calls.

    Example:
        >>> Target("ve-0").is_logical
        False
        >>> Target.via("epp", "encode", hint="ve-1")
        Target(id='epp', profile='encode', hint='ve-1')
    """

    id: str
    profile: str | None = None
    hint: str | None = None

    @classmethod
    def via(cls, gateway: str, profile: str, hint: str | None = None) -> Target:
        """A logical target: the named gateway picks the engine for profile."""
        return cls(gateway, profile, hint)

    @property
    def is_logical(self) -> bool:
        """True if a gateway, not this target, names the engine."""
        return self.profile is not None


@dataclass(frozen=True, slots=True)
class Destination:
    """Where one HTTP call goes: what a resolver makes of a Target.

    Args:
        label: The engine id, or "gateway/profile" for a gateway call. Used in
            logs and in the encode call's request id.
        base_url: http://host:port of the engine or of the gateway.
        gateway_headers: The headers a gateway call carries (the profile
            header). None for a direct engine call.
        gateway_model: The model name a gateway call carries in its body: the
            gateway rejects a body without one. None for a direct call.
    """

    label: str
    base_url: str
    gateway_headers: Mapping[str, str] | None = field(default=None, compare=False)
    gateway_model: str | None = None

    def call_kwargs(self, request_id: str | None) -> dict[str, Any]:
        """Extra keyword arguments for the post_* callable of this call.

        None for a direct engine call, so the call is exactly what it was
        before gateways. A gateway call gets headers (the profile header, plus
        x-request-id, so the gateway's logs join the Router's) and model.
        request_id must equal the request_id in the call's body: vLLM takes
        the header over the body. It is left out when empty, or when it is not
        ASCII and so cannot be a header value; the gateway then makes one up.
        """
        if self.gateway_headers is None:
            return {}
        headers = dict(self.gateway_headers)
        if request_id and request_id.isascii():
            headers["x-request-id"] = request_id
        return {"headers": headers, "model": self.gateway_model}


@dataclass(slots=True)
class EncodeCall:
    """One /encode POST: its destination, its items, and its id in the request.

    call_id is the destination's label: the VE id ("ve-0") for a direct call,
    or "gateway/encode/<n>" for a gateway call, so it is unique within one
    request. The Router gives each video item its own POST, with "/v{k}" added
    to the call_id (router.split_encode_posts).
    """

    destination: Destination
    items: list[PreprocessedItem]
    call_id: str


@dataclass(frozen=True, slots=True)
class PlacementItem:
    """One distinct media item, as a policy sees it.

    Args:
        mm_hash: The item's content hash, and its encoder-cache key.
        modality: "image" or "video".
        num_tokens: The item's merged-token count (its placeholder length).
        video: For one shard of a long video that preprocessing split, the
            mm_hash of the first shard of that video. None for other items.
    """

    mm_hash: str
    modality: str
    num_tokens: int
    video: str | None = None


@dataclass(frozen=True, slots=True)
class PlacementContext:
    """What a policy knows about one request and the fleet.

    Args:
        request_id: The Router-level request id.
        ve_ids: The live VE ids, in registration order.
        pd_ids: The live PD ids, in registration order. In the 3-way shape,
            the live D ids.
        mm_hashes: The request's mm_hashes in prompt order, duplicates kept.
        p_ids: The live P ids of the 3-way shape, in registration order.
            Empty in the 2-way shape.
    """

    request_id: str
    ve_ids: tuple[str, ...]
    pd_ids: tuple[str, ...]
    mm_hashes: tuple[str, ...]
    p_ids: tuple[str, ...] = ()


class PlacementPolicy(Protocol):
    """Answers the Router's placement questions with ids only.

    The callables run synchronously in the Router's event loop on every
    request. Keep them cheap and never block in them.
    """

    def place_encode(
        self, items: Sequence[PlacementItem], ctx: PlacementContext
    ) -> Mapping[Target, Sequence[str]]:
        """Map each VE target to the mm_hashes it encodes, every item once."""
        ...

    def select_pd(self, ctx: PlacementContext) -> Target:
        """Return the PD that serves the request."""
        ...

    def select_prefill(self, ctx: PlacementContext) -> Target | None:
        """Return the P of a 3-way request, or None.

        None keeps the Router's round-robin over the P pool. In the 2-way
        shape (no ctx.p_ids) the answer must be None.
        """
        ...


POLICY_METHODS: tuple[str, ...] = ("place_encode", "select_pd", "select_prefill")


def check_policy(policy: object) -> None:
    """Check that policy has every PlacementPolicy method.

    Raises:
        TypeError: If a method is missing or not callable.
    """
    missing = [m for m in POLICY_METHODS if not callable(getattr(policy, m, None))]
    if missing:
        raise TypeError(
            f"{type(policy).__name__} is not a placement policy: it has no "
            f"{', '.join(missing)}"
        )


class PlacementError(Exception):
    """A placement policy raised, or returned an answer the Router rejects.

    Not a ValueError on purpose: the server maps ValueError to a 400, and a
    policy defect is the server's fault, not the client's.
    """


class ReferencePlacementPolicy:
    """The Router's default: HRW for VEs, round-robin for PDs.

    select_prefill returns None, so in the 3-way shape the Router's own
    round-robin picks the P, and select_pd walks the D ids.

    place_encode rendezvous-hashes each distinct mm_hash over the live VE ids,
    so a repeated item lands on the VE whose cache holds it. The S shards of one
    long video spread over the N VEs: each VE gets at most ceil(S / N) of them,
    so the VEs encode the video in parallel. A shard goes to the first VE in its
    HRW order that has room, so a repeated video gets the same placement.
    select_pd walks the live PD ids round-robin from pd-0, which equals
    PdRegistry.next() on a static pool. One instance serves the streaming and
    non-streaming paths, so they share one cursor.

    Example:
        >>> policy = ReferencePlacementPolicy()
        >>> ctx = PlacementContext("r", ("ve-0",), ("pd-0", "pd-1"), ())
        >>> [policy.select_pd(ctx).id for _ in range(3)]
        ['pd-0', 'pd-1', 'pd-0']
    """

    def __init__(self) -> None:
        self._pd_cursor = 0

    def place_encode(
        self, items: Sequence[PlacementItem], ctx: PlacementContext
    ) -> dict[Target, list[str]]:
        # Each VE's list keeps item order, and the VEs appear in the order of
        # their first item, as the Router's built-in grouping did.
        by_id: defaultdict[str, list[str]] = defaultdict(list)
        shards = Counter(item.video for item in items if item.video is not None)
        # The cap of each video. N VEs x ceil(S / N) >= S, and shards counts the
        # same items, so each shard below finds a VE with room.
        caps = {video: math.ceil(n / len(ctx.ve_ids)) for video, n in shards.items()}
        load: Counter[tuple[str, str]] = Counter()
        for item in items:
            if item.video is None:
                ve_id = hrw_pick(item.mm_hash, ctx.ve_ids)
            else:
                ve_id = next(
                    v
                    for v in hrw_rank(item.mm_hash, ctx.ve_ids)
                    if load[item.video, v] < caps[item.video]
                )
                load[item.video, ve_id] += 1
            by_id[ve_id].append(item.mm_hash)
        # One Target per VE, not per item: this runs on every request.
        return {Target(ve_id): hashes for ve_id, hashes in by_id.items()}

    def select_pd(self, ctx: PlacementContext) -> Target:
        pd_id = ctx.pd_ids[self._pd_cursor % len(ctx.pd_ids)]
        self._pd_cursor += 1
        return Target(pd_id)

    def select_prefill(self, ctx: PlacementContext) -> Target | None:
        return None


class RegistryResolver:
    """The Router's default resolver: engine ids via the pools, gateways by name.

    Args:
        ve_registry: The VE pool; a concrete encode target must name one.
        pd_registry: The PD pool (the D pool of the 3-way shape); a concrete
            PD target must name one.
        gateways: Gateway name to base URL, e.g. {"epp": "http://127.0.0.1:18900"}.
            A logical target must name one of them.
        model: The model name a gateway call carries in its body.
        p_registry: The P pool of the 3-way shape; a concrete P target must
            name one. None in the 2-way shape.

    Example:
        >>> from vllm_neuron.vllm.disaggregated_encoder.routing import (
        ...     Endpoint, PdRegistry, VeRegistry)
        >>> resolver = RegistryResolver(
        ...     VeRegistry([Endpoint("ve-0", "h", 8300)]),
        ...     PdRegistry([Endpoint("pd-0", "h", 8100)]),
        ...     gateways={"epp": "http://h:18900"},
        ...     model="m",
        ... )
        >>> resolver.resolve(Target("ve-0"), "ve").base_url
        'http://h:8300'
        >>> resolver.resolve(Target.via("epp", "decode"), "pd").gateway_headers
        {'x-llm-d-epp-profile': 'decode'}
    """

    def __init__(
        self,
        ve_registry: VeRegistry,
        pd_registry: PdRegistry,
        gateways: Mapping[str, str] | None = None,
        model: str | None = None,
        p_registry: PdRegistry | None = None,
    ) -> None:
        # Built once, since the pools are static. PdRegistry has no lookup by
        # id, and this change leaves it as it is.
        self._direct = {
            "ve": {
                ve_id: Destination(ve_id, ve_registry.get(ve_id).base_url)
                for ve_id in ve_registry.ids()
            },
            "pd": {
                ep.id: Destination(ep.id, ep.base_url)
                for ep in pd_registry._endpoints  # noqa: SLF001
            },
            "p": {
                ep.id: Destination(ep.id, ep.base_url)
                for ep in (p_registry._endpoints if p_registry else ())  # noqa: SLF001
            },
        }
        self._gateways = dict(gateways or {})
        self._model = model
        self._via: dict[tuple[str, str, str | None], Destination] = {}

    def resolve(self, target: Target, role: str) -> Destination:
        if not target.is_logical:
            if target.hint is not None:
                raise PlacementError(
                    f"{target!r}: a hint is only for a logical target (Target.via)"
                )
            destination = self._direct[role].get(target.id)
            if destination is None:
                raise PlacementError(
                    f"{target.id!r} is not a live {role.upper()} "
                    f"(live: {sorted(self._direct[role])})"
                )
            return destination
        want = PROFILE_BY_ROLE[role]
        if target.profile != want:
            raise PlacementError(
                f"{target!r}: a {role.upper()} call goes through profile {want!r}"
            )
        hint = target.hint
        # The hint goes into an HTTP header, so it must be header-safe text.
        if hint is not None and not (
            isinstance(hint, str) and hint and hint.isascii() and hint.isprintable()
        ):
            raise PlacementError(
                f"{target!r}: a hint must be a non-empty printable ASCII str"
            )
        key = (target.id, want, hint)
        destination = self._via.get(key)
        if destination is None:
            url = self._gateways.get(target.id)
            if url is None:
                raise PlacementError(
                    f"{target!r}: no gateway {target.id!r} is configured "
                    f"(configured: {sorted(self._gateways)}; see --placement-gateway)"
                )
            headers = {PROFILE_HEADER: want}
            if hint is not None:
                headers[HINT_HEADER] = hint
            destination = self._via[key] = Destination(
                f"{target.id}/{want}", url, headers, self._model
            )
        return destination


class Placer:
    """The Router's single entry point into placement: a policy bound to the pools.

    Builds the live ids and a RegistryResolver once, since the pools are
    static; the resolver holds the id-to-URL lookups.

    Raises:
        TypeError: If policy lacks a PlacementPolicy method.

    Args:
        policy: The placement policy. None builds ReferencePlacementPolicy.
        ve_registry: The VE pool; its ids are the live VE set.
        pd_registry: The PD pool; its ids are the live PD set. In the 3-way
            shape, the D pool.
        p_registry: The P pool of the 3-way shape. None selects the 2-way
            shape.
        gateways: Gateway name to base URL, for logical targets
            (--placement-gateway). None: only concrete targets resolve.
        model: The model name a gateway call carries in its body.
    """

    def __init__(
        self,
        policy: PlacementPolicy | None,
        ve_registry: VeRegistry,
        pd_registry: PdRegistry,
        p_registry: PdRegistry | None = None,
        gateways: Mapping[str, str] | None = None,
        model: str | None = None,
    ) -> None:
        self.policy: PlacementPolicy = (
            ReferencePlacementPolicy() if policy is None else policy
        )
        check_policy(self.policy)
        self._ve_ids = tuple(ve_registry.ids())
        self._pd_ids = tuple(pd_registry.ids())
        self._p_ids = tuple(p_registry.ids()) if p_registry is not None else ()
        self._resolver = RegistryResolver(
            ve_registry, pd_registry, gateways, model, p_registry=p_registry
        )

    def place_request(
        self,
        unique: Mapping[str, PreprocessedItem],
        pre: PreprocessedRequest,
        request_id: str,
    ) -> tuple[list[EncodeCall], float]:
        """Ask place_encode for the distinct items, validate, group them per call.

        Returns:
            ([one EncodeCall per VE or gateway call, items in the policy's
            order], ms spent inside place_encode).

        Raises:
            PlacementError: If place_encode raised or returned an invalid answer.
        """
        ctx = self._context(pre, request_id)
        videos = video_shard_groups(pre.items)
        items = [
            PlacementItem(it.mm_hash, it.modality, it.length, videos.get(it.mm_hash))
            for it in unique.values()
        ]
        t0 = time.perf_counter()
        try:
            answer = self.policy.place_encode(items, ctx)
        except Exception as exc:
            raise _raised("place_encode", self.policy, exc) from exc
        place_encode_ms = (time.perf_counter() - t0) * 1000.0
        return _validate_encode(answer, unique, self._resolve), place_encode_ms

    def choose_pd(self, pre: PreprocessedRequest, request_id: str) -> Destination:
        """Ask select_pd, validate it, and return the PD's (or the D's) Destination.

        The 2-way shape also asks select_prefill here, and it must be None. The
        3-way shape asks select_prefill before the P call (choose_prefill).

        Raises:
            PlacementError: If a callable raised or returned an invalid answer.
        """
        ctx = self._context(pre, request_id)
        try:
            pd = self.policy.select_pd(ctx)
        except Exception as exc:
            raise _raised("select_pd", self.policy, exc) from exc
        if not self._p_ids:
            try:
                prefill = self.policy.select_prefill(ctx)
            except Exception as exc:
                raise _raised("select_prefill", self.policy, exc) from exc
            check_prefill(prefill)
        if not isinstance(pd, Target) or not isinstance(pd.id, str):
            raise PlacementError(
                f"select_pd returned {pd!r}, expected a Target with a str id"
            )
        return self._resolve("select_pd", pd, "pd")

    def choose_prefill(
        self, pre: PreprocessedRequest, request_id: str
    ) -> Destination | None:
        """Ask select_prefill for the P of a 3-way request, and validate it.

        Returns:
            The P's Destination, or None if the policy leaves the P to the
            Router's round-robin.

        Raises:
            PlacementError: If select_prefill raised or returned an invalid
                answer, or if this is the 2-way shape.
        """
        if not self._p_ids:
            raise PlacementError("choose_prefill: the 2-way shape has no P pool")
        try:
            prefill = self.policy.select_prefill(self._context(pre, request_id))
        except Exception as exc:
            raise _raised("select_prefill", self.policy, exc) from exc
        if prefill is None:
            return None
        if not isinstance(prefill, Target) or not isinstance(prefill.id, str):
            raise PlacementError(
                f"select_prefill returned {prefill!r}, expected None or a Target "
                "with a str id"
            )
        return self._resolve("select_prefill", prefill, "p")

    def _resolve(self, step: str, target: Target, role: str) -> Destination:
        try:
            return self._resolver.resolve(target, role)
        except PlacementError as exc:
            raise PlacementError(f"{step}: {exc}") from None

    def _context(self, pre: PreprocessedRequest, request_id: str) -> PlacementContext:
        return PlacementContext(
            request_id=request_id,
            ve_ids=self._ve_ids,
            pd_ids=self._pd_ids,
            mm_hashes=tuple([item.mm_hash for item in pre.items]),
            p_ids=self._p_ids,
        )


def video_shard_groups(items: Sequence[PreprocessedItem]) -> dict[str, str]:
    """Map each shard of a split video to the mm_hash of the first shard.

    Preprocessing splits a long video into shards whose placeholders tile the
    placeholder of the video, so the shards of one video are video items that
    touch in the prompt. Two videos with no token between them form one group.
    That changes only how their shards spread over the VEs.

    Args:
        items: The preprocessed items of one request.

    Returns:
        {shard mm_hash: first shard mm_hash}, for groups of two or more items.

    Example:
        >>> from types import SimpleNamespace as Item
        >>> video_shard_groups([
        ...     Item(mm_hash="a", modality="video", offset=5, length=10),
        ...     Item(mm_hash="b", modality="video", offset=15, length=10),
        ... ])
        {'a': 'a', 'b': 'a'}
    """
    videos = sorted(
        (it for it in items if it.modality == "video"), key=lambda it: it.offset
    )
    runs: list[list[PreprocessedItem]] = []
    for item in videos:
        if runs and runs[-1][-1].offset + runs[-1][-1].length == item.offset:
            runs[-1].append(item)
        else:
            runs.append([item])
    groups: dict[str, str] = {}
    for run in runs:
        if len(run) > 1:
            for item in run:
                groups.setdefault(item.mm_hash, run[0].mm_hash)
    return groups


def check_prefill(prefill: object) -> None:
    """The select_prefill rule of the 2-way shape: it has no P, so None.

    Raises:
        PlacementError: If the answer is not None.
    """
    if prefill is not None:
        raise PlacementError(
            f"select_prefill returned {prefill!r}; the 2-way shape has no P "
            "pool, so it must return None"
        )


def _raised(callable_name: str, policy: object, exc: Exception) -> PlacementError:
    return PlacementError(
        f"placement policy {type(policy).__name__}.{callable_name} raised "
        f"{type(exc).__name__}: {exc}"
    )


def _validate_encode(
    answer: object,
    unique: Mapping[str, PreprocessedItem],
    resolve: Any,
) -> list[EncodeCall]:
    """Every distinct mm_hash in exactly one call, and nothing else.

    Each target must resolve (a live VE, or a known gateway's encode profile).
    A target given an empty list is dropped, so it gets no /encode POST.
    """
    if not isinstance(answer, Mapping):
        raise PlacementError(
            f"place_encode returned {type(answer).__name__}, expected a mapping "
            "of Target to mm_hashes"
        )
    remaining = dict(unique)
    calls: list[EncodeCall] = []
    uses: dict[str, int] = {}
    for target, hashes in answer.items():
        if not isinstance(target, Target) or not isinstance(target.id, str):
            raise PlacementError(
                f"place_encode keyed {target!r}, expected a Target with a str id"
            )
        destination = resolve("place_encode", target, "ve")
        # A bare str is a Sequence of characters, so reject it explicitly.
        if isinstance(hashes, (str, bytes)) or not isinstance(hashes, Sequence):
            raise PlacementError(
                f"place_encode gave {target.id!r} a {type(hashes).__name__}, "
                "expected a sequence of mm_hashes"
            )
        if not hashes:
            continue
        # Gateway calls share a label, so they are numbered; a direct call's
        # label is its engine id, which a mapping holds once.
        n = uses.get(destination.label, 0)
        uses[destination.label] = n + 1
        call_id = (
            f"{destination.label}/{n}"
            if destination.gateway_headers is not None
            else destination.label
        )
        batch: list[PreprocessedItem] = []
        calls.append(EncodeCall(destination, batch, call_id))
        for mm_hash in hashes:
            # An unhashable entry would raise TypeError and read as internal_error.
            if not isinstance(mm_hash, str):
                raise PlacementError(
                    f"place_encode gave {target.id!r} a {type(mm_hash).__name__} "
                    "entry, expected an mm_hash str"
                )
            item = remaining.pop(mm_hash, None)
            if item is None:
                why = "twice" if mm_hash in unique else "but it is not in this request"
                raise PlacementError(f"place_encode placed {mm_hash!r} {why}")
            batch.append(item)
    if remaining:
        raise PlacementError(
            f"place_encode left {len(remaining)} item(s) unplaced: {sorted(remaining)}"
        )
    return calls
