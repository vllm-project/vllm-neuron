# SPDX-License-Identifier: Apache-2.0
"""
Neuron Scheduler implementation for vLLM

This module provides a custom scheduler optimized for Neuron hardware.
It uses a holdback queue pattern for cleaner request management and
bucket-aware admission control.
"""

import logging
import time
from collections import deque
from enum import Enum, auto
from typing import TYPE_CHECKING


from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from vllm_neuron import envs
from vllm_neuron.metrics import (
    NUM_BATCHED_TOKENS_PADDING,
    NUM_SEQS_PADDING,
    SCHEDULER_ENCODER_CACHE_HITS,
    SCHEDULER_ENCODER_CACHE_QUERIES,
)
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
from vllm_neuron.utils.bucket_utils import (
    get_bucket_for_count,
    get_default_kv_segment_size_buckets,
    get_default_num_seqs_buckets,
    get_max_num_batched_tokens,
    resolve_num_batched_tokens_buckets,
    validate_num_seqs_buckets,
)
from vllm_neuron.vllm.core.deltanet_snapshots import DeltaNetSnapshotTable
from vllm_neuron.vllm.worker.deltanet_state_slots import (
    count_linear_attention_layers,
    state_pool_rows,
    usable_state_rows,
)
from vllm_neuron.vllm.patches.jf_grammar_patch import (
    apply_jf_grammar_rollback_patch,
)
from vllm_neuron.vllm.patches.so_bitmask_fill_patch import (
    apply_parallel_bitmask_fill_patch,
)
from vllm_neuron.vllm.patches.xgrammar_special_tokens_patch import (
    apply_xgrammar_special_tokens_patch,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal import MultiModalRegistry
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager

logger = logging.getLogger(__name__)

# The attribute that marks a KV cache wrapper of a NeuronScheduler. Its value is
# the scheduler that owns the wrapper.
_KV_TRACKER_OWNER = "_neuron_kv_tracker_owner"


def _kv_capacity_guidance() -> str:
    """Return capacity guidance for the active KV budget policy."""
    headroom_env = envs.get_kv_headroom_env()
    if headroom_env is not None:
        return f"reduce {headroom_env} or reduce max_model_len."
    return (
        "increase gpu_memory_utilization or "
        "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION, or reduce max_model_len."
    )


class SchedulerState(Enum):
    """Scheduler state for Neuron platform.

    State machine:
        IDLE → ACTIVE_PREFILL → ACTIVE_DECODE → IDLE
                     ↑    ↓           ↑    ↓
                     └────┘           └────┘
                           ↑          ↓
                           └──────────┘

    Transitions:
        - IDLE → ACTIVE_PREFILL: Prefill request arrives
        - ACTIVE_PREFILL → ACTIVE_PREFILL: More segments
        - ACTIVE_PREFILL → ACTIVE_DECODE: Prefill completes
        - ACTIVE_DECODE → ACTIVE_DECODE: Decode continues
        - ACTIVE_DECODE → ACTIVE_PREFILL: Decode has capacity AND prefill waiting
        - ACTIVE_DECODE → IDLE: All decode complete AND no prefill waiting

    States:
        IDLE: No requests in system (waiting=[], running=[])
        ACTIVE_PREFILL: Last schedule() call scheduled prefill.
        This state indicates there are prefill request(s) in waiting or running queue,
        and we don't have a full batch of decode requests
        ACTIVE_DECODE: Last schedule() call scheduled decode,
        This state indicates the running queue only contains decode requests

    """

    IDLE = auto()
    ACTIVE_PREFILL = auto()
    ACTIVE_DECODE = auto()

    def __str__(self) -> str:
        return self.name


class NeuronScheduler(Scheduler):
    """
    Scheduler for Neuron platform with prefill/decode separation.

    This scheduler extends vLLM's Scheduler with Neuron-specific
    constraints:
    - Holdback queue for managing request scheduling constraints
    - Prefill/decode separation (Neuron hardware requirement)
    - Token padding for compiled model bucket sizes
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: "MultiModalRegistry | None" = None,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        """Initialize the Neuron async scheduler.

        Args:
            vllm_config: vLLM configuration object.
            kv_cache_config: KV cache configuration.
            structured_output_manager: Manager for structured outputs.
            block_size: Size of KV cache blocks.
            mm_registry: Multimodal registry (optional).
            include_finished_set: Whether to include finished requests in output.
            log_stats: Whether to log scheduler statistics.
        """
        if mm_registry is None:
            mm_registry = MULTIMODAL_REGISTRY

        # The engine core does not run the platform config hook, so make the
        # long-video sharding settings current here. The base scheduler sizes
        # its encoder cache from the processor's per-item token limit, which
        # depends on them.
        from vllm_neuron.utils.video_sharding import configure_video_sharding

        configure_video_sharding(vllm_config)

        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            hash_block_size=hash_block_size,
            mm_registry=mm_registry,
            include_finished_set=include_finished_set,
            log_stats=log_stats,
        )

        self.log_stats = log_stats
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = vllm_config.model_config.max_model_len
        self.model_name = vllm_config.model_config.model
        self._align_cut_prefill_chunks = self._needs_chunk_alignment(vllm_config)

        self._instrument_encoder_cache_manager()
        self._cap_encoder_budget_to_bucket(vllm_config)

        # TODO: Support additional scheduling policies
        scheduler_policy = vllm_config.scheduler_config.policy
        if scheduler_policy != "fcfs":
            raise ValueError(
                f"NeuronAsyncScheduler currently only supports 'fcfs' scheduling policy, "
                f"got '{scheduler_policy}'."
            )

        # Holdback queue: requests temporarily held back from the base scheduler
        # to enforce Neuron-specific constraints
        self.holdback_queue: deque[Request] = deque()

        # The async-KV last-token-recompute reclassify (see schedule()) is only
        # needed for the isolated-decode bench connector, which reports the whole
        # prompt as external KV. Regular DI (NixlConnector) does not need it, so
        # gate on the specific connector name rather than "any connector".
        kv_transfer_config = vllm_config.kv_transfer_config
        self._is_decode_bench_connector = (
            kv_transfer_config is not None
            and kv_transfer_config.kv_connector == "NeuronDecodeBenchConnector"
        )

        # Current scheduler state (updated after each schedule() call)
        self._state: SchedulerState = SchedulerState.IDLE
        self._kv_exhaustion_warned: bool = False

        # Prefill-async pipeline (pure kv_producer only -- prefill-only, decode is
        # remote; kv_both is excluded because it decodes locally). A do_remote_decode
        # producer whose prefill is fully dispatched is parked in this send-lane:
        # out of the batch-1 compute slot -- so schedule() can admit the next
        # prefill -- but still holding its KV blocks until the NIXL handoff lands.
        # Needed because under async scheduling schedule(N+1) runs before
        # update_from_output(N), so base's remove-on-stop would free the slot a
        # step too late. Stays empty on non-producer engines, so the send-lane
        # touch points below are all no-ops there.
        self._pure_producer = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_producer
            and not kv_transfer_config.is_kv_consumer
        )
        self._pending_kv_send: set[str] = set()
        # Keep the running decodes when every admissible waiter is a pure asynchronous KV pull.
        # Branch 3.2 hides all running decodes so a waiter can prefill, but a pure pull needs no
        # forward pass: the base scheduler parks it in WAITING_FOR_REMOTE_KVS with zero tokens.
        # Hiding then costs the ready decodes a whole step and buys nothing.
        #
        # Only a consumer receives such a pull, so gate on the role here; a per-step gate below
        # decides whether the actual waiters qualify. ``is_kv_consumer`` is also true for
        # kv_both, which produces as well and can hold a local prefill that does need the
        # holdback, so exclude a producer too and keep this to a pure decode pool.
        self._skip_decode_holdback = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_consumer
            and not kv_transfer_config.is_kv_producer
        )
        logger.info(
            "Decode holdback skip: %s. A pure KV consumer keeps the running decodes when "
            "every admissible waiter is an asynchronous KV pull.",
            "enabled" if self._skip_decode_holdback else "disabled",
        )

        # A model with linear attention keeps a recurrent state row for each
        # request, so the row count limits admission, and `_state_rows_in_use`
        # counts it. The pool holds state_pool_rows(num_seqs_buckets) rows. See
        # DeltaNetStateSlots.
        self._num_state_rows = 0
        self._usable_state_rows = 0
        if count_linear_attention_layers(vllm_config.model_config):
            additional = getattr(vllm_config, "additional_config", None) or {}
            neuron_config = additional.get("neuron_config") or {}
            buckets = neuron_config.get("num_seqs_buckets") or []
            self._num_state_rows = state_pool_rows(buckets)
            # A batch that pads needs 1 free row for its padded rows. The pool
            # holds that row beyond max(buckets), and admission keeps it free.
            self._usable_state_rows = usable_state_rows(self._num_state_rows, buckets)
        self._state_exhaustion_warned: bool = False

        # DeltaNet state snapshots for prefix caching. A cache hit must restore
        # the recurrent state at the hit position, so the hit is cut to the
        # longest prefix that has a snapshot. See deltanet_snapshots.py.
        self._dn_snapshots: DeltaNetSnapshotTable | None = None
        self._dn_restore: dict[str, tuple[int, int]] = {}
        self._dn_last_log = 0.0
        if self._num_state_rows and getattr(
            vllm_config.cache_config, "enable_prefix_caching", False
        ):
            self._init_deltanet_snapshots()

        # One-shot flag: warn once if a producer ever arrives with max_tokens>1
        # (a P/D-contract breach the send-lane must not park -- see
        # _is_dispatched_producer).
        self._warned_multitoken_producer: bool = False

        # Jump-forward: tokens identified post-decode, dispatched on next step
        self._pending_jf_tokens: dict[str, list[int]] = {}
        self._jf_total_injections: int = 0
        self._jf_total_tokens_injected: int = 0

        # See _update_request_with_output(). AsyncScheduler already caches the
        # committed blocks when the output arrives.
        self._cache_committed_blocks_on_output = (
            not isinstance(self, AsyncScheduler)
            and self.cache_config.enable_prefix_caching
            and any(
                getattr(group.kv_cache_spec, "mamba_cache_mode", None) == "align"
                for group in kv_cache_config.kv_cache_groups
            )
        )

        # The grammar bitmask that schedule() built, keyed by its SchedulerOutput.
        # See get_grammar_bitmask().
        self._grammar_output_cache: (
            tuple["SchedulerOutput", "GrammarOutput | None"] | None
        ) = None

        # Get max_jump_forward_tokens from config
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        cfg = NeuronConfig.from_dict(neuron_config)
        self.max_jump_forward_tokens: int = cfg.max_jump_forward_tokens

        #  Roll back so upstream base update_from_output can re-accept [jf.., bonus].
        if self.max_jump_forward_tokens > 0:
            apply_jf_grammar_rollback_patch(
                self.structured_output_manager, self.max_jump_forward_tokens
            )
        apply_parallel_bitmask_fill_patch(self.structured_output_manager)
        if cfg.enable_structured_outputs:
            apply_xgrammar_special_tokens_patch()

        max_num_batched_tokens = get_max_num_batched_tokens(
            vllm_config.scheduler_config.max_num_batched_tokens, self.max_model_len
        )

        # The two axes are independent, but only when the user says so. Resolve
        # the KV segment default first, then collapse the Q buckets onto it when
        # both are defaulted. The model runner does the same, and it compiles
        # the prefill targets. The scheduler must select the same bucket list,
        # or it dispatches a bucket that the runner never compiled. DCP
        # alignment still applies to whichever bucket list is selected.
        user_set_num_batched_tokens_buckets = (
            "num_batched_tokens_buckets" in neuron_config
        )
        user_set_kv_segment_size_buckets = "kv_segment_size_buckets" in neuron_config
        default_kv_segment_size_buckets = get_default_kv_segment_size_buckets(
            max_num_batched_tokens, self.max_model_len
        )
        auto_num_batched_tokens_buckets = (
            default_kv_segment_size_buckets
            if not user_set_kv_segment_size_buckets
            else None
        )

        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        dcp_stride = (
            dcp_size * vllm_config.cache_config.block_size if dcp_size > 1 else 1
        )
        self.num_batched_tokens_buckets = resolve_num_batched_tokens_buckets(
            max_num_batched_tokens,
            configured_buckets=neuron_config.get("num_batched_tokens_buckets"),
            use_configured_buckets=user_set_num_batched_tokens_buckets,
            auto_buckets=auto_num_batched_tokens_buckets,
            dcp_stride=dcp_stride,
        )

        if user_set_num_batched_tokens_buckets:
            logger.info(
                "Using num_batched_tokens_buckets from neuron_config: %s",
                self.num_batched_tokens_buckets,
            )
        else:
            logger.info(
                "Using default num_batched_tokens_buckets: %s",
                self.num_batched_tokens_buckets,
            )

        # Prefill batch size limit (currently 1, may expand in future)
        self.max_prefills_per_batch: int = 1

        # Parse num_seqs_buckets for decode batch size buckets
        if "num_seqs_buckets" in neuron_config:
            self.num_seqs_buckets = validate_num_seqs_buckets(
                neuron_config["num_seqs_buckets"],
                self.max_num_seqs,
            )
        else:
            self.num_seqs_buckets = get_default_num_seqs_buckets(self.max_num_seqs)

        # Pre-initialize metric labels so they appear at /metrics immediately
        for bucket_size in self.num_batched_tokens_buckets:
            bucket_name = f"prefill_s{bucket_size}"
            NUM_BATCHED_TOKENS_PADDING.labels(
                model_name=self.model_name, bucket_name=bucket_name
            )
        for bucket_size in self.num_seqs_buckets:
            bucket_name = f"decode_b{bucket_size}"
            NUM_SEQS_PADDING.labels(model_name=self.model_name, bucket_name=bucket_name)

        # Padding statistics
        self.total_padding_tokens: int = 0
        self.total_scheduled_tokens: int = 0

        # Warn if max_num_seqs exceeds KV cache capacity.
        # Use the same calculation as upstream vLLM (accounts for HMA groups,
        # sliding window, etc.) so the number matches the "Maximum concurrency"
        # log line from vllm/v1/core/kv_cache_utils.py.
        if kv_cache_config.kv_cache_groups:
            from vllm.v1.core.kv_cache_utils import (
                get_max_concurrency_for_kv_cache_config,
            )

            max_concurrency = get_max_concurrency_for_kv_cache_config(
                vllm_config, kv_cache_config
            )
            max_concurrent = int(max_concurrency)
        else:
            # Fallback for attention-free models or empty groups
            total_kv_tokens = kv_cache_config.num_blocks * block_size
            max_concurrent = (
                total_kv_tokens // self.max_model_len if self.max_model_len > 0 else 0
            )

        self._max_kv_concurrent = (
            max_concurrent if max_concurrent > 0 else self.max_num_seqs
        )
        # The KV admission by request length is on by default for a model with
        # linear attention layers, and off for others; the env var forces it
        # either way. See _kv_blocks_of.
        self._kv_admit_by_len = False
        self._kv_group_block_sizes: tuple[int, ...] = ()
        self._kv_budget_blocks = 0
        admit_by_len = envs.VLLM_NEURON_BACKEND_KV_ADMIT_BY_REQUEST_LEN
        if admit_by_len is None:
            admit_by_len = self._num_state_rows > 0
        if admit_by_len:
            self._init_kv_admission_by_len(vllm_config, kv_cache_config)

        # A prefill step hides the running decodes from the base scheduler. When
        # the base scheduler then cannot allocate KV blocks for the prefill, the
        # step schedules nothing. These fields stop the next steps from hiding
        # the decodes again until the free blocks cover the need of the
        # prefill. See _note_prefill_refusal() and _prefill_waits_for_kv_blocks().
        self._refused_prefill: Request | None = None
        self._refused_prefill_need: tuple[int, ...] | None = None
        self._prefill_refusal_warned: bool = False
        # The last failed allocation of a base scheduler call: the request, and
        # the blocks that the main pool did not have. See
        # _track_failed_kv_allocations().
        self._failed_kv_allocation: tuple[Request, int | None] | None = None
        # The last block count of the KV cache coordinator, and whether it is
        # the count of the full-sequence check.
        self._last_kv_block_count: int | None = None
        self._last_kv_count_is_full_sequence: bool = False
        # The KV cache manager that the tracker wraps.
        self._tracked_kv_cache_manager = None
        self._track_failed_kv_allocations()

        # The prefill end of each resumed request. See _prefill_end().
        self._resumed_prefill_end: dict[str, int] = {}

        if 0 < max_concurrent < self.max_num_seqs and not self._kv_admit_by_len:
            logger.warning(
                "max_num_seqs (%d) exceeds worst-case KV cache capacity (%d "
                "concurrent requests at max_model_len=%d, assuming no prefix "
                "cache hits). Effective concurrency will be capped at %d to "
                "prevent KV cache exhaustion and request preemption. To "
                "increase concurrency, %s",
                self.max_num_seqs,
                max_concurrent,
                self.max_model_len,
                max_concurrent,
                _kv_capacity_guidance(),
            )

        logger.info("Initialized NeuronAsyncScheduler for Neuron platform")
        logger.info("Max prefills per batch: %d", self.max_prefills_per_batch)

        # Maps mm_hash -> encoder-cache locator dict, carrying the locator from
        # the worker's ModelRunnerOutput (read in update_from_output) to the
        # response (emitted in _free_request). See those methods.
        #
        # TODO(vLLM PR #40695): this map and the update_from_output / _free_request
        # overrides below are an interim shim. When #40695 (ec_transfer_params on
        # EngineCoreOutput + scheduler-driven ec_connector.request_finished) lands
        # in the pinned vLLM, delete all three and use the stock path.
        self._ec_locator_by_mm_hash: dict[str, dict] = {}

    def get_grammar_bitmask(self, scheduler_output):
        """Return the grammar bitmask of ``scheduler_output``, and build it one time only.

        With synchronous scheduling, schedule() builds the bitmask, and the engine core
        then asks for it again. No grammar accepts a token before the next
        update_from_output(), so the cached result is still current.
        """
        cache = self._grammar_output_cache
        if cache is not None and cache[0] is scheduler_output:
            return cache[1]
        grammar_output = super().get_grammar_bitmask(scheduler_output)
        self._grammar_output_cache = (scheduler_output, grammar_output)
        return grammar_output

    def update_from_output(self, scheduler_output, model_runner_output):
        """Process output. Additionally, check if we can advance
        reqs with JF tokens in next iteration.
        """
        # The grammars accept the sampled tokens here, so a cached bitmask is stale.
        self._grammar_output_cache = None

        ec_out = getattr(model_runner_output, "ec_connector_output", None)
        worker_meta = getattr(ec_out, "ec_connector_worker_meta", None)
        embed_locator = getattr(worker_meta, "embed_locator", None)
        if embed_locator:
            self._ec_locator_by_mm_hash.update(embed_locator)

        # Rollback grammar by accepted JF tokens so we don't double accept.
        jf_decode_tokens = getattr(scheduler_output, "_jf_decode_tokens", None)
        if jf_decode_tokens:
            for req_id, jf_tokens in jf_decode_tokens.items():
                if not jf_tokens:
                    continue
                request = self.requests.get(req_id)
                if request is None:
                    continue
                if not self._grammar_constrains_now(request):
                    continue
                so_req = request.structured_output_request
                grammar = so_req.grammar if so_req is not None else None
                if grammar is not None:
                    grammar.rollback(len(jf_tokens))

        result = super().update_from_output(scheduler_output, model_runner_output)

        # Prefill-async pipeline: retire producers from the send-lane once their
        # KV send completes. super() above frees a finished-sending req and deletes
        # it from self.requests (lease expiry surfaces the same way), so
        # intersecting the lane with self.requests retires both normal and
        # aborted/expired sends in one shot.
        if self._pending_kv_send:
            self._pending_kv_send.intersection_update(self.requests)

        # Drop locators whose cache blocks the engine freed this step.
        freed = getattr(scheduler_output, "free_encoder_mm_hashes", None)
        if freed:
            for mm_hash in freed:
                self._ec_locator_by_mm_hash.pop(mm_hash, None)

        # Check if we can advance req with JF tokens
        if self.max_jump_forward_tokens > 0:
            tokenizer = getattr(self.structured_output_manager, "tokenizer", None)
            if tokenizer:
                for req_id in scheduler_output.num_scheduled_tokens:
                    # Skip if already has pending JF or is a JF step itself
                    if req_id in self._pending_jf_tokens:
                        continue
                    if getattr(scheduler_output, "_jf_decode_tokens", None):
                        if req_id in scheduler_output._jf_decode_tokens:
                            continue
                    request = self.requests.get(req_id)
                    if request is None or request.is_finished():
                        continue
                    if self._is_prefill_request(request):
                        continue
                    if not self._grammar_constrains_now(request):
                        continue
                    struct_output_request = request.structured_output_request
                    if struct_output_request is None:
                        continue
                    grammar = struct_output_request.grammar
                    if grammar is None or grammar.is_terminated():
                        continue

                    jf_tokens = self._compute_jump_forward_tokens(
                        grammar, tokenizer, list(request.output_token_ids)
                    )
                    if jf_tokens:
                        self._pending_jf_tokens[req_id] = jf_tokens

        return result

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        """Append the output tokens, then cache the blocks of the committed tokens.

        In the aligned recurrent mode (``mamba_cache_mode="align"``), a block
        holds a reusable recurrent state only at its end. A verify step can
        commit tokens past a block end, and the model then writes that state
        into the block (see ``aligned_speculative_write_page_ids``). The
        synchronous base scheduler caches blocks only in ``allocate_slots``,
        after ``remove_skipped_blocks``. When the committed tokens end 2 or more
        positions after a block end, that call frees the block before it caches
        it. With MTP K=2 or more, a step can do this, so the prefix cache loses
        block ends that the decode filled. Cache the committed tokens here,
        before the next allocation, as ``AsyncScheduler`` does. The committed
        count already excludes the rejected drafts.

        This override is a workaround for an upstream vLLM bug:
        https://github.com/vllm-project/vllm/issues/68258. Remove it when vLLM
        fixes that bug.

        Args:
            request: The request that received the output.
            new_token_ids: The sampled tokens of the request in this step.
            is_stale: Whether the output is stale. Only an asynchronous
                scheduler gives a stale output.

        Returns:
            The appended tokens and whether the request stopped.

        Example:
            >>> tokens, stopped = scheduler._update_request_with_output(  # doctest: +SKIP
            ...     request, [42]
            ... )
        """
        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids, is_stale=is_stale
        )
        if (
            self._cache_committed_blocks_on_output
            and not is_stale
            and status_before_update == RequestStatus.RUNNING
        ):
            # A stop can drop drafts that the step computed, so cache only
            # the tokens that the request keeps.
            self.kv_cache_manager.cache_blocks(
                request, min(request.num_computed_tokens, request.num_tokens)
            )
        return new_token_ids, stopped

    def _grammar_constrains_now(self, request: Request) -> bool:
        """Whether ``request``'s grammar consumes the next token.

        ``StructuredOutputManager.accept_tokens`` latches ``reasoning_ended``, and the
        base ``update_from_output`` runs it before the post-``super()`` jump-forward
        scan, so this check sees the latched state. An empty draft list asks "is
        offset 0 constrained" (``constraint_start == 0``), the predicate the base
        ``grammar_bitmask`` uses for the bonus row.
        """
        if (
            not request.use_structured_output
            or request.structured_output_request is None
        ):
            return False
        bounds = self.structured_output_manager._get_constraint_bounds(request, ())
        return bounds.constraint_start == 0

    def add_request(self, request: Request) -> None:
        """Reject requests when we have logprobs and JF enabled."""
        if self.max_jump_forward_tokens > 0 and request.use_structured_output:
            sampling_params = request.sampling_params
            if sampling_params is not None and (
                sampling_params.logprobs is not None
                or sampling_params.prompt_logprobs is not None
            ):
                raise ValueError(
                    "Structured-output requests cannot request logprobs while "
                    "jump-forward decoding is enabled (max_jump_forward_tokens="
                    f"{self.max_jump_forward_tokens})."
                )
        super().add_request(request)

    def _init_deltanet_snapshots(self) -> None:
        """Build the snapshot table and hook it into the prefix cache lookup.

        Raises:
            ValueError: The snapshot pool has fewer than 2 rows.
        """
        additional = getattr(self.vllm_config, "additional_config", None) or {}
        rows = (additional.get("neuron_config") or {}).get("deltanet_snapshot_rows", 0)
        if rows < 2:
            raise ValueError(
                "Prefix caching on a DeltaNet model needs DeltaNet state snapshots. "
                "Without a snapshot, a cache hit skips tokens whose recurrent state "
                "the model does not have, and the output is wrong. Unset "
                "VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_ROWS or set it to 2 or more, "
                "or serve with --no-enable-prefix-caching."
            )
        self._dn_snapshots = DeltaNetSnapshotTable(
            num_rows=rows,
            block_size=self.block_size,
            align=envs.VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_ALIGN,
            tail_margin=envs.VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_TAIL_MARGIN,
            policy=envs.VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_POLICY,
            junction_min_tokens=envs.VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_JUNCTION_MIN,
        )
        # The base scheduler calls _deltanet_split_end through this hook. vLLM
        # sets the flag only for the Mamba cache groups of its KV pool, and this
        # model keeps its state outside the pool.
        self.need_mamba_block_aligned_split = True
        self._dn_base_get_computed_blocks = self.kv_cache_manager.get_computed_blocks
        self.kv_cache_manager.get_computed_blocks = self._dn_get_computed_blocks
        logger.info(
            "DeltaNet snapshots for prefix caching: %d rows, align %d, tail margin %d, "
            "policy %s, junction minimum %d",
            rows,
            self._dn_snapshots.align,
            self._dn_snapshots.tail_margin,
            self._dn_snapshots.policy,
            self._dn_snapshots.junction_min_tokens,
        )

    def _dn_get_computed_blocks(self, request: Request):
        """Cut the prefix cache hit of a request to its longest snapshot.

        The KV cache can hold more of the prompt than the snapshots do. The part
        of the hit past the snapshot becomes the junction of the request: the
        prefill stops there and saves a snapshot, so the next request with the
        same prefix restores it.

        Args:
            request: The waiting request.

        Returns:
            The base result ``(blocks, num_computed_tokens, junction)``, with the
            blocks and the token count cut to the snapshot position.
        """
        blocks, num_tokens, _ = self._dn_base_get_computed_blocks(request)
        table = self._dn_snapshots
        assert table is not None
        pos, row = (0, 0)
        if num_tokens > 0:
            pos, row = table.lookup(request.block_hashes, num_tokens)
        if pos < num_tokens:
            blocks = self.kv_cache_manager.truncate_computed_blocks(blocks, pos)
        self._dn_restore[request.request_id] = (pos, row)
        junction = num_tokens if num_tokens > pos else 0
        return blocks, pos, junction

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """Cut a prefill step at the next DeltaNet snapshot save point.

        The base scheduler calls this hook for each prefill step when
        ``need_mamba_block_aligned_split`` is set.

        Args:
            request: The request of the step.
            num_new_tokens: The token count of the step before the cut.
            num_new_local_computed_tokens: The tokens of the prefix cache hit.
            num_external_computed_tokens: The tokens that a KV connector loads.

        Returns:
            The token count of the step after the cut.
        """
        table = self._dn_snapshots
        if table is None:
            return super()._mamba_block_aligned_split(
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        num_prompt_tokens = request.num_prompt_tokens
        if start >= num_prompt_tokens:
            return num_new_tokens
        end = table.split_end(
            start,
            start + num_new_tokens,
            num_prompt_tokens,
            getattr(request, "shared_prefix_boundary", 0),
        )
        return max(end - start, 0)

    def _attach_deltanet_snapshot_ops(
        self, scheduler_output: "SchedulerOutput"
    ) -> None:
        """Give the worker the snapshot row to restore and to save for each prefill.

        The worker reads ``scheduler_output.deltanet_snapshot_ops``: a map from a
        request id to ``(restore_row, save_row)``. Row 0 means "none". The first
        step of a request restores the snapshot of its cache hit. A step that ends
        at a save point saves the state at its end.

        Args:
            scheduler_output: The output of this step. Its token counts are the
                counts before the step.
        """
        table = self._dn_snapshots
        assert table is not None
        ops: dict[str, tuple[int, int]] = {}
        starts: list[tuple[str, int, bool]] = [
            (new_req.req_id, new_req.num_computed_tokens, True)
            for new_req in scheduler_output.scheduled_new_reqs
        ]
        cached = scheduler_output.scheduled_cached_reqs
        if cached is not None:
            resumed = getattr(cached, "resumed_req_ids", None) or set()
            for i, req_id in enumerate(cached.req_ids):
                starts.append(
                    (req_id, cached.num_computed_tokens[i], req_id in resumed)
                )
        for req_id, start, first in starts:
            request = self.requests.get(req_id)
            if request is None or start >= request.num_prompt_tokens:
                continue
            restore_row = 0
            if first:
                pos, row = self._dn_restore.pop(req_id, (0, 0))
                if pos > 0 and pos == start:
                    restore_row = row
                    table.stats.restored_tokens += pos
            end = start + scheduler_output.num_scheduled_tokens.get(req_id, 0)
            save_row = 0
            if table.is_save_point(
                end,
                request.num_prompt_tokens,
                getattr(request, "shared_prefix_boundary", 0),
            ):
                save_row = table.save_at(
                    request.block_hashes, end, keep_row=restore_row
                )
            if restore_row or save_row:
                ops[req_id] = (restore_row, save_row)
        scheduler_output.deltanet_snapshot_ops = ops
        now = time.monotonic()
        if now - self._dn_last_log >= 60.0:
            self._dn_last_log = now
            self._log_deltanet_snapshot_stats()

    def _log_deltanet_snapshot_stats(self) -> None:
        """Log the counts of the snapshot table since the start of the engine."""
        table = self._dn_snapshots
        if table is None:
            return
        s = table.stats
        logger.info(
            "DeltaNet snapshots: %d lookups, %d hits, %d restored tokens, "
            "%d saves, %d evictions, %d of %d rows valid",
            s.lookups,
            s.hits,
            s.restored_tokens,
            s.saves,
            s.evictions,
            table.num_valid,
            table.num_rows - 1,
        )

    def reset_prefix_cache(self, *args, **kwargs) -> bool:
        """Reset the prefix cache, and forget the DeltaNet snapshots with it.

        A snapshot without the KV cache of its prefix cannot serve a hit, and a
        benchmark resets the cache between two arms to start each arm cold.

        Returns:
            The result of the base reset.
        """
        ok = super().reset_prefix_cache(*args, **kwargs)
        table = getattr(self, "_dn_snapshots", None)
        if ok and table is not None:
            # Log the counts first, so a benchmark can read the counts of an arm.
            self._log_deltanet_snapshot_stats()
            table.reset()
            self._dn_restore.clear()
            logger.info("DeltaNet snapshots: reset with the prefix cache")
        return ok

    def _free_request(self, request, delay_free_blocks: bool = False):
        """Attach this request's EC locators onto kv_transfer_params for the PD.

        The base _free_request returns a (kv_transfer_params, ec_transfer_params)
        tuple that the scheduler unpacks onto EngineCoreOutput; we merge this
        request's stashed locators under an "ec_locator" key in kv_transfer_params
        so they ride that already-wired field to the router/PD. Borrowing the
        field is not using the KV connector slot.

        TODO(vLLM PR #40695): remove this override (see __init__).
        """
        # clear jf tokens at req_id for removed request.
        self._pending_jf_tokens.pop(request.request_id, None)
        self._resumed_prefill_end.pop(request.request_id, None)
        # Forget the snapshot lookup of a request that leaves before it runs.
        self._dn_restore.pop(request.request_id, None)

        kv_xfer_params, ec_xfer_params = super()._free_request(
            request, delay_free_blocks
        )
        if not self._ec_locator_by_mm_hash:
            return kv_xfer_params, ec_xfer_params
        # KNOWN LIMITATION (prototype): the emitted locator is not guaranteed
        # fresh at consume time -- the referenced VE block may be evicted/reused
        # before the PD pulls it (no transfer-completion pin; we rely on the VE
        # cache's min_hold_time window). The prod fix (stamp the block with
        # mm_hash so the PD validates the embedding, plus pin until consumed) is
        # planned for next milestone.
        ec_locator = {}
        for feature in getattr(request, "mm_features", None) or []:
            mm_hash = getattr(feature, "identifier", None)
            if mm_hash is not None and mm_hash in self._ec_locator_by_mm_hash:
                ec_locator[mm_hash] = self._ec_locator_by_mm_hash[mm_hash]
        if not ec_locator:
            return kv_xfer_params, ec_xfer_params
        params = dict(kv_xfer_params) if kv_xfer_params else {}
        params["ec_locator"] = ec_locator
        return params, ec_xfer_params

    def _instrument_encoder_cache_manager(self) -> None:
        """Wrap ``EncoderCacheManager.check_and_update_cache`` to emit metrics.

        This is the scheduler-level encoder cache boundary: the base
        ``_try_schedule_encoder_inputs`` calls ``check_and_update_cache(request,
        i)`` for each mm item, and a ``True`` return means the item was already
        encoded so the scheduler skips re-scheduling the encoder — a
        genuine encoder-cache hit (unlike the worker/device boundary, where the
        scheduler has already filtered hits out, so hits there are ~always 0).

        We wrap the bound method on the inherited manager instance rather than
        subclassing so we don't fork upstream scheduling logic. Guarded so a
        vLLM change that removes/renames the method degrades to a no-op instead
        of crashing startup.

        NOTE: coupled to upstream ``vllm.v1.core.sched.scheduler.Scheduler.
        _try_schedule_encoder_inputs`` calling ``check_and_update_cache``; if
        that entry point moves, these counters silently stop incrementing.
        """
        ecm = getattr(self, "encoder_cache_manager", None)
        orig = getattr(ecm, "check_and_update_cache", None)
        if orig is None:
            logger.warning(
                "EncoderCacheManager.check_and_update_cache not found; "
                "scheduler encoder cache metrics disabled."
            )
            return

        def _counting_check(request: "Request", input_id: int) -> bool:
            SCHEDULER_ENCODER_CACHE_QUERIES.inc()
            hit = orig(request, input_id)
            if hit:
                SCHEDULER_ENCODER_CACHE_HITS.inc()
            return hit

        ecm.check_and_update_cache = _counting_check
        logger.info("Instrumented scheduler encoder cache hit/query metrics.")

    def _cap_encoder_budget_to_bucket(self, vllm_config: "VllmConfig") -> None:
        """Limit encoder inputs per step so they fit one compiled encoder bucket.

        The encoder is compiled for fixed bucket sizes. If the scheduler sends
        more than the largest bucket can hold, embed_multimodal overflows.
        Capping the budget makes the base scheduler defer the excess to later
        prefill steps automatically.

        Budget (max_num_encoder_input_tokens) is embed (post-merge) token space.
        The bucket's capacity in that space is modality-specific, so the model
        computes it (SupportsEncoderBudget.get_max_encoder_embed_budget) — vision
        and audio state their buckets in different units.

        With long-video sharding on an engine that prefills, the budget is
        ``VideoShardConfig.prefill_encode_shards`` shards instead. An EPD
        encoder-only engine with sharding and an EPD language-only engine keep
        their budget.
        embed_multimodal encodes a step that exceeds one bucket in runs of one
        bucket, so no larger encoder graph is needed.
        """
        from vllm_neuron.utils.mm_utils import get_max_encoder_embed_budget

        encoder_config_dict = vllm_config.additional_config.get("encoder_neuron_config")
        if not encoder_config_dict or self.max_num_encoder_input_tokens <= 0:
            return
        if vllm_config.additional_config.get("mm_language_model_only"):
            # An EPD PD engine runs no encoder. It loads the embeds from the VE
            # engines, so only its encoder cache limits a step.
            return

        encoder_neuron_config = EncoderNeuronConfig.from_dict(encoder_config_dict)
        cap = get_max_encoder_embed_budget(
            vllm_config.model_config.hf_config, encoder_neuron_config
        )
        if cap is None:
            return
        cap = max(1, cap)

        # Long-video sharding: let the encoder make every shard that starts
        # inside a prefill step. With segmented prefill, the step then keeps its
        # full size, and the next step starts on a multiple of the KV segment
        # size. Without it, the step holds the whole prompt and all its shards.
        # embed_multimodal encodes such a step in runs of one bucket.
        from vllm_neuron.utils.video_sharding import (
            get_video_shard_config,
            prefill_shard_counts,
        )

        counts = prefill_shard_counts(vllm_config)
        if counts is None and get_video_shard_config() is not None:
            # An encoder-only engine (EPD VE) encodes all shards of a request in
            # one step. A shard that an earlier step freed loses its EC locator
            # before the request finishes.
            return
        if counts is not None:
            shard_budget = counts[0] * get_video_shard_config().shard_embeds
            if shard_budget > cap:
                logger.info(
                    "Encoder budget for long-video sharding: %d shards of %d embeds "
                    "per prefill step.",
                    counts[0],
                    get_video_shard_config().shard_embeds,
                )
                cap = shard_budget
                self.max_num_encoder_input_tokens = max(
                    self.max_num_encoder_input_tokens, cap
                )

        if self.max_num_encoder_input_tokens > cap:
            logger.info(
                "Capping encoder_compute_budget from %d to %d embeds (max_bucket=%d)",
                self.max_num_encoder_input_tokens,
                cap,
                max(encoder_neuron_config.num_encoder_input_buckets),
            )
            self.max_num_encoder_input_tokens = cap

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        """Schedule the encoder inputs, and end a cut prefill chunk on a KV block.

        The base scheduler ends the prefill chunk at the start of the next
        multimodal item when the encoder cannot take that item in this step.
        That position is usually not a multiple of the KV block size. Segmented
        prefill attention needs a prior token count that is a multiple of the
        block size (``attention_segmented_cte``). A misaligned chunk start
        shifts the keys of every query in the chunk, and the output is wrong
        without an error.

        Move the end of such a chunk back to the last KV block boundary. The
        tokens after it run in the next step. If that boundary is the chunk
        start, the chunk would have no tokens, and the next step would make the
        same cut again. Then let the encoder also take the cut item in this
        step, so that the chunk passes it. The model encodes a step that needs
        more than one bucket in several encoder runs.

        Engines without segmented prefill, and encoder-only engines, keep the
        base result.

        Args:
            request: The request to schedule.
            num_computed_tokens: Tokens that are already computed.
            num_new_tokens: Tokens that the caller wants to schedule.
            encoder_compute_budget: Encoder embeddings left in this step.
            shift_computed_tokens: Lookahead shift of the encoder window.

        Returns:
            The base result, with the token count moved back to a KV block
            boundary when the base scheduler cut the chunk at an item. The
            other values of the base result pass through unchanged.

        Example:
            >>> scheduler._try_schedule_encoder_inputs(req, 0, 8192, 7680)  # doctest: +SKIP
            ([0], 7936, 0, [], [])
        """
        result = super()._try_schedule_encoder_inputs(
            request,
            num_computed_tokens,
            num_new_tokens,
            encoder_compute_budget,
            shift_computed_tokens,
        )
        if not self._align_cut_prefill_chunks:
            return result
        extra_budget = 0
        while True:
            cut_item = self._cut_item(
                request,
                num_computed_tokens,
                num_new_tokens,
                result[1],
                shift_computed_tokens,
            )
            if cut_item is None:
                break
            end = num_computed_tokens + result[1]
            aligned = end - end % self.block_size
            if aligned > num_computed_tokens:
                if self._can_end_chunk_at(request, cut_item, aligned):
                    result = (
                        result[0],
                        aligned - num_computed_tokens,
                        *result[2:],
                    )
                else:
                    self._warn_unaligned_chunk(request, end)
                break
            # The chunk would have no tokens. Let the encoder also take the cut
            # item in this step.
            extra_budget += request.get_num_encoder_embeds(cut_item)
            retry = super()._try_schedule_encoder_inputs(
                request,
                num_computed_tokens,
                num_new_tokens,
                encoder_compute_budget + extra_budget,
                shift_computed_tokens,
            )
            if retry[1] <= result[1]:
                # The encoder cache cannot take the cut item either.
                self._warn_unaligned_chunk(request, end)
                break
            result = retry
        if extra_budget:
            # The step uses more than its budget, so leave no budget for the
            # other requests of this step.
            result = (
                result[0],
                result[1],
                max(result[2] - extra_budget, 0),
                *result[3:],
            )
        return result

    def _cut_item(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        new_tokens: int,
        shift_computed_tokens: int,
    ) -> int | None:
        """Return the item at whose start the base scheduler cut the chunk.

        Returns None when the chunk is not cut off a KV block at an item: the
        chunk is empty or whole, ends the prompt, ends on a block, or ends for
        another reason.
        """
        end = num_computed_tokens + new_tokens
        if (
            new_tokens == 0
            or new_tokens >= num_new_tokens
            or end >= request.num_prompt_tokens
            or end % self.block_size == 0
        ):
            return None
        item_start = end + shift_computed_tokens
        for i, feature in enumerate(request.mm_features or []):
            if feature.mm_position.offset == item_start:
                return i
        return None

    def _warn_unaligned_chunk(self, request: Request, end: int) -> None:
        """Warn once that a prefill chunk keeps an end off a KV block."""
        if getattr(self, "_warned_unaligned_chunk", False):
            return
        self._warned_unaligned_chunk = True
        logger.warning(
            "A prefill chunk of request %s ends at token %d, which is not a "
            "multiple of the KV block size (%d). The encoder cache cannot hold the "
            "multimodal items at this end at the same time, so the chunk keeps "
            "this end. Segmented prefill can then give wrong output. Increase "
            "max_num_batched_tokens, which sets the encoder cache size.",
            request.request_id,
            end,
            self.block_size,
        )

    @staticmethod
    def _needs_chunk_alignment(vllm_config: "VllmConfig") -> bool:
        """Return True if a cut prefill chunk must end on a KV block.

        Only segmented prefill reads the earlier tokens of a prompt from the KV
        cache, so only it needs each chunk to start on a block. An encoder-only
        engine has no prefill.
        """
        model_config = vllm_config.model_config
        multimodal_config = getattr(model_config, "multimodal_config", None)
        if getattr(multimodal_config, "mm_encoder_only", False):
            return False
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        return segmented_prefill_enabled(
            (vllm_config.additional_config or {}).get("neuron_config") or {},
            vllm_config.scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            vllm_config.cache_config.cache_dtype,
        )

    def _can_end_chunk_at(self, request: Request, cut_item: int, aligned: int) -> bool:
        """Return True if a prefill chunk can end at ``aligned`` and still progress.

        The base scheduler cut the chunk at the start of ``cut_item``, an item
        that the encoder cannot take now. The new end can fall inside the item
        before it. That item is then not finished, so it stays in the encoder
        cache in the next step, next to the cut item. If the cache cannot hold
        both items, the cut item never fits, and the request stops forever.
        """
        features = request.mm_features or []
        spanned = [
            i
            for i, f in enumerate(features)
            if f.mm_position.offset
            < aligned
            < f.mm_position.offset + f.mm_position.length
        ]
        if not spanned:
            return True  # every item before the new end finishes in this step
        cache_size = getattr(self.encoder_cache_manager, "cache_size", None)
        if cache_size is None:
            return False
        needed = request.get_num_encoder_embeds(cut_item) + sum(
            request.get_num_encoder_embeds(i) for i in spanned
        )
        return needed <= cache_size

    @property
    def state(self) -> SchedulerState:
        """Get the current scheduler state.

        State is updated at the end of each schedule() call based on
        the scheduler output, using num_computed_tokens vs the prefill end
        (see _prefill_end()) to determine prefill vs decode phase.

        Returns:
            IDLE: No requests in system (waiting=[], running=[])
            ACTIVE_PREFILL: Last schedule() call scheduled prefill.
            This state indicates there are prefill request(s) in waiting or running queue,
            and we don't have a full batch of decode requests
            ACTIVE_DECODE: Last schedule() call scheduled decode,
            This state indicates the running queue only contains decode requests
        """
        return self._state

    @property
    def at_capacity(self) -> bool:
        """Check if the running queue is at capacity. The running queue
        may contain either prefill or decode requests.

        When at capacity, new prefill requests are blocked until decode
        requests complete and free up slots.

        Returns:
            True if running requests >= the admission cap, False otherwise.
        """
        # The base admits into RUNNING up to max_num_active_reqs
        # (--max-num-active-seqs, default max_num_seqs), not max_num_seqs.
        return len(self.running) >= self.max_num_active_reqs

    @property
    def has_prefill_in_running(self) -> bool:
        """Check if any requests in the running queue are prefills

        When there are ongoing prefill requests in the running queue,
        new prefill requests are blocks and ongoing decode requests
        are held back from the base scheduler.

        Returns:
            True if any requests in the running queue is in prefill
            phase, False otherwise.
        """
        return any(
            self._is_prefill_request(req)
            and not self._is_bench_last_token_recompute(req)
            for req in self.running
        )

    def _is_bench_last_token_recompute(self, request: Request) -> bool:
        """Report whether a request's only prompt work is the decode-bench last-token recompute.

        The decode-bench connector reports the whole prompt as external KV, so a request that
        returns from its pull recomputes only its final token. Compare against ``num_tokens``,
        not ``num_prompt_tokens``: a preempted request keeps its generated tokens, so one
        prompt token short of the prompt is not its tail.
        ``_apply_padding_and_log_stats`` runs that token as decode, so it can share a step with
        the running decodes. Given a step of its own, it stalls every running decode for a step.

        Args:
            request: The request to check.

        Returns:
            True when the decode-bench connector is active and one token is left.
        """
        return (
            self._is_decode_bench_connector
            and request.num_computed_tokens == request.num_tokens - 1
        )

    def _admissible_waiters_are_async_kv_pulls(self) -> bool:
        """Report whether every waiter the base scheduler could admit is a pure KV pull.

        A pure pull schedules no local prefill work. The holdback exists so a prefill can own the
        batch alone, so skipping it is only safe when the admitted request runs no forward pass.
        An empty queue qualifies.

        Returns:
            True when every admissible waiter is a pure asynchronous KV pull.
        """
        return all(self._is_async_kv_pull(request) for request in self.waiting)

    def _is_async_kv_pull(self, request: Request) -> bool:
        """Return True when the base scheduler admits ``request`` as a pure KV pull.

        ``load_kv_async`` decides that, but the base scheduler computes it from
        ``connector.get_num_new_matched_tokens`` after this point, so read the request's declared
        intent instead: both NIXL schedulers return ``load_async=True`` exactly when
        ``do_remote_prefill`` is set and the remaining pull count is above zero. The one-token
        margin covers the connector's sliding-window decode path, which decrements that count and
        falls back at zero.

        Conservative by design: any doubt gives False and the caller keeps the holdback, which is
        always correct and only slower.
        """
        if request.skip_reading_prefix_cache:
            # No external tokens load (for example with prompt_logprobs): a real prefill.
            return False
        if self._is_decode_bench_connector:
            # The decode-bench connector pulls a fresh prompt asynchronously, and a request
            # back from its pull recomputes only its last token as decode. Neither runs a
            # prefill, so neither needs the decodes held back. A preempted request is not
            # pulled again (the connector already filled it) and runs a real prefill.
            fresh_pull = request.num_computed_tokens == 0 and not getattr(
                request, "num_preemptions", 0
            )
            return bool(fresh_pull or self._is_bench_last_token_recompute(request))
        transfer_params = request.kv_transfer_params
        if not transfer_params or not transfer_params.get("do_remote_prefill", False):
            return False
        # Count the tokens the same way the connector does, from the token ids rather than
        # from num_prompt_tokens. A prompt_embeds request has no token ids, so
        # num_prompt_tokens is the embed count while the connector sees zero and returns
        # load_async=False, which is a real prefill and does need the holdback.
        prompt_token_ids = request.prompt_token_ids
        if not prompt_token_ids:
            return False
        return len(prompt_token_ids) - request.num_computed_tokens > 1

    def _is_prefill_request(self, request: Request) -> bool:
        """Check if a request is in prefill phase.

        A request is in prefill if it hasn't finished processing all prompt tokens.
        This is independent of which queue (waiting/running) it's in.

        Args:
            request: The request to check.

        Returns:
            True if request is in prefill phase, False if in decode phase.
        """
        return request.num_computed_tokens < self._prefill_end(request)

    def _prefill_end(self, request: Request) -> int:
        """Return the token count that the prefill of ``request`` computes.

        A new request prefills its prompt. A preempted request resumes with a
        prefill of its prompt and of every token that it generated before the
        preemption. The model runner also uses this end. So a resumed chunk
        after the prompt is a prefill and not a decode.

        The next input of a streaming session adds prompt tokens after the
        recorded end. Then the prompt is the end until the next admission
        records the end again.

        Args:
            request: The request to check.

        Returns:
            The prefill end of the last admission of ``request``, or its prompt
            length when the prompt is longer.

        Example:
            >>> scheduler._prefill_end(request)  # doctest: +SKIP
            833
        """
        return max(
            request.num_prompt_tokens,
            self._resumed_prefill_end.get(request.request_id, 0),
        )

    def _record_resumed_prefill_ends(self, scheduler_output: "SchedulerOutput") -> None:
        """Record the prefill end of each request that this step resumes.

        The base scheduler resumes a preempted request with all of its tokens.
        Model Runner V2 receives it as a new request. The V1 runner receives it
        in ``resumed_req_ids``.
        """
        resumed = [new_req.req_id for new_req in scheduler_output.scheduled_new_reqs]
        cached = scheduler_output.scheduled_cached_reqs
        if cached is not None:
            resumed.extend(cached.resumed_req_ids or ())
        for req_id in resumed:
            request = self.requests.get(req_id)
            if request is not None and request.num_preemptions:
                self._resumed_prefill_end[req_id] = request.num_tokens

    def _kv_in_use(self) -> int:
        """Requests currently pinning KV blocks against the worst-case cap
        (_max_kv_concurrent): those in the running batch plus any producers
        parked in the send-lane awaiting their NIXL handoff."""
        return len(self.running) + len(self._pending_kv_send)

    def _kv_in_use_for_admission(self) -> int:
        """Return the KV holders that a new admission must count.

        This is ``_kv_in_use()`` plus each request in ``kv_holding_waiting``.
        An asynchronous KV load holds its blocks there until the transfer is
        complete, and then it decodes. Without this count, a KV consumer
        admits more requests than the cap, and their decodes can preempt a
        running request. A paused streaming session also keeps its blocks in
        ``kv_holding_waiting``. Its next input can grow it to max_model_len,
        and the base scheduler admits that input without can_schedule().

        Use this count only to admit a new request. A finished load already
        holds its blocks, so its move into ``running`` adds no KV. If the move
        counts the loads, the loads alone can fill the cap with no request
        running, and the engine stops.

        Returns:
            The number of requests that hold KV blocks or load them.

        Example:
            >>> scheduler._kv_in_use_for_admission()  # doctest: +SKIP
            1
        """
        return self._kv_in_use() + len(self.kv_holding_waiting)

    def _track_failed_kv_allocations(self) -> None:
        """Record each failed KV block allocation of the base scheduler.

        ``KVCacheManager.allocate_slots`` returns None when the free blocks
        cannot hold the request. The base scheduler then stops the admission or
        preempts a request. The wrapper records the request and the blocks that
        the main pool did not have. ``schedule()`` reads the record after the
        base call.

        The wrappers are on this scheduler's manager and coordinator instances
        only. They are not a global patch of vLLM. The base scheduler sets
        ``kv_cache_manager`` once in ``__init__``. If code replaces the manager
        later, ``schedule()`` calls this method again, so the new manager is
        also tracked. A manager or a coordinator that this scheduler wraps
        already keeps its wrapper, for example when code puts back the first
        manager.

        Example:
            >>> scheduler._track_failed_kv_allocations()  # doctest: +SKIP
        """
        manager = getattr(self, "kv_cache_manager", None)
        allocate_slots = getattr(manager, "allocate_slots", None)
        if allocate_slots is None:
            return
        self._tracked_kv_cache_manager = manager
        self._track_kv_block_counts(getattr(manager, "coordinator", None))
        if getattr(allocate_slots, _KV_TRACKER_OWNER, None) is self:
            return

        def tracked_allocate_slots(request, *args, **kwargs):
            self._last_kv_block_count = None
            blocks = allocate_slots(request, *args, **kwargs)
            if blocks is None:
                self._failed_kv_allocation = (
                    request,
                    self._main_pool_shortfall(manager, request, kwargs),
                )
            return blocks

        setattr(tracked_allocate_slots, _KV_TRACKER_OWNER, self)
        manager.allocate_slots = tracked_allocate_slots

    def _track_kv_block_counts(self, coordinator) -> None:
        """Record the last block count of the KV cache coordinator.

        ``allocate_slots`` gets the block count of the request from
        ``coordinator.get_num_blocks_to_allocate()``. Then it compares the
        count with the free blocks, and it returns None when the free blocks
        are too few. So the last count before a refusal is the refused count.

        Args:
            coordinator: The coordinator of the tracked KV cache manager.

        Example:
            >>> scheduler._track_kv_block_counts(manager.coordinator)  # doctest: +SKIP
        """
        count_blocks = getattr(coordinator, "get_num_blocks_to_allocate", None)
        if (
            count_blocks is None
            or getattr(count_blocks, _KV_TRACKER_OWNER, None) is self
        ):
            return

        def counted_get_num_blocks_to_allocate(*args, **kwargs) -> int:
            count = count_blocks(*args, **kwargs)
            self._last_kv_block_count = count
            # In allocate_slots, only the full-sequence check sets this argument.
            self._last_kv_count_is_full_sequence = bool(
                kwargs.get("apply_admission_cap", False)
            )
            return count

        setattr(counted_get_num_blocks_to_allocate, _KV_TRACKER_OWNER, self)
        coordinator.get_num_blocks_to_allocate = counted_get_num_blocks_to_allocate

    def _main_pool_shortfall(
        self, manager, request: Request, allocate_kwargs: dict
    ) -> int | None:
        """Return the blocks that the main pool did not have for a failed allocation.

        ``allocate_slots`` refuses a request when the coordinator count, plus
        the watermark and the reserved blocks, is more than the free blocks of
        the main pool. This method adds the same terms. The full-sequence check
        of ``allocate_slots`` does not keep the reserved blocks free. So this
        method adds the reserved blocks only when the check of the new tokens
        refused the request.

        Args:
            manager: The KV cache manager that refused the allocation.
            request: The refused request.
            allocate_kwargs: The keyword arguments of the refused call.

        Returns:
            The missing blocks, or None when the count does not explain the
            refusal. For example, a count that is larger than the main pool
            can come from another pool.

        Example:
            >>> scheduler._main_pool_shortfall(manager, request, {})  # doctest: +SKIP
            7
        """
        count = self._last_kv_block_count
        pool = manager.block_pool
        if count is None or count > pool.num_gpu_blocks:
            return None
        watermark = 0
        # allocate_slots applies the watermark only in this case.
        if allocate_kwargs.get("has_scheduled_reqs", True) and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            watermark = getattr(manager, "watermark_blocks", 0)
        reserved = 0
        if not self._last_kv_count_is_full_sequence:
            reserved = allocate_kwargs.get("reserved_blocks", 0)
        shortfall = count + watermark + reserved - pool.get_num_free_blocks()
        return shortfall if shortfall > 0 else None

    def _free_kv_blocks(self) -> tuple[int, ...]:
        """Return the free block count of the main pool and of the state pool.

        Returns:
            One count for each block pool. The state pool count is present only
            when the recurrent-state groups have their own pool.

        Example:
            >>> scheduler._free_kv_blocks()  # doctest: +SKIP
            (16,)
        """
        pools = [self.kv_cache_manager.block_pool]
        # The compact state pool, when the scheduler has one, is a second pool.
        state_pool = getattr(self, "_state_pool", None)
        if state_pool is not None:
            pools.append(state_pool)
        return tuple(pool.get_num_free_blocks() for pool in pools)

    def _note_prefill_refusal(
        self, running_holdback: list[Request], scheduler_output: "SchedulerOutput"
    ) -> None:
        """Record a prefill step that the KV cache stopped, and the need of the prefill.

        A prefill step hides the running decodes. When the base scheduler cannot
        allocate KV blocks for the prefill, it schedules nothing. It can also
        preempt the prefill, because the prefill is the only request it sees. The
        hidden decodes hold the blocks that the prefill needs, and they free
        blocks only when they run. If each step hides them again, no request
        makes progress and the engine loops on empty steps.

        The need has one free block count for each pool of ``_free_kv_blocks()``.
        The need of the main pool is its free count after the base call, plus
        the shortfall of the refused allocation. If the base scheduler preempts
        the prefill, that free count includes the blocks of the prefill. The
        need then covers the prefill up to the end of the refused chunk, not
        only the refused chunk.

        When the coordinator count does not explain the refusal, the shortfall
        is not known. The need is then one more free block in each pool. This
        is a conservative need: a retry can be refused again, but each retry
        comes after a running request frees blocks.

        Args:
            running_holdback: The running requests that this step hid.
            scheduler_output: The output of the base scheduler call.

        Example:
            >>> scheduler._note_prefill_refusal(running_holdback, output)  # doctest: +SKIP
        """
        failed = self._failed_kv_allocation
        if not (
            failed is not None
            and running_holdback
            and scheduler_output.total_num_scheduled_tokens == 0
        ):
            return
        request, shortfall = failed
        free = self._free_kv_blocks()
        if shortfall is None:
            need = tuple(blocks + 1 for blocks in free)
        else:
            # The main pool explains the refusal. The other pools need no more
            # free blocks.
            need = (free[0] + shortfall,) + (0,) * (len(free) - 1)
        self._refused_prefill = request
        self._refused_prefill_need = need
        if not self._prefill_refusal_warned:
            logger.warning(
                "Prefill deferred: the KV cache has too few free blocks for the "
                "next prefill. The %d running requests continue until they free "
                "enough blocks. To increase concurrency, %s",
                len(running_holdback),
                _kv_capacity_guidance(),
            )
            self._prefill_refusal_warned = True
        else:
            logger.debug(
                "Prefill deferred: request %s needs %s free KV blocks, and %s "
                "are free.",
                request.request_id,
                need,
                free,
            )

    def _prefill_waits_for_kv_blocks(self) -> bool:
        """Report whether a prefill that the KV cache stopped must still wait.

        A refused prefill waits while all of these conditions are true:

        - A request runs. With no running request, no hidden request holds the
          blocks. So the prefill does not wait, and it never waits forever.
        - The refused request is still in a waiting state. An abort or a finish
          of the refused request ends the wait.
        - A block pool has fewer free blocks than the need that
          ``_note_prefill_refusal()`` recorded. With fewer free blocks, the base
          scheduler refuses the prefill again, and the step is empty.

        For example, a refused prefill needs 18 free blocks and 2 are free. A
        decode finishes and frees 5 blocks. The prefill still waits, because 7
        blocks are free. It runs after the free blocks reach 18.

        This method also clears the refusal when it returns False. A later call
        in the same step then returns False too, so the admission check and the
        prefill start check of one step always agree.

        Returns:
            True when the next step must run the running requests and admit no
            prefill.

        Example:
            >>> scheduler._prefill_waits_for_kv_blocks()  # doctest: +SKIP
            False
        """
        need = self._refused_prefill_need
        if need is None:
            return False
        request = self._refused_prefill
        if (
            self.running
            and request is not None
            and request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            and any(free < blocks for free, blocks in zip(self._free_kv_blocks(), need))
        ):
            return True
        self._refused_prefill = None
        self._refused_prefill_need = None
        return False

    def _init_kv_admission_by_len(
        self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
    ) -> None:
        """Turn on the KV admission by request length if the KV pool supports it.

        The rule counts the blocks of each KV cache group for the largest length
        of a request. This count is correct for full attention layers only. A
        pool with another type of group keeps the default rule.

        Example:
            >>> # On by default for Qwen3.5; VLLM_NEURON_BACKEND_KV_ADMIT_BY_REQUEST_LEN=1
            >>> # forces it for another model. The scheduler logs
            >>> # "KV admission by request length: on".
        """
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        # Use the exact type. A subclass of FullAttentionSpec can keep a
        # different count of blocks for each token.
        def is_full_attention(spec) -> bool:
            inner = getattr(spec, "kv_cache_specs", None)
            if isinstance(inner, dict):
                return bool(inner) and all(
                    type(s) is FullAttentionSpec for s in inner.values()
                )
            return type(spec) is FullAttentionSpec

        groups = kv_cache_config.kv_cache_groups
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        if (
            not groups
            or dcp_size > 1
            or not all(is_full_attention(g.kv_cache_spec) for g in groups)
        ):
            logger.warning(
                "KV admission by request length is not available for this KV "
                "pool (groups: %s, decode context parallel size: %d). The "
                "scheduler assumes max_model_len for each request.",
                [type(g.kv_cache_spec).__name__ for g in groups],
                dcp_size,
            )
            return
        self._kv_group_block_sizes = tuple(g.kv_cache_spec.block_size for g in groups)
        # One block of the pool is the null block of vLLM.
        self._kv_budget_blocks = kv_cache_config.num_blocks - 1
        self._kv_admit_by_len = True
        logger.info(
            "KV admission by request length: on. The pool has %d blocks for "
            "requests, and a request at max_model_len=%d takes %d blocks.",
            self._kv_budget_blocks,
            self.max_model_len,
            self._kv_blocks_for_tokens(self.max_model_len),
        )

    def _kv_blocks_for_tokens(self, num_tokens: int) -> int:
        """Return the KV blocks of all groups that ``num_tokens`` tokens take."""
        return sum(-(-num_tokens // bs) for bs in self._kv_group_block_sizes)

    def _kv_blocks_of(self, request: Request) -> int:
        """Return the KV blocks that a request can take before it finishes.

        A request stops at its prompt tokens plus its max_tokens, or at
        max_model_len. Thus the sum of this count over the admitted requests
        is the most blocks that they can take together. The admission keeps
        the sum in the pool, so a decode request is never preempted. Shared
        prefix blocks count for each request, so the sum is an upper limit.

        Returns:
            The count of blocks over all KV cache groups.

        Example:
            >>> # 2 groups of block size 64, prompt 2000 tokens, max_tokens 50:
            >>> # scheduler._kv_blocks_of(request)
            >>> # 66
        """
        max_tokens = request.max_tokens
        if max_tokens is None:
            max_tokens = self.max_model_len
        num_tokens = min(self.max_model_len, request.num_prompt_tokens + max_tokens)
        num_tokens += getattr(self, "num_lookahead_tokens", 0) or 0
        return self._kv_blocks_for_tokens(num_tokens)

    def _kv_blocks_in_use(self) -> int:
        """Return the largest KV block count of the requests that hold KV blocks.

        The requests are the requests in the running queue and the producers in
        the send-lane. See _kv_in_use.
        """
        held = list(self.running)
        held += [self.requests[r] for r in self._pending_kv_send if r in self.requests]
        return sum(self._kv_blocks_of(r) for r in held)

    def _kv_pool_is_full_for(self, request: Request) -> bool:
        """Return True if the KV pool cannot admit ``request`` now.

        The default rule allows floor(pool / max_model_len) requests. The rule
        by request length allows requests while the sum of their largest block
        counts fits the pool. See _kv_blocks_of.
        """
        if not getattr(self, "_kv_admit_by_len", False):
            return self._kv_in_use_for_admission() >= self._max_kv_concurrent
        # A request in kv_holding_waiting holds its blocks too (see
        # _kv_in_use_for_admission).
        need = (
            self._kv_blocks_in_use()
            + sum(self._kv_blocks_of(r) for r in self.kv_holding_waiting)
            + self._kv_blocks_of(request)
        )
        return need > self._kv_budget_blocks

    def _kv_pool_has_room_for_prefill(self) -> bool:
        """Return True if the KV pool can admit the requests in the waiting queue.

        A structured-output request can come from the skipped-waiting queue.
        Its length is not known here, so the rule by request length then
        assumes max_model_len.
        """
        if not getattr(self, "_kv_admit_by_len", False):
            return self._kv_in_use() < self._max_kv_concurrent
        need = sum(self._kv_blocks_of(r) for r in self.waiting)
        if need == 0:
            need = self._kv_blocks_for_tokens(self.max_model_len)
        return self._kv_blocks_in_use() + need <= self._kv_budget_blocks

    def _state_rows_in_use(self) -> int:
        """Recurrent state rows that requests hold now.

        3 groups of requests hold a row:

        1. A request in the running queue. The worker gives it a row for the batch.
        2. A producer parked in the send-lane. `_release_dispatched_producers` takes
           it out of the running queue to free the compute slot, but the consumer
           reads its state after that, so the row stays in use.
        3. A request in the waiting queue. On a decode engine the connector reads
           the remote state into the row of the request before the request runs.

        `schedule` calls this function inside its admission loop. The loop starts
        with an empty waiting queue and appends one request at a time, so group 3
        counts the requests that the loop admitted for this step.

        Returns:
            The count of rows in use. 0 for a model that keeps no state.

        Example:
            >>> # scheduler._state_rows_in_use()
            >>> # 1
        """
        if self._num_state_rows == 0:
            return 0
        return len(self.running) + len(self._pending_kv_send) + len(self.waiting)

    def _is_dispatched_producer(self, request: Request) -> bool:
        """A do_remote_decode producer past its (final) prefill chunk and safe to
        park: it holds KV blocks awaiting the async send but no longer needs the
        compute slot. Chunk-safe (False until the last prefill chunk is dispatched).

        Guard: a DI producer hands off after one prefill token, so the proxy sends
        max_tokens=1 (which stops it this step). A max_tokens>1 producer would NOT
        stop -- parking it strands it out of self.running forever (nothing
        re-admits it), leaking the send-lane and eventually wedging admission,
        which is worse than base (base just decodes it locally). So it is left in
        running for base to finish, and the contract breach is logged once.
        """
        kvt = request.kv_transfer_params
        if (
            kvt is None
            or not kvt.get("do_remote_decode", False)
            or self._is_prefill_request(request)
        ):
            return False
        if request.max_tokens > 1:
            if not self._warned_multitoken_producer:
                self._warned_multitoken_producer = True
                logger.warning(
                    "do_remote_decode producer request %s has max_tokens=%d (>1); "
                    "the disaggregation contract expects max_tokens=1 on the prefill "
                    "node. Not parking it in the send-lane (leaving it for base to "
                    "finish locally) to avoid a permanent send-lane leak. Check the "
                    "P/D proxy's max_tokens.",
                    request.request_id,
                    request.max_tokens,
                )
            return False
        return True

    def _release_dispatched_producers(self) -> list[str]:
        """Move fully-dispatched producers from the compute slot to the send-lane.

        Called at the end of schedule() (num_computed already advanced), so a
        producer dispatched this step frees the batch-1 slot for the next
        prefill's admission next step, while its KV blocks stay pinned (connector
        delay-free) for the in-flight NIXL send. It stays in self.requests, so
        base update_from_output still finishes it normally.

        Returns:
            The request IDs newly parked THIS call, so schedule() can publish them
            on the SchedulerOutput for a slot-stable runner to free the row.
        """
        parked: list[str] = []
        for request in list(self.running):
            if self._is_dispatched_producer(request):
                self.running.remove(request)
                self._pending_kv_send.add(request.request_id)
                parked.append(request.request_id)
        return parked

    def get_num_unfinished_requests(self) -> int:
        """Count send-lane producers as unfinished: their KV transfer is still in
        flight. Base counts only waiting + running; the lane is empty off a
        pure-producer engine, so this is a no-op there."""
        return super().get_num_unfinished_requests() + len(self._pending_kv_send)

    def _update_state(self, scheduler_output: "SchedulerOutput") -> None:
        """Update state based on scheduler output after scheduling.

        State is determined by checking if any scheduled request is in prefill
        phase using the SchedulerOutput's num_computed_tokens. This is different
        from the request.num_computed_tokens which gets incremented before
        going through model runner.

        Args:
            scheduler_output: The output from schedule().
        """
        old_state = self._state

        if len(self.waiting) == 0 and len(self.running) == 0:
            self._state = SchedulerState.IDLE
        elif scheduler_output.num_scheduled_tokens:
            # Check if any scheduled request is in prefill phase
            # Note: Need to use SchedulerOutput data which has pre-increment num_computed_tokens
            # The request.num_computed_tokens will already be incremented at this point
            has_prefill = False

            # Check new requests (NewRequestData has num_computed_tokens)
            for new_req in scheduler_output.scheduled_new_reqs:
                request = self.requests.get(new_req.req_id)
                if request is not None:
                    if new_req.num_computed_tokens < self._prefill_end(request):
                        has_prefill = True
                        break

            # Check cached requests if no prefill found yet
            if not has_prefill and scheduler_output.scheduled_cached_reqs is not None:
                cached_reqs = scheduler_output.scheduled_cached_reqs
                for i, req_id in enumerate(cached_reqs.req_ids):
                    request = self.requests.get(req_id)
                    if request is not None:
                        num_computed = cached_reqs.num_computed_tokens[i]
                        if num_computed < self._prefill_end(request):
                            has_prefill = True
                            break

            if has_prefill:
                self._state = SchedulerState.ACTIVE_PREFILL
            else:
                self._state = SchedulerState.ACTIVE_DECODE
        # else: keep previous state if nothing was scheduled

        if self._state != old_state:
            logger.debug(
                "State transition: %s -> %s",
                old_state,
                self._state,
            )

    def _fits_in_bucket(self, num_tokens: int) -> bool:
        """Check if token count fits within available buckets.

        Args:
            num_tokens: Number of tokens to check.

        Returns:
            True if tokens fit in any bucket, False otherwise.
        """
        if not self.num_batched_tokens_buckets:
            return True  # No buckets configured, allow all
        return num_tokens <= self.num_batched_tokens_buckets[-1]

    def _calculate_padded_count(self, token_count: int) -> int:
        """Calculate padded token count using bucket list.

        Finds the smallest bucket that can accommodate the token count.

        Args:
            token_count: Original number of tokens.

        Returns:
            Padded token count (from bucket list).
        """
        if token_count == 0:
            logger.warning("Request has zero tokens, skipping padding")
            return 0

        return get_bucket_for_count(token_count, self.num_batched_tokens_buckets)

    def can_schedule(self, request: Request) -> bool:
        """Admission control for scheduling requests.

        Determines if a new request can be scheduled based on:
        - Scheduler state
        - Decode batch capacity
        - Prefill batch capacity (max 1 prefill at a time)
        - KV cache concurrency cap (worst-case max_model_len per request)

        Note: We don't check bucket fit here because chunked prefill allows
        long prompts to be processed in multiple iterations. Each chunk will
        fit in a bucket. The max_model_len limit is enforced by vLLM.

        Args:
            request: The request to check.

        Returns:
            True if the new request can be scheduled, False otherwise.
        """
        # Scheduler is already running at capacity
        if self.at_capacity:
            return False

        # There is already an active prefill request in the running queue
        if self.has_prefill_in_running:
            return False

        # Check prefill batch capacity (only 1 prefill at a time)
        if len(self.waiting) >= self.max_prefills_per_batch:
            return False

        # The KV cache stopped the last prefill. Let the running requests free
        # blocks first, or the prefill step schedules nothing again.
        if self._prefill_waits_for_kv_blocks():
            return False

        # Prevent livelock: don't admit a new prefill if running requests
        # already saturate KV cache capacity at worst-case (max_model_len).
        # This is conservative — it doesn't account for prefix cache sharing
        # — but guarantees no decode-decode preemption. The opt-in rule by
        # request length uses the largest length of each request instead.
        if self._kv_pool_is_full_for(request):
            if self._kv_exhaustion_warned:
                logger.debug("Prefill deferred: the KV pool is at its admission limit.")
            elif getattr(self, "_kv_admit_by_len", False):
                logger.warning(
                    "Prefill deferred: the KV pool cannot hold the largest length "
                    "of %d running requests and the new request (%d + %d of %d "
                    "blocks). Waiting for decode requests to complete. To "
                    "increase concurrency, raise "
                    "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION or send a smaller "
                    "max_tokens.",
                    len(self.running),
                    self._kv_blocks_in_use(),
                    self._kv_blocks_of(request),
                    self._kv_budget_blocks,
                )
                self._kv_exhaustion_warned = True
            else:
                logger.warning(
                    "Prefill deferred: %d requests already holding KV at the "
                    "cache concurrency limit (%d, assuming max_model_len=%d "
                    "per request). Waiting for decode requests to complete. "
                    "To increase concurrency, %s",
                    self._kv_in_use_for_admission(),
                    self._max_kv_concurrent,
                    self.max_model_len,
                    _kv_capacity_guidance(),
                )
                self._kv_exhaustion_warned = True
            return False

        # A model with linear attention holds one recurrent state row for each
        # request, and a producer in the send-lane still holds its row. Without
        # this check the worker raises "The DeltaNet state pool holds no free
        # slot" and the request fails. Defer the request instead.
        if (
            self._num_state_rows
            and self._state_rows_in_use() >= self._usable_state_rows
        ):
            if not self._state_exhaustion_warned:
                logger.warning(
                    "Prefill deferred: %d requests hold the %d usable recurrent "
                    "state rows of %d. A request in the running queue holds one "
                    "row, and a producer that waits for a remote read also holds "
                    "one row. The pool keeps 1 more row free for the padded rows "
                    "of a decode batch. To raise the concurrency, raise "
                    "--max-num-seqs with the last entry of additional_config."
                    "neuron_config.num_seqs_buckets, or add a prefill engine.",
                    self._state_rows_in_use(),
                    self._usable_state_rows,
                    self._num_state_rows,
                )
                self._state_exhaustion_warned = True
            else:
                logger.debug(
                    "Prefill deferred: %d of %d usable recurrent state rows in use.",
                    self._state_rows_in_use(),
                    self._usable_state_rows,
                )
            return False

        return True

    @staticmethod
    def _lora_id(request: Request) -> int:
        """Return the ``lora_int_id`` of a request, or 0 for the base model."""
        lora_request = request.lora_request
        return lora_request.lora_int_id if lora_request is not None else 0

    def _running_lora_ids(self) -> set[int]:
        """Return the adapter ids of the running requests (decodes included)."""
        if getattr(self, "lora_config", None) is None:
            return set()
        return {lora_id for req in self.running if (lora_id := self._lora_id(req)) > 0}

    def _fits_lora_slots(self, request: Request, active: set[int]) -> bool:
        """Return whether admitting ``request`` keeps the distinct adapters within ``max_loras``.

        The base scheduler checks this limit only against the running requests
        it can see. A prefill step hides the running decodes from it, so without
        this check it admits a request for a new adapter while the decodes hold
        all slots, and its next decode step fails ``len(scheduled_loras) <=
        max_loras``. A refused request waits until a running adapter finishes.

        Args:
            request: The waiting request.
            active: Adapter ids that are in use or already admitted in this
                step. Updated with the adapter of ``request`` when it fits.

        Returns:
            True if the request has no adapter, uses an adapter in ``active``, or
            a slot is free.
        """
        lora_config = getattr(self, "lora_config", None)
        lora_id = self._lora_id(request) if lora_config is not None else 0
        if lora_id <= 0 or lora_id in active:
            return True
        if len(active) < lora_config.max_loras:
            active.add(lora_id)
            return True
        logger.debug(
            "Prefill deferred: LoRA adapter %d needs a slot, and %d adapters "
            "(max_loras=%d) are in use.",
            lora_id,
            len(active),
            lora_config.max_loras,
        )
        return False

    @staticmethod
    def _is_structured_output_grammar_waiter(request: Request) -> bool:
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            return True
        # The base sets WAITING when the grammar is ready, and can still skip the
        # request (no KV blocks, or a pending transfer).
        return (
            request.status == RequestStatus.WAITING
            and request.use_structured_output
            and request.num_computed_tokens == 0
        )

    def _yield_to_older_grammar_waiter(self, candidate: Request) -> None:
        """Hold back the regular waiters when the ready ``candidate`` is older.

        Without this, a steady stream of regular requests can starve the
        structured-output requests. Step 5 puts the regular waiters back in order.
        """
        if self.waiting and candidate.arrival_time < self.waiting[0].arrival_time:
            self.holdback_queue.extendleft(reversed(self.waiting))
            self.waiting.clear()

    @staticmethod
    def _grammar(request: Request):
        """Return the grammar of a request, the compile error, or None while it compiles."""
        structured_output_req = request.structured_output_request
        return structured_output_req.grammar if structured_output_req else None

    @classmethod
    def _grammar_compiled(cls, request: Request) -> bool:
        """Return True when the grammar of a grammar waiter is compiled and usable."""
        grammar = cls._grammar(request)
        return grammar is not None and not isinstance(grammar, Exception)

    @classmethod
    def _grammar_failed(cls, request: Request) -> bool:
        """Return True when the grammar compile of a request raised an error."""
        return isinstance(cls._grammar(request), Exception)

    def _grammar_waiter_ready(self, request: Request) -> bool:
        """Return True when the grammar is compiled and the KV connector lookup does not defer."""
        return self._grammar_compiled(
            request
        ) and self._deferred_waiter_ready_to_prefill([request])

    def _grammar_waiter_candidate(self, so_waiters: list[Request]) -> Request | None:
        """Return the first grammar waiter in the queue that is ready, else the first one.

        A waiter is ready when its grammar is compiled and its KV connector lookup does
        not defer. The grammar of the first waiter can become ready during the base call.
        """
        for req in so_waiters:
            if self._grammar_waiter_ready(req):
                return req
        return so_waiters[0] if so_waiters else None

    def _admissible_deferred_waiters(
        self, deferred_passthrough: list[Request]
    ) -> list[Request]:
        """Return the deferred requests the base scheduler could admit inside this
        call, bypassing can_schedule().

        That is a finished asynchronous KV load in kv_holding_waiting, which it
        promotes in the same call, or a request deferred un-blocked, e.g. by the
        offloading connector deferring its lookup while its hit chunks are being
        loaded. Either schedules prompt tokens (a local offload load covers whole
        blocks only), so it needs a prefill step and must not join a decode
        batch. Structured-output grammar waiters are counted separately; a pure
        KV consumer is left to its existing async-pull handling.

        Args:
            deferred_passthrough: the deferred requests split off ``waiting``
                that stay visible to the base scheduler.

        Returns:
            Those requests, kv_holding_waiting first.
        """
        if self._skip_decode_holdback:
            return []
        admissible = []
        for req in self.kv_holding_waiting:
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                if req.request_id in self.finished_recving_kv_req_ids:
                    admissible.append(req)
            elif not self._is_blocked_waiting_status(req.status):
                admissible.append(req)
        admissible.extend(
            req
            for req in deferred_passthrough
            if not self._is_blocked_waiting_status(req.status)
        )
        return admissible

    def _deferred_waiter_ready_to_prefill(self, admissible: list[Request]) -> bool:
        """Return whether one of ``admissible`` can use a prefill step now.

        A request whose KV connector lookup was deferred, with no transfer job
        finished since, is left out: its lookup would defer again, so a prefill
        step forced for it schedules nothing and holds the decodes back. It still
        caps a decode step (see ``schedule``), and gets a prefill step once a
        transfer job finishes.
        """
        lookups = self._connector_lookup_deferred()
        return any(
            not any(deferred(req.request_id) for deferred in lookups)
            for req in admissible
        )

    def _connector_lookup_deferred(self) -> list:
        """``lookup_deferred`` of each KV connector (or MultiConnector child) that has one."""
        if self.connector is None:
            return []
        children = getattr(self.connector, "_connectors", None) or [self.connector]
        return [
            child.lookup_deferred
            for child in children
            if callable(getattr(child, "lookup_deferred", None))
        ]

    def _should_skip_prefilling_padding_in_di(
        self, scheduler_output: "SchedulerOutput", req_id: str
    ) -> bool:
        """Skip prefill padding on the decode node in disaggregated inference.

        In DI, the decode node receives KV transfers from the prefill node.
        Padding should only be applied on the prefill node, not the decode node.

        Args:
            scheduler_output: The scheduler output to check.
            req_id: The request ID to check.

        Returns:
            True if padding should be skipped (decode node in DI), False otherwise.
        """
        request = self.requests.get(req_id)
        if request is None:
            return False
        kv_transfer_params = request.kv_transfer_params
        return (
            scheduler_output.kv_connector_metadata is not None
            and kv_transfer_params is not None
            and not kv_transfer_params.get("do_remote_decode", False)
        )

    def _apply_padding_and_log_stats(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> "SchedulerOutput":
        """Apply padding to scheduler output for the prefill request.

        Since max_prefills_per_batch=1, there's at most one prefill request.
        We determine prefill status from SchedulerOutput data (which has
        pre-increment num_computed_tokens) rather than request state.

        Populates num_scheduled_tokens_padded for the prefill request while
        keeping num_scheduled_tokens as actual (unpadded) token counts.

        Args:
            scheduler_output: Original scheduler output.

        Returns:
            Modified scheduler output with padded token counts.
        """
        # Initialize padded counts dictionary if needed
        # Use getattr/setattr since num_scheduled_tokens_padded is not part of
        # the base vLLM SchedulerOutput dataclass
        if (
            not hasattr(scheduler_output, "num_scheduled_tokens_padded")
            or getattr(scheduler_output, "num_scheduled_tokens_padded") is None
        ):
            scheduler_output.num_scheduled_tokens_padded = {}

        # Build a map of req_id -> num_computed_tokens from SchedulerOutput
        # This has the pre-increment values (before _update_after_schedule)
        req_num_computed: dict[str, int] = {}

        # From new requests
        for new_req in scheduler_output.scheduled_new_reqs:
            req_num_computed[new_req.req_id] = new_req.num_computed_tokens

        # From cached requests
        if scheduler_output.scheduled_cached_reqs is not None:
            cached_reqs = scheduler_output.scheduled_cached_reqs
            for i, req_id in enumerate(cached_reqs.req_ids):
                req_num_computed[req_id] = cached_reqs.num_computed_tokens[i]

        prefill_count = 0
        decode_count = 0
        total_padding_this_batch = 0

        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if request is None:
                continue

            # Use num_computed_tokens from SchedulerOutput (pre-increment value)
            num_computed = req_num_computed.get(req_id, request.num_computed_tokens)
            prefill_end = self._prefill_end(request)
            is_prefill = num_computed < prefill_end

            # A last-token re-compute (the prompt is already available; only
            # the final token is re-computed for sampling) is decode-shaped
            # work: classified as prefill it either mismatches the decode NEFF
            # shape on idle DP ranks or trips the separation guard below.
            # Width 1 is reclassified only for the decode-bench connector
            # (segmented prefill / regular DI 1-token re-computes stay
            # prefill). Width 1 + num_spec_tokens is reclassified for any
            # config: vLLM pads the re-compute to spec-decode width when it is
            # co-scheduled with running decodes (the lone-request padding
            # from vLLM 0.30 #55126 is undone in _drop_lone_spec_padding), so
            # the prefill classification always violates the guard.
            if is_prefill and num_computed == prefill_end - 1:
                if (num_tokens == 1 and self._is_decode_bench_connector) or (
                    self.num_spec_tokens > 0 and num_tokens == 1 + self.num_spec_tokens
                ):
                    is_prefill = False
                    logger.debug(
                        "Last-token re-compute for request %s: treating as "
                        "decode (num_tokens=%d, num_computed=%d)",
                        req_id,
                        num_tokens,
                        num_computed,
                    )

            if is_prefill:
                # Skip padding on decode node in DI setting
                if self._should_skip_prefilling_padding_in_di(scheduler_output, req_id):
                    decode_count += 1
                    scheduler_output.num_scheduled_tokens_padded[req_id] = num_tokens
                    logger.debug(
                        "DI decode node: skipping padding for prefill request %s",
                        req_id,
                    )
                    continue

                prefill_count += 1
                padded_tokens = self._calculate_padded_count(num_tokens)
                padding_added = padded_tokens - num_tokens

                # Store padded count separately
                scheduler_output.num_scheduled_tokens_padded[req_id] = padded_tokens

                # Observe padded token count metric
                bucket_name = f"prefill_s{padded_tokens}"
                NUM_BATCHED_TOKENS_PADDING.labels(
                    model_name=self.model_name,
                    bucket_name=bucket_name,
                ).observe(padded_tokens)

                # Track statistics
                self.total_padding_tokens += padding_added
                self.total_scheduled_tokens += num_tokens
                total_padding_this_batch += padding_added

                # Log padding info
                if num_tokens > 0:
                    overhead_pct = (padding_added / num_tokens) * 100
                    logger.debug(
                        "PADDING: Prefill request %s: %d -> %d tokens "
                        "(+%d padding, %.1f%% overhead)",
                        req_id,
                        num_tokens,
                        padded_tokens,
                        padding_added,
                        overhead_pct,
                    )
            else:
                decode_count += 1
                scheduler_output.num_scheduled_tokens_padded[req_id] = num_tokens
                logger.debug(
                    "Decode request %s: %d tokens (no padding)", req_id, num_tokens
                )

        # Log batch summary
        if prefill_count > 0 and total_padding_this_batch > 0:
            original_total = sum(
                num_tokens
                for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items()
                if self.requests.get(req_id)
                and req_num_computed.get(req_id, 0)
                < self._prefill_end(self.requests[req_id])
            )
            if original_total > 0:
                batch_overhead_pct = (total_padding_this_batch / original_total) * 100
                logger.debug(
                    "Batch padding summary: %d prefill reqs, "
                    "%d padding tokens (%.1f%% overhead)",
                    prefill_count,
                    total_padding_this_batch,
                    batch_overhead_pct,
                )

        # Observe padded batch size metric for decode
        if decode_count > 0:
            padded_batch_size = get_bucket_for_count(
                decode_count, self.num_seqs_buckets
            )
            bucket_name = f"decode_b{padded_batch_size}"
            NUM_SEQS_PADDING.labels(
                model_name=self.model_name,
                bucket_name=bucket_name,
            ).observe(decode_count)

        # Safety check: Neuron requires prefill and decode to be separate
        if prefill_count > 0 and decode_count > 0:
            raise RuntimeError(
                f"Neuron constraint violated: Mixed prefill ({prefill_count}) "
                f"and decode ({decode_count}) in the same batch. This indicates a bug "
                "in the scheduling logic."
            )

        # Log cumulative statistics periodically
        if self.log_stats and self.total_scheduled_tokens > 0:
            overhead = (self.total_padding_tokens / self.total_scheduled_tokens) * 100
            logger.debug(
                "Cumulative padding overhead: %d / %d = %.2f%%",
                self.total_padding_tokens,
                self.total_scheduled_tokens,
                overhead,
            )

        return scheduler_output

    def schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        """Schedule requests with prefill/decode separation and bucket padding.

        Flow:
        1. Move all waiting requests to holdback queue
        2. Selectively restore based on can_schedule() (includes KV capacity check)
        3. Separate prefill and decode based on state
        4. Delegate to parent scheduler
        5. Restore queues
        6. Apply bucket padding to prefill request
        7. Attach grammar bitmask for structured outputs
        8. Update state

        Args:
            throttle_prefills: DP prefill-balancing hint from the engine core;
                forwarded unchanged to the base scheduler.

        Returns:
            SchedulerOutput with padded token counts for prefill requests.
        """
        if self.kv_cache_manager is not self._tracked_kv_cache_manager:
            # Code replaced the KV cache manager. Track the new one.
            self._track_failed_kv_allocations()
        logger.debug(
            "schedule() called in state %s (waiting=%d, kv_holding_waiting=%d, "
            "deferred=%d, running=%d)",
            self._state,
            len(self.waiting),
            len(self.kv_holding_waiting),
            len(self.deferred_waiting),
            len(self.running),
        )

        # Step 1: Move all waiting to holdback queue (preserving priority).
        # KV-block holders (e.g. remote-KV loads) sit in kv_holding_waiting and stay
        # visible to the base. Other deferred requests stay in self.waiting; split
        # them off: grammar waiters go through step 3.5, and every other deferred
        # request (connector undecided, LoRA cap, stale output) stays visible to the
        # base without taking the prefill slot.
        #
        # A waiter that would need a LoRA slot while all max_loras adapters are in
        # use goes to lora_blocked: hidden from the base for this step (a prefill
        # step hides the running decodes, and the base would admit it past
        # max_loras), not counted as a pending prefill, and restored at the front
        # of waiting in step 5. The waiters behind it are still considered.
        so_waiters: list[Request] = []
        deferred_passthrough: list[Request] = []
        lora_blocked: list[Request] = []
        active_loras = self._running_lora_ids()
        # A paused base does not scan self.waiting. So it admits no request from that
        # queue, and it marks no failed grammar.
        admits_waiting = self.pause_state == PauseState.UNPAUSED
        while self.waiting:
            req = self.waiting.popleft()
            if self._is_structured_output_grammar_waiter(req):
                if self._grammar_failed(req):
                    # The base marks a failed compile only when its waiting scan gets
                    # to the request, and the step-3 caps can stop the scan first.
                    # So mark it here, as an unpaused base does. update_from_output()
                    # then ends it with the error. It takes no prefill slot.
                    if admits_waiting:
                        self.grammar_compile_error_reqs.add(req.request_id)
                    deferred_passthrough.append(req)
                # Check a copy, so a grammar waiter takes no slot from the regular
                # waiters. Step 3.5 shows it only in a step with no other prefill.
                elif self._fits_lora_slots(req, set(active_loras)):
                    so_waiters.append(req)
                else:
                    lora_blocked.append(req)
            elif req in self.deferred_waiting:
                if self._fits_lora_slots(req, active_loras):
                    deferred_passthrough.append(req)
                else:
                    lora_blocked.append(req)
            else:
                self.holdback_queue.append(req)

        # Step 2: Selectively restore based on can_schedule(). Skip a waiter that
        # only lacks a LoRA slot, so it does not block the waiters behind it.
        while self.holdback_queue:
            req = self.holdback_queue[0]
            if not self.can_schedule(req):
                # Stop to preserve priority order
                break
            self.holdback_queue.popleft()
            if self._fits_lora_slots(req, active_loras):
                self.waiting.append(req)
            else:
                lora_blocked.append(req)

        # Step 3: Separate prefill/decode. Upstream can promote ready
        # structured-output grammar requests in this step.
        # Step 3.5 shows the base at most one grammar waiter.
        so_candidate = self._grammar_waiter_candidate(so_waiters)
        has_structured_output_waiting = so_candidate is not None
        has_ready_structured_output_waiting = (
            so_candidate is not None and self._grammar_waiter_ready(so_candidate)
        )
        # Do this before the branch choice, so the branch sees the waiters the base gets.
        if admits_waiting and has_ready_structured_output_waiting:
            self._yield_to_older_grammar_waiter(so_candidate)
        # On a pure KV consumer, a grammar waiter can be a KV pull. A pull runs no
        # prefill, so the decodes need no holdback.
        so_candidate_is_kv_pull = (
            self._skip_decode_holdback
            and so_candidate is not None
            and self._is_async_kv_pull(so_candidate)
        )
        # A paused base admits no request from self.waiting, so only the KV-holding
        # waiters stay admissible then.
        admissible_deferred = self._admissible_deferred_waiters(
            deferred_passthrough if admits_waiting else []
        )
        num_deferred = len(so_waiters) + len(deferred_passthrough)
        # Do not hide the running requests for a prefill that a paused base will
        # not schedule.
        has_prefill_waiting = (
            admits_waiting
            and (bool(self.waiting) or has_ready_structured_output_waiting)
        ) or self._deferred_waiter_ready_to_prefill(admissible_deferred)
        # Deferred requests the base scheduler may admit inside this call
        # without passing can_schedule().
        cap_deferred_admission = has_structured_output_waiting or bool(
            admissible_deferred
        )
        can_start_prefill = (
            has_prefill_waiting
            and not self.at_capacity
            and not self.has_prefill_in_running
            and self._kv_pool_has_room_for_prefill()
            and not self._prefill_waits_for_kv_blocks()
        )
        running_holdback: list[Request] = []
        max_num_running_reqs_override: int | None = None
        if self.has_prefill_in_running:
            # 3.1 Ongoing prefill segments in running queue - hide decode requests
            running_holdback = [
                req for req in self.running if not self._is_prefill_request(req)
            ]
            self.running = [
                req for req in self.running if self._is_prefill_request(req)
            ]
            if cap_deferred_admission:
                max_num_running_reqs_override = len(self.running)
            logger.debug(
                "Scheduling prefill step: keeping %d prefill in running, "
                "hiding %d decode, %d in waiting, %d deferred, "
                "%d in holdback",
                len(self.running),
                len(running_holdback),
                len(self.waiting),
                num_deferred,
                len(self.holdback_queue),
            )
        elif (
            can_start_prefill
            and self._skip_decode_holdback
            and (not has_structured_output_waiting or so_candidate_is_kv_pull)
            and self._admissible_waiters_are_async_kv_pulls()
        ):
            # Take no holdback: every admissible waiter is a pure asynchronous KV pull, which
            # the base scheduler parks with zero tokens, so hiding the decodes would cost them
            # a step for nothing. ``running_holdback`` keeps its empty default, so the capacity
            # decrement is a no-op and the restore concatenates an empty list.
            logger.debug(
                "Scheduling decode step with an async KV pull: %d decode request(s), "
                "%d waiting, no holdback",
                len(self.running),
                len(self.waiting),
            )
        elif can_start_prefill:
            # 3.2 New requests waiting for prefill - hide decode requests
            running_holdback = self.running
            self.running = []
            if cap_deferred_admission:
                available_slots = max(
                    0, self.max_num_active_reqs - len(running_holdback)
                )
                max_num_running_reqs_override = min(
                    self.max_prefills_per_batch,
                    available_slots,
                )
            logger.debug(
                "Scheduling prefill step: %s request(s), "
                "%s deferred request(s), holding back %s waiting, %s running, "
                "temporary max running=%s",
                len(self.waiting),
                num_deferred,
                len(self.holdback_queue),
                len(running_holdback),
                max_num_running_reqs_override,
            )
        else:
            # 3.3 No prefill requests - no need to hide decodes
            if (
                (admits_waiting and has_ready_structured_output_waiting)
                or admissible_deferred
            ) and len(self.running) < self.max_num_active_reqs:
                # Prevent ready SO waiters and admissible deferred waiters from
                # admitting a prefill into a decode batch after the Neuron
                # pre-check. A paused base admits no SO waiter, so do not cap it
                # for one then.
                max_num_running_reqs_override = len(self.running)
            logger.debug(
                "Scheduling decode step: scheduling %d decode request(s), "
                "waiting=%d, deferred=%d, prefill_waiting=%s, "
                "structured_output_waiting=%s, temporary max running=%s",
                len(self.running),
                len(self.waiting),
                num_deferred,
                has_prefill_waiting,
                has_structured_output_waiting,
                max_num_running_reqs_override,
            )

        # Step 3.5: Cap the structured-output grammar waiters the base scheduler
        # can see to ensure <= 1 prefill per batch.
        #
        # Gated on has_structured_output_waiting (computed above): when there are
        # no SO grammar waiters this is a no-op, so we skip the drain/re-add
        # entirely and leave the common non-SO path (and waiting order)
        # untouched.
        skipped_holdback: list[Request] = []
        visible_so: list[Request] = []
        if has_structured_output_waiting:
            # Show the candidate next to running decodes only when it is a KV pull.
            # A grammar can become ready during the base call, and Neuron cannot
            # mix a prefill with decodes in one batch.
            # The base scheduler admits the shown candidate without can_schedule().
            # So count the KV holders as can_schedule() does, the hidden decodes too.
            can_admit = (
                admits_waiting
                and (not self.running or so_candidate_is_kv_pull)
                and len(self.waiting) < self.max_prefills_per_batch
                and not self.at_capacity
                and not self.has_prefill_in_running
                and self._kv_in_use_for_admission() + len(running_holdback)
                < self._max_kv_concurrent
            )
            for req in so_waiters:
                if can_admit and req is so_candidate:
                    visible_so.append(req)
                else:
                    skipped_holdback.append(req)
        # Deferred waiters stay visible to the base ahead of the regular waiters.
        # The policy is FCFS (enforced in __init__), so waiting is a deque;
        # extendleft reverses, so feed it reversed.
        self.waiting.extendleft(reversed(visible_so + deferred_passthrough))

        # Step 4: Delegate to parent scheduler (sync or async)
        # The base admits waiting requests against max_num_active_reqs but
        # asserts len(running) <= max_num_running_reqs, so lower both.
        original_max_num_running_reqs = self.max_num_running_reqs
        original_max_num_active_reqs = self.max_num_active_reqs
        if max_num_running_reqs_override is not None:
            self.max_num_running_reqs = max_num_running_reqs_override
            self.max_num_active_reqs = min(
                original_max_num_active_reqs, max_num_running_reqs_override
            )
        else:
            # Reduce capacity by hidden requests so base scheduler doesn't
            # over-admit. Without this, the base scheduler sees self.running
            # == [] and admits up to the cap from waiting; step 5 then restores
            # the hidden decodes and the total exceeds the cap, tripping
            # `assert len(self.running) <= self.max_num_running_reqs`.
            # finally: both caps persist on the instance, so a raise from
            # _call_base_schedule must not leave them permanently decremented.
            hidden_count = len(running_holdback)
            if hidden_count > 0:
                self.max_num_running_reqs -= hidden_count
                self.max_num_active_reqs -= hidden_count
        self._failed_kv_allocation = None
        try:
            scheduler_output = self._call_base_schedule(throttle_prefills)
        finally:
            self.max_num_running_reqs = original_max_num_running_reqs
            self.max_num_active_reqs = original_max_num_active_reqs
        self._note_prefill_refusal(running_holdback, scheduler_output)
        self._record_resumed_prefill_ends(scheduler_output)
        if getattr(self, "_dn_snapshots", None) is not None:
            self._attach_deltanet_snapshot_ops(scheduler_output)

        # Step 5: Restore holdbacks
        self.running = self.running + running_holdback
        while self.holdback_queue:
            self.waiting.append(self.holdback_queue.popleft())
        # Put the grammar waiters back at the front, in their queue order. A
        # preemption can put a request in front of the shown waiter, so look for it
        # in the whole queue.
        if skipped_holdback:
            restored = skipped_holdback
            if visible_so and visible_so[0] in self.waiting:
                self.waiting.remove(visible_so[0])
                restored = so_waiters
            self.waiting.extendleft(reversed(restored))
        # Restore the waiters without a LoRA slot first in line, in their order.
        if lora_blocked:
            self.waiting.extendleft(reversed(lora_blocked))

        # Check if we can add JF tokens to requests (assuming we're in decode phase).
        is_jf_compatible = (
            not scheduler_output.scheduled_new_reqs and self.max_jump_forward_tokens > 0
        )
        if is_jf_compatible:
            self._inject_jump_forward_tokens(scheduler_output)

        # Step 6: Apply padding to prefill request
        scheduler_output = self._apply_padding_and_log_stats(scheduler_output)

        # Step 7: Attach grammar bitmask for structured outputs
        # Rows = logit rows (SO reqs + spec), NOT prompt tokens / prefill bucket
        # TODO: Consider upstreaming via SamplingMetadata instead of SchedulerOutput
        # With async scheduling, the engine gets the bitmask after it dispatches the
        # step and passes it to sample_tokens.
        if not self.scheduler_config.async_scheduling:
            grammar_output = self.get_grammar_bitmask(scheduler_output)
            if (
                grammar_output is not None
                and grammar_output.grammar_bitmask is not None
            ):
                scheduler_output._grammar_bitmask = grammar_output.grammar_bitmask
                scheduler_output._structured_output_request_ids = (
                    grammar_output.structured_output_request_ids
                )
                logger.debug(
                    "[SO] scheduler: attached bitmask ids=%s bitmask_shape=%s",
                    grammar_output.structured_output_request_ids,
                    grammar_output.grammar_bitmask.shape,
                )

        # Step 8: Update states
        self._update_state(scheduler_output)

        # Prefill-async pipeline: a producer whose prefill is now fully dispatched
        # no longer needs the batch-1 compute slot -- park it in the send-lane so
        # the next schedule() can admit the next prefill during this one's device
        # exec and NIXL send. Publish the parked IDs on the SchedulerOutput (custom
        # field, as with num_scheduled_tokens_padded): a parked request emits no
        # finished_req_ids, so a slot-stable runner needs this signal to free the row.
        # The V1 runner ignores it, already evicting unscheduled rows every step.
        if self._pure_producer:
            scheduler_output.parked_producer_req_ids = (
                self._release_dispatched_producers()
            )

        return scheduler_output

    def _call_base_schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        """Delegate to base vllm Scheduler. Override for async behavior."""
        return Scheduler.schedule(self, throttle_prefills)

    def _drop_lone_spec_padding(self, scheduler_output: "SchedulerOutput") -> None:
        """Undo #55126 padding when no running request is scheduled.

        Runs before the counts advance. With running decodes in the step the
        padding is the 0.29 behaviour and is kept.
        """
        spec = scheduler_output.scheduled_spec_decode_tokens
        if self.num_spec_tokens <= 0 or not spec:
            return
        cached = scheduler_output.scheduled_cached_reqs
        if any(rid not in cached.resumed_req_ids for rid in cached.req_ids):
            return
        width = 1 + self.num_spec_tokens
        for req_id, draft_ids in list(spec.items()):
            if any(t != -1 for t in draft_ids):
                continue
            if scheduler_output.num_scheduled_tokens.get(req_id) != width:
                continue
            scheduler_output.num_scheduled_tokens[req_id] = 1
            scheduler_output.total_num_scheduled_tokens -= len(draft_ids)
            del spec[req_id]

    def _update_after_schedule(self, scheduler_output: "SchedulerOutput") -> None:
        self._drop_lone_spec_padding(scheduler_output)
        super()._update_after_schedule(scheduler_output)

    def _inject_jump_forward_tokens(self, scheduler_output: "SchedulerOutput") -> None:
        """Update requests with JF tokens and advance grammar FSM so
        that we sample the next token correctly with the JF NEFF."""
        if not self._pending_jf_tokens:
            return

        # Reset this request's JF tokens to empty
        scheduler_output._jf_decode_tokens = {}

        # The JF graph gives every row of the step 1 + max_jump_forward_tokens
        # tokens, and the decode attention places them in the last positions
        # of the row's KV window, after its cached prefix. The window holds at
        # least max_model_len positions. A row whose cached prefix reaches into
        # those positions would lose part of it, so a step with such a row
        # runs without JF tokens. Drop the JF tokens of the scheduled requests:
        # the grammar accepts this step's sampled token, and update_from_output
        # computes new JF tokens after it.
        row_width = 1 + self.max_jump_forward_tokens
        for req_id, num_scheduled in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.num_computed_tokens - num_scheduled + row_width
                > self.max_model_len
            ):
                for scheduled_req_id in scheduler_output.num_scheduled_tokens:
                    self._pending_jf_tokens.pop(scheduled_req_id, None)
                return

        for req_id in list(scheduler_output.num_scheduled_tokens.keys()):
            if req_id not in self._pending_jf_tokens:
                continue

            # Take the min(len(jf_tokens[req]), self.max_jump_forward_tokens)
            # JF tokens for this req.
            jf_tokens = self._pending_jf_tokens.pop(req_id)[
                : self.max_jump_forward_tokens
            ]
            if not jf_tokens:
                continue

            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue

            # Check if we can fit JF tokens in remaining slots,
            # after accounting for the to-be-sampled token.
            allowed = self._jf_slots_available(request)
            if allowed <= 0:
                continue
            if allowed < len(jf_tokens):
                logger.info(
                    "JF: req=%s trimming jump span %d -> %d to fit KV/"
                    "max_model_len headroom.",
                    req_id,
                    len(jf_tokens),
                    allowed,
                )
                jf_tokens = jf_tokens[:allowed]

            # Advance the grammar FSM by the JF tokens
            # so we can properly sample the next token
            if self._grammar_constrains_now(request):
                so_req = request.structured_output_request
                grammar = so_req.grammar if so_req is not None else None
                if grammar is not None and not grammar.is_terminated():
                    prev_processed = grammar.num_processed_tokens
                    if not grammar.accept_tokens(req_id, jf_tokens):
                        # rollback on prev accepted so we don't mess up future FSM bitmasks
                        accepted = grammar.num_processed_tokens - prev_processed
                        if accepted > 0:
                            grammar.rollback(accepted)
                        logger.error(
                            "JF: grammar rejected its own jump tokens %s for "
                            "req=%s — skipping JF injection this step.",
                            jf_tokens,
                            req_id,
                        )
                        continue

            # Set the JF tokens we must processed for this request.
            # Advance request params such as (total) scheduled tokens
            # and compute tokens.
            scheduler_output._jf_decode_tokens[req_id] = jf_tokens
            scheduler_output.num_scheduled_tokens[req_id] += len(jf_tokens)
            scheduler_output.total_num_scheduled_tokens += len(jf_tokens)
            request.num_computed_tokens += len(jf_tokens)
            # update_from_output subtracts the scheduled count, JF tokens
            # included, from the in-flight count. Without this the count goes
            # negative, and the KV manager then treats tokens as processed
            # that are not and frees sliding-window blocks still in use.
            request.num_in_flight_tokens += len(jf_tokens)

            # JF statistics logging
            self._jf_total_injections += 1
            self._jf_total_tokens_injected += len(jf_tokens)
            avg = self._jf_total_tokens_injected / self._jf_total_injections
            logger.info(
                "Jump-forward: req=%s injecting %d tokens (avg=%.1f, total_inj=%d)",
                req_id,
                len(jf_tokens),
                avg,
                self._jf_total_injections,
            )

    def _compute_jump_forward_tokens(
        self, grammar, tokenizer, output_token_ids: list[int]
    ) -> list[int]:
        """Tokenize the jump forward string returned by xgrammar."""
        matcher = grammar.matcher
        jf_string = matcher.find_jump_forward_string()
        if not jf_string:
            return []

        old_decoded = tokenizer.decode(output_token_ids, skip_special_tokens=True)
        new_decoded = old_decoded + jf_string
        new_output_ids = tokenizer.encode(new_decoded, add_special_tokens=False)

        if len(new_output_ids) <= len(output_token_ids):
            return []

        # If the old and new prefix (after retokenization) have the same token
        # sequence, then we can just accept the newly generated tokens.
        # If not, naively tokenize the JF string.
        if new_output_ids[: len(output_token_ids)] != output_token_ids:
            token_ids = tokenizer.encode(jf_string, add_special_tokens=False)
        else:
            token_ids = new_output_ids[len(output_token_ids) :]

        return token_ids

    def _jf_slots_available(self, request) -> int:
        """Compute the number of slots we can use for JF tokens."""
        num_computed = request.num_computed_tokens
        managers = self.kv_cache_manager.coordinator.single_type_managers

        group_headroom = None
        for manager in managers:
            blocks = manager.req_to_blocks.get(request.request_id)
            if not blocks:
                # No blocks tracked for this group → no tail to ride in.
                return 0
            # -1 for the actual sampled token
            headroom = len(blocks) * manager.block_size - num_computed - 1
            if group_headroom is None or headroom < group_headroom:
                group_headroom = headroom

        if group_headroom is None:
            group_headroom = 0

        # Reserve one token of max_model_len headroom for
        # the truly-sampled token.
        model_len_headroom = self.max_model_len - num_computed - 1
        return max(0, min(group_headroom, model_len_headroom))


class NeuronAsyncScheduler(NeuronScheduler, AsyncScheduler):
    """
    Async Neuron scheduler combining:
    - NeuronScheduler: Neuron-specific scheduling (holdback, prefill/decode separation, padding)
    - AsyncScheduler: Output placeholders, async token handling
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: "MultiModalRegistry | None" = None,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            hash_block_size=hash_block_size,
            mm_registry=mm_registry,
            include_finished_set=include_finished_set,
            log_stats=log_stats,
        )

    def _call_base_schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        """Override to use AsyncScheduler.schedule() instead of Scheduler.schedule().

        NeuronScheduler.schedule() calls this method to delegate to the base scheduler.
        For async scheduling, we need AsyncScheduler's behavior.
        """
        return AsyncScheduler.schedule(self, throttle_prefills)

    def _update_after_schedule(self, scheduler_output: "SchedulerOutput") -> None:
        """Override to suppress spec-token placeholders near max_model_len.

        ``AsyncScheduler._update_after_schedule`` unconditionally sets
        ``request.spec_token_ids = [-1] * num_spec_tokens`` so the next
        scheduling step reserves ``1 + num_spec`` slots per request. Near
        ``max_model_len``, the scheduler's own trim logic
        (``num_new = min(1 + num_spec, max_model_len - 1 - num_computed)``)
        then produces partial shapes (e.g. 3 or 2 tokens instead of 4).
        Those partial shapes trigger a recompile against the target NEFF
        that was only warmed for the full ``1 + num_spec`` bucket.

        On Neuron the draft NEFF is a single compiled graph with fixed
        input shape, so we can't vary draft count per request. The clean
        transition is: near max_model_len, stop proposing drafts entirely
        and fall through to the non-spec target NEFF (which is warmed at
        ``decode_b{bs}_s1``). We signal "no drafts next step" by clearing
        ``spec_token_ids`` instead of setting placeholders, whenever the
        next step's full spec bucket wouldn't fit within max_model_len.

        Engine-core-side note: ``post_step`` only calls
        ``update_draft_token_ids`` when async scheduling is disabled
        (see ``vllm/v1/engine/core.py``). So the worker's
        ``take_draft_token_ids`` value is never propagated to the scheduler
        in async mode; the placeholder must be gated here instead.
        """
        # Advance num_computed_tokens via the plain Scheduler path, skipping
        # AsyncScheduler's unconditional placeholder injection.
        self._drop_lone_spec_padding(scheduler_output)
        Scheduler._update_after_schedule(self, scheduler_output)

        # Re-apply AsyncScheduler's bookkeeping. The placeholder-count
        # increment (``+= 1 + cur_num_spec_tokens``) is required for both
        # spec and non-spec async paths — ``_update_request_with_output``
        # decrements it once per emitted token, so skipping the increment
        # would assert-fail. The spec-only logic (sticky disable near
        # max_model_len, ``spec_token_ids`` placeholder injection) is
        # gated on ``num_spec_tokens > 0``.
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # Scheduler trims when `num_new = min(1 + num_spec, max_model_len - 1 - num_computed)`
        # falls below `1 + num_spec`. To avoid trim: `num_computed <= max_model_len - 2 - num_spec`.
        # Note: `num_computed` can TEMPORARILY go back down when
        # `update_from_output` applies rejection correction from an
        # in-flight step. That can make a previously-disabled spec
        # placeholder re-enable, producing positions that regress into
        # slots already written by later steps. We keep a sticky
        # ``_async_spec_disabled`` flag per request to prevent that
        # oscillation: once disabled, stays disabled for the rest of the
        # request's lifetime.
        # Extra margin (another 1+num_spec) so we transition to non-spec
        # before the last "safe" spec step. In async mode, the spec→non-spec
        # transition step fires the fallback path in the worker because the
        # previous step's sampled-token future has shape [bs, num_spec+1]
        # while the current non-spec input_ids is [bs]. That fallback
        # materializes async output and rebuilds inputs — but reads
        # input_ids from positions still reflecting the scheduler's
        # OPTIMISTIC num_computed_tokens (off by the previous step's
        # rejections). Transitioning earlier avoids the last spec step,
        # which tends to have heavy rejection near max_model_len.
        is_spec = self.num_spec_tokens > 0
        safe_num_computed = (
            self.max_model_len - 3 - 2 * self.num_spec_tokens if is_spec else 0
        )
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue

            scheduler_output.pending_structured_output_tokens |= (
                request.use_structured_output and request.num_output_placeholders > 0
            )
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += 1 + cur_num_spec_tokens
            if not is_spec:
                continue
            # Sticky: once disabled for this request, stay disabled.
            disabled = getattr(request, "_async_spec_disabled", False)
            if not disabled and request.num_computed_tokens > safe_num_computed:
                disabled = True
                request._async_spec_disabled = True
            if disabled:
                request.spec_token_ids = []
            else:
                request.spec_token_ids = self._spec_token_placeholders
