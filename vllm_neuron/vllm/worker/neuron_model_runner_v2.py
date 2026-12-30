# SPDX-License-Identifier: Apache-2.0
"""Provide the standalone V2 Neuron model runner.

Own one :class:`NeuronRequestState` and implement model loading, KV-cache
setup, warmup, execution, asynchronous output, and scheduler-driven request
lifecycle without importing or subclassing the V1 runner.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import io
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import fields as dc_fields
from dataclasses import replace as dc_replace

from typing import NamedTuple

import numpy as np
import torch

from libtorch_neuronx_lite.compile.capture_backend import CaptureComplete
from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

from vllm_neuron import envs
from vllm_neuron.metrics import (
    MODEL_LOAD_SIZE,
    MODEL_LOAD_TIME,
    NEFF_EXECUTION_COUNT,
)
from vllm_neuron.nn.split_sampling import SplitSamplingMixin
from vllm_neuron.snapshot.runner_hook import (
    SnapshotRunnerHook,
    check_v2_capture_config,
)
from vllm_neuron.utils.neuron_utils import model_forward_context
from vllm_neuron.vllm.kv_connector import neuron_offloading_connector
from vllm_neuron.vllm.lora.manager import NeuronLoRAManager
from vllm_neuron.vllm.lora.model import (
    LoRAModelConfig,
    apply_lora_to_model,
    check_lora_sharding,
)
from vllm_neuron.vllm.lora.validation import (
    build_lora_model_config,
    validate_lora_config,
)
from vllm.lora.request import LoRARequest

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    LogprobsLists,
    ModelRunnerOutput,
)
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)

from .neuron_forward_adapter import (
    PAD_TOKEN,
    NeuronForwardAdapter,
    NeuronPoolingForwardAdapter,
    NeuronSplitSamplerAdapter,
    _reinterpret_uint32_as_int32,
    build_attention_metadata,
)
from .neuron_input_build import (
    NULL_BLOCK_ID,
    NeuronModelInput,
    build_flat_positions,
    build_kernel_block_rows,
    build_lora_adapter_ids,
    build_logit_mask,
    build_token_bitmask,
    build_prefill_linear_idx,
    build_slot_mapping,
    build_swa_kernel_block_rows,
    compute_swa_num_blocks,
    gather_block_rows_raw,
)
from .neuron_request_state import (
    NO_LOGPROBS,
    NeuronRequestState,
    _sampling_row,
    block_row_width,
)
from .v2.ec_connector import NeuronECConnector, get_ec_connector, reinstate_is_embed
from .v2.mm.encoder_cache import NeuronEncoderCache, build_encoder_cache
from .v2.mm.encoder_runner import NeuronEncoderRunner, build_encoder_neuron_config
from .v2.mm.rope import NeuronRopeState, get_rope_state
from .v2.model_states.prompt_embeds import NeuronPromptEmbedsState
from .v2.spec_decode import init_speculator
from .v2.spec_decode.drafter import NO_DRAFT_TOKEN
from .v2.spec_decode.positions import verify_positions_and_slot_mapping
from .v2.spec_decode.verify_adapter import VERIFY_TOKEN_DTYPE, NeuronSpecVerifyAdapter
from .v2.stateless_decode import (
    SAMPLING_PARAM_COLUMNS,
    DecodeRowPlan,
    StatelessDecodeState,
    lm_head_dp_mask_send_buffer,
)

logger = logging.getLogger(__name__)

# Mutation graphs share the default 32-request native queue with model graphs.
# Bound each batch and complete its remainder before recurrent readers submit.
_KV_CACHE_COPY_DRAIN_INTERVAL = 8
# Largest page-copy bucket. Each graph gathers several pages per ID, so the cap
# bounds the scratch memory and the number of warmup graphs. A step with more
# mutations runs several passes.
_KV_CACHE_COPY_MAX_BUCKET = 64


class _DebugLogitRow(NamedTuple):
    logit_row: int
    batch_idx: int
    position_id: int


class _PendingDebugLogits(NamedTuple):
    # Counts debug captures, not model steps; steps without captured rows do
    # not advance it.
    capture_index: int
    rows: tuple[_DebugLogitRow, ...]
    # The requests that write their last allowed logit in this capture. The
    # writer adds one done file for each. Build the list here, not in the
    # writer: an async read can run later, after the request leaves the state.
    final_req_ids: tuple[str, ...]
    # A jump-forward step only: the forced-token count of each written row, in
    # row order. The writer publishes it as the JF sidecar of the step.
    jf_widths: tuple[int, ...] = ()


class _SpecDebugLogitRow(NamedTuple):
    output_row: int
    batch_idx: int
    # Position of the last logit inside the token budget of the request.
    last_position_id: int
    req_id: str


class _PendingSpecDebugLogits(NamedTuple):
    """Debug-logit rows of a speculative step, before the emitted counts.

    A verify row emits one to ``K + 1`` tokens, known only when the output is
    read. The rows and the capture index are built then. ``positions`` holds
    the position of every sampled token: host values for prefill, the device
    positions of the verify graph for verify.
    """

    rows: tuple[_SpecDebugLogitRow, ...]
    positions: Sequence[int] | torch.Tensor


class _PendingStep(NamedTuple):
    """Carry output-formatting state from execution to sampling.

    Apply the committed state bundle during execution rather than carrying it
    here. With split sampling, the sampler graph of the step applies it instead.
    Keep host validity for sampled rows and a mutable one-shot completion
    fence for the quarantine ledger.

    Attributes:
        req_ids: Submitted request IDs in output order.
        sampled_future: Device future containing sampled tokens. With split
            sampling, it is None until the sampler graph of the step runs
            (``_run_split_step``).
        valid_rows: Host flags for real sampled rows. Mark padding and
            nonfinal prefill chunks false.
        completed: Mutable completion fence set after output materialization.
        debug_logits: Optional deferred debug-logit output.
        kv_connector_output: Optional KV-connector output for this step, captured
            at ``post_forward`` time. Carried per step (not on the runner) so an
            overlapped next step cannot overwrite it before this step's response
            is formatted.
        spec_width: Tokens per row of a speculative verify step, ``K + 1``
            or ``1``, else zero.
        split_inputs: With split sampling, the logits and the model input of the
            forward graph until its sampler graph runs, else None.
        jf_width: Tokens per row of a jump-forward decode step, else zero.
            Such a step samples one token per row, so it has one logit row
            per output row.
    """

    req_ids: list[str]
    sampled_future: torch.Tensor | None
    valid_rows: tuple[bool, ...]
    completed: dict
    debug_logits: _PendingDebugLogits | _PendingSpecDebugLogits | None
    gathered_logits_future: torch.Tensor | None
    num_logprobs_by_row: tuple[int, ...]
    kv_connector_output: object | None
    spec_width: int = 0
    split_inputs: tuple[torch.Tensor, NeuronModelInput] | None = None
    jf_width: int = 0
    vocab_size: int | None = None


class _PendingPoolingStep(NamedTuple):
    """Carry one pooling step from execution to output.

    Attributes:
        req_ids: Submitted request IDs in output order.
        hidden_states: Device future containing the ``[T, H]`` hidden states.
        slots: The request-state slot of each request.
        num_scheduled_tokens: The tokens scheduled for each request.
        num_computed_tokens: The tokens computed before this step.
        prompt_lens: The prompt length of each request.
        completed: Mutable completion fence set after the readback.
        kv_connector_output: Optional KV-connector output for this step.
    """

    req_ids: list[str]
    hidden_states: torch.Tensor
    slots: np.ndarray
    num_scheduled_tokens: np.ndarray
    num_computed_tokens: np.ndarray
    prompt_lens: np.ndarray
    completed: dict
    kv_connector_output: object | None


# The action for an output row that holds a token the graph cannot emit. The
# key is the row kind: a speculative verify row or a jump-forward row.
_INVALID_ROW_ACTIONS = {
    "verify": (
        "To serve without the verify step, remove the speculative configuration."
    ),
    "jump-forward": (
        "To serve without the jump-forward step, set max_jump_forward_tokens to "
        "0 in neuron_config."
    ),
}


def _trim_verify_sampled(
    sampled_tokens,
    valid_rows,
    num_submitted,
    width,
    vocab_size=None,
    row_kind="verify",
):
    """Trim fixed-stride verify rows into per-request token lists.

    Row ``i`` owns ``sampled_tokens[i * width : (i + 1) * width]``. The emitted
    tokens are the leading nonnegative entries; the graph fills the rest with
    ``-1``. Invalid rows emit ``[]``. A jump-forward row has the same layout.

    Args:
        sampled_tokens (Sequence[int]): Materialized ``[R * width]`` rows.
        valid_rows (Sequence[bool]): Host validity flag for each graph row.
        num_submitted (int): Number of real submitted request rows.
        width (int): Tokens per row, ``K + 1`` for a verify row.
        vocab_size (int | None): Size of the vocabulary, or None when it is not
            known. With a value, an emitted token outside ``[0, vocab_size)``
            raises. A value below ``-1`` always raises.
        row_kind (str): ``"verify"`` or ``"jump-forward"``. The error message
            names this row kind.

    Returns:
        list[list[int]]: One emitted-token list per submitted request.

    Raises:
        RuntimeError: If a valid row holds a token that the graph cannot emit.

    Example:
        >>> _trim_verify_sampled([5, 6, -1, 7, -1, -1], [True, False], 2, 3)
        [[5, 6], []]
    """
    out = []
    for i in range(num_submitted):
        tokens = []
        if valid_rows[i]:
            row = sampled_tokens[i * width : (i + 1) * width]
            for position, token in enumerate(row):
                token = int(token)
                if token < -1:
                    problem = (
                        "A row holds only token IDs and the -1 fill value after "
                        "the last emitted token."
                    )
                elif vocab_size is not None and token >= vocab_size:
                    problem = (
                        f"The token is outside the vocabulary of {vocab_size} tokens."
                    )
                else:
                    problem = None
                if problem is not None:
                    raise RuntimeError(
                        f"{row_kind.capitalize()} row {i} holds token {token} at "
                        f"position {position}. {problem} The device output of "
                        f"the {row_kind} step is not valid. "
                        f"{_INVALID_ROW_ACTIONS[row_kind]} Then report the "
                        "error with the model and the server configuration."
                    )
                if token < 0:
                    break
                tokens.append(token)
        out.append(tokens)
    return out


def _trim_sampled(sampled_tokens, valid_rows, num_submitted):
    """Trim padded sampled rows into per-request token lists.

    Emit ``[token]`` for each valid submitted row and ``[]`` for a submitted
    nonfinal prefill row. Drop rows beyond ``num_submitted``.

    Args:
        sampled_tokens (Sequence[int]): Materialized sampled rows.
        valid_rows (Sequence[bool]): Host validity flag for each graph row.
        num_submitted (int): Number of real submitted request rows.

    Returns:
        list[list[int]]: One sampled-token list per submitted request.
    """
    return [
        [int(sampled_tokens[i])] if valid_rows[i] else [] for i in range(num_submitted)
    ]


def _debug_batch_idx(req_id: str, row: int) -> int:
    """Return the prompt index that a debug-logit reader keys a request by.

    Take the last or second-to-last integer field of the request ID, else the
    output row.

    Example:
        >>> _debug_batch_idx("cmpl-abc-3-0", 1)
        3
    """
    parts = req_id.split("-")
    for index in (-2, -1):
        try:
            return int(parts[index])
        except (IndexError, ValueError):
            pass
    return row


def _synthetic_acceptance_rates(speculative_config) -> list[float] | None:
    """Return the acceptance rates of synthetic rejection sampling.

    vLLM resolves ``synthetic_acceptance_length`` into per-position
    unconditional rates. The verify graph draws one coin for each row and
    compares it with these rates (see ``synthetic_accept``).

    Args:
        speculative_config: The vLLM speculative configuration, or ``None``.

    Returns:
        ``K`` unconditional rates, or ``None`` when the method is not
        ``"synthetic"``.

    Raises:
        ValueError: If the method is ``"synthetic"`` and the configuration
            has no rates.

    Example:
        >>> from types import SimpleNamespace
        >>> _synthetic_acceptance_rates(SimpleNamespace(
        ...     rejection_sample_method="synthetic",
        ...     synthetic_acceptance_rates=[0.8, 0.4, 0.2]))
        [0.8, 0.4, 0.2]
    """
    if (
        getattr(speculative_config, "rejection_sample_method", "standard")
        != "synthetic"
    ):
        return None
    rates = getattr(speculative_config, "synthetic_acceptance_rates", None)
    if not rates:
        raise ValueError(
            "rejection_sample_method='synthetic' requires "
            f"synthetic_acceptance_rates; got {rates!r}."
        )
    return [float(rate) for rate in rates]


def _trim_step_output(pending: _PendingStep, sampled_tokens) -> list[list[int]]:
    """Trim one materialized step, plain, verify or jump-forward, into token lists.

    A jump-forward row has the fixed-stride layout of a verify row: its
    emitted tokens are the leading nonnegative entries.
    """
    row_width = pending.spec_width or pending.jf_width
    if row_width:
        return _trim_verify_sampled(
            sampled_tokens,
            pending.valid_rows,
            len(pending.req_ids),
            row_width,
            vocab_size=pending.vocab_size,
            row_kind="verify" if pending.spec_width else "jump-forward",
        )
    return _trim_sampled(sampled_tokens, pending.valid_rows, len(pending.req_ids))


# Torch runs on one CPU thread in a worker, where the host logprobs of 16 rows of a
# 152k vocab take about 10 ms. The step output waits for them (and with structured
# outputs under async scheduling, the next grammar bitmask too), so the rows are
# scored on a few threads.
_HOST_LOGPROBS_THREADS = 8
# A part of more than 8 rows is slower: 128 rows of a 152k vocab on 8 threads take
# 50 ms in parts of 16 rows and 24 ms in parts of 8 rows.
_HOST_LOGPROBS_ROWS_PER_PART = 8


def _host_logprobs_thread_count() -> int:
    """Return the threads of the host logprobs build (1: no pool).

    Other workers can share the CPUs of this worker, so the build takes at most
    one in eight of them.

    Example:
        >>> 1 <= _host_logprobs_thread_count() <= _HOST_LOGPROBS_THREADS
        True
    """
    return max(1, min(_HOST_LOGPROBS_THREADS, len(os.sched_getaffinity(0)) // 8))


def _build_sampled_token_logprobs(
    logits: torch.Tensor,
    logit_rows: list[int],
    sampled_token_ids: torch.Tensor,
    output_row_indices: list[int],
    max_num_logprobs: int,
    num_output_rows: int,
    logprobs_mode: str,
    pool: concurrent.futures.ThreadPoolExecutor | None = None,
    num_threads: int = 1,
) -> LogprobsLists:
    """Build sampled-token log-probability results in output order.

    Args:
        logits (torch.Tensor): Logits of the step.
        logit_rows (list[int]): Row of ``logits`` for each scored token. Each
            part reads its own rows, so the rows are not copied on one thread.
        sampled_token_ids (torch.Tensor): Sampled token ID for each scored token.
        output_row_indices (list[int]): Output row of each scored token.
        max_num_logprobs (int): Maximum number of candidates requested per row.
        num_output_rows (int): Number of request rows in the output.
        logprobs_mode (str): Requested log-probability format.
        pool: Threads that score the parts of the rows, or None to score the
            parts in order. Each row is scored on its own, so the parts do not
            change the result.
        num_threads (int): The threads of ``pool``. The rows are split into at
            least this many parts, and into parts of at most
            ``_HOST_LOGPROBS_ROWS_PER_PART`` rows, also without a pool.

    Returns:
        LogprobsLists: Log-probability lists aligned with the output rows.

    Raises:
        RuntimeError: If ``logprobs_mode`` is unsupported.
    """
    if logprobs_mode not in ("raw_logprobs", "raw_logits"):
        raise RuntimeError(
            f"MRv2 sampled-token scores do not support {logprobs_mode!r}"
        )

    def score(rows: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        token_scores = logits[logit_rows[rows]].to(torch.float32)
        if logprobs_mode == "raw_logprobs":
            token_scores = token_scores.log_softmax(dim=-1)
        # Sampler.gather_logprobs of vLLM in eager ops: its compiled rank count
        # fails when pool threads compile it at the same time.
        token_ids = sampled_token_ids[rows].unsqueeze(-1)
        top_scores, top_ids = torch.topk(token_scores, max_num_logprobs, dim=-1)
        sampled_scores = token_scores.gather(-1, token_ids)
        return (
            torch.cat((token_ids, top_ids), dim=1).to(torch.int32).numpy(),
            torch.cat((sampled_scores, top_scores), dim=1).numpy(),
            (token_scores >= sampled_scores).sum(-1).numpy(),
        )

    num_rows = len(output_row_indices)
    num_parts = max(
        min(num_threads, num_rows) if pool is not None else 1,
        -(-num_rows // _HOST_LOGPROBS_ROWS_PER_PART),
    )
    bounds = np.linspace(0, num_rows, num_parts + 1).astype(int)
    parts = [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]
    scores = pool.map(score, parts) if pool and len(parts) > 1 else map(score, parts)

    output_width = max_num_logprobs + 1
    output_token_ids = np.zeros((num_output_rows, output_width), dtype=np.int32)
    output_token_scores = np.zeros((num_output_rows, output_width), dtype=np.float32)
    sampled_token_ranks = np.zeros(num_output_rows, dtype=np.int64)
    for part, (token_ids, token_scores, ranks) in zip(parts, scores):
        output_rows = output_row_indices[part]
        output_token_ids[output_rows] = token_ids
        output_token_scores[output_rows] = token_scores
        sampled_token_ranks[output_rows] = ranks
    return LogprobsLists(
        output_token_ids,
        output_token_scores,
        sampled_token_ranks,
        None,
    )


def _check_epd_footprint(model: torch.nn.Module) -> None:
    """Log the weight bytes of each tower and check them against the EPD role.

    An encoder-only (VE) pool builds only the encoder tower, and a
    language-only (PD) pool builds only the language model. A wrong
    construction flag still loads the other tower, which leaves less HBM for
    the caches, so raise. Forked from ``NeuronModelRunner.load_model``. The
    encoder tower is ``visual`` for Qwen3-VL and ``audio_tower`` for
    Qwen3-ASR.

    Args:
        model: The loaded model.

    Raises:
        ValueError: If a VE pool loaded language-model weights, or a PD pool
            loaded encoder weights.

    Example:
        >>> _check_epd_footprint(model)  # doctest: +SKIP
    """
    inner = getattr(model, "_model", model)
    if not hasattr(inner, "mm_encoder_only"):
        return

    def _bytes(attr: str) -> int:
        module = getattr(inner, attr, None)
        if module is None:
            return 0
        return sum(p.nbytes for p in module.parameters())

    encoder_bytes = _bytes("visual") + _bytes("audio_tower")
    lm_bytes = _bytes("language_model")
    logger.info(
        "EPD footprint: mm_encoder_only=%s mm_language_model_only=%s "
        "encoder_param_bytes=%d language_model_param_bytes=%d",
        inner.mm_encoder_only,
        inner.mm_language_model_only,
        encoder_bytes,
        lm_bytes,
    )
    if inner.mm_encoder_only and lm_bytes > 0:
        raise ValueError(
            f"The encoder-only (VE) pool loaded language-model weights "
            f"({lm_bytes} bytes). Check the mm_encoder_only construction flag."
        )
    if inner.mm_language_model_only and encoder_bytes > 0:
        raise ValueError(
            f"The language-only (PD) pool loaded encoder weights "
            f"({encoder_bytes} bytes). Check the mm_language_model_only "
            "construction flag."
        )


class _AsyncNeuronModelRunnerOutput(AsyncModelRunnerOutput):
    """Defer materialization of an asynchronous sampled-token future.

    Let ``get_output`` perform the only device-to-host synchronization, trim
    rows with host validity, set the completion fence, and return the response
    output. Cache the result so each instance reads its future once.
    """

    def __init__(self, runner, pending: _PendingStep) -> None:
        self._runner = runner
        self._pending = pending
        self._lock = threading.Lock()
        self._output: ModelRunnerOutput | None = None
        # Orders nrta KV offload copies after this output's readback.
        self._readback_gate = neuron_offloading_connector.READBACK_GATE
        self._readback_seq = self._readback_gate.note_created()

    def get_output(self) -> ModelRunnerOutput:
        # The output-rank async-copy thread may already be materializing this future when the worker
        # main thread reaches a new-request join and drains it on every TP rank. Serialize those callers
        # and cache the host result so the device future is read exactly once.
        with self._lock:
            if self._output is None:
                pending = self._pending
                sampled_tokens = pending.sampled_future.reshape(-1).cpu().tolist()
                token_lists = _trim_step_output(pending, sampled_tokens)
                logprobs = self._runner._materialize_gathered_logits(
                    pending, token_lists
                )
                pending.completed["done"] = (
                    True  # completion fence (future materialized)
                )
                self._output = self._runner.get_output(
                    pending.req_ids,
                    token_lists,
                    logprobs=logprobs,
                    kv_connector_output=pending.kv_connector_output,
                )
                self._readback_gate.note_readback(self._readback_seq)
            assert self._output is not None, (
                "async output materialization completed without producing "
                "a ModelRunnerOutput"
            )
            return self._output


class NeuronModelRunnerV2:
    """Run a slot-stable scheduler lifecycle with one request-state owner."""

    # Speculative-decoding state, set by __init__ for a speculative config:
    # the speculator, the draft K, the per-slot draft buffer that the verify
    # graph reads, the compiled draft graph and its capture sidecar, a
    # keepalive for the last submitted draft-graph output, and the request IDs
    # of the last step. The class defaults keep runners that tests build
    # without __init__ on the plain path.
    _speculator = None
    _num_spec_tokens = 0
    _draft_by_slot = None
    _draft_adapter = None
    _draft_capture_model = None
    _submitted_draft_keepalive = None
    _spec_last_req_ids: tuple = ()
    # Set by __init__ from neuron_config.enable_structured_outputs. When set,
    # every target graph takes a logit_mask input, unless split sampling applies.
    _enable_structured_outputs = False
    # Split sampling, set by load_model (see _init_split_sampling).
    _split_sampling = False
    _split_sampler_adapter = None
    # The inputs and outputs of the last sampler graph, kept until the next one.
    _submitted_sampler_keepalive = None
    # Multi-LoRA state, set by __init__ and load_model. The class defaults keep
    # runners that tests build without __init__ on the path without LoRA.
    lora_config = None
    lora_enabled = False
    lora_manager = None
    # Accepted recurrent page IDs of each slot, set by initialize_kv_cache.
    # The class default keeps runners that tests build without __init__ on
    # the path without recurrent state.
    _recurrent_read_pages_by_group: tuple = ()
    # Zero accepted-page tensors that each warmup graph binds, by cache group.
    _warmup_recurrent_pages: dict | None = None

    def __init__(self, vllm_config, device) -> None:
        """Initialize standalone runner state from the vLLM configuration.

        Read dimensions and feature settings directly without sharing the V1
        runner's construction path.

        Args:
            vllm_config (VllmConfig): Engine and model configuration.
            device (torch.device): Device used for model execution and state.
        """
        self.vllm_config = vllm_config
        self.device = device

        # The worker does not run the platform config hook, so make the
        # long-video sharding settings current here, before the encoder cache
        # sizes itself from the processor's per-item token limit.
        from vllm_neuron.utils.video_sharding import configure_video_sharding

        configure_video_sharding(vllm_config)

        model_config = vllm_config.model_config
        scheduler_config = vllm_config.scheduler_config
        cache_config = vllm_config.cache_config

        self.max_num_reqs = scheduler_config.max_num_seqs
        self.max_model_len = model_config.max_model_len
        self.use_async_scheduling = getattr(scheduler_config, "async_scheduling", True)
        # A pure KV producer (prefill-only node) hands every request to a remote decoder
        # once its prefill finishes, so no later step here reads that request's sampled
        # token or device state. kv_both decodes locally and is not a pure producer.
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        self._pure_producer = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_producer
            and not kv_transfer_config.is_kv_consumer
        )
        # Request-state rows. A pure producer, and a runner with speculative
        # decoding, keep one spare row so the next request can be admitted while the
        # previous request's graph is still running and its row is quarantined: a
        # speculative admission does not join the in-flight step either. Scheduling
        # limits and decode buckets stay at max_num_reqs. The spare row also keeps
        # at least two slots, which speculative decoding needs: with a single slot
        # the compiled verify graph of a model with a sliding-window KV-cache group
        # computes the sliding-window layers wrong on the device (Neuron compiler
        # defect NCC-9824).
        speculative = getattr(vllm_config, "speculative_config", None) is not None
        self._state_capacity = self.max_num_reqs + int(
            self._pure_producer or speculative
        )

        self.max_num_batched_tokens = min(
            scheduler_config.max_num_batched_tokens, self.max_model_len
        )
        # Decode-context parallelism (DCP): each rank of the DCP group stores one
        # block_size run of every dcp * block_size virtual block of a request's KV.
        # The runner gives every rank the full token sequence; only the slot
        # mapping and the block rows are per-rank (see _cp_rank).
        self._dcp_size = int(
            getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1)
        )
        self._cp_rank_value: int | None = None
        self.neuron_config = self._build_neuron_config()
        self._check_decode_context_length_buckets_dp()
        self.num_batched_tokens_buckets = list(
            self.neuron_config.num_batched_tokens_buckets
        )
        self.num_seqs_buckets = list(self.neuron_config.num_seqs_buckets)
        self.prefill_token_capacity = max(self.num_batched_tokens_buckets)
        self.decode_row_capacity = max(self.num_seqs_buckets)
        segment_buckets = self.neuron_config.kv_segment_size_buckets
        self.kv_segment_size = segment_buckets[0] if segment_buckets else 0
        # The KV block sizes of the attention layers that the segmented NKI
        # kernel computes. Empty when the torch fallback computes each
        # segmented prefill. initialize_kv_cache sets the final value.
        self._segmented_kernel_block_sizes: tuple[int, ...] = ()

        # Placeholder geometry only: vLLM applies the backend block-size default after constructing
        # the worker's model runner. initialize_kv_cache replaces this from the validated per-group
        # KV specs before any request is admitted.
        block_sizes = getattr(cache_config, "block_sizes", None)
        if not block_sizes:
            block_sizes = [cache_config.block_size]
        self.block_sizes = list(block_sizes)
        # Per-group, per-decode-row-bucket trimmed block-row width for
        # sliding-window groups; replaced from the validated group specs in
        # initialize_kv_cache.
        self._swa_num_blocks: list[dict[int, int] | None] = [None] * len(
            self.block_sizes
        )
        # The same for the jump-forward decode graph.
        self._swa_num_blocks_jf: list[dict[int, int] | None] = [None] * len(
            self.block_sizes
        )
        # Sliding window per group (None for full attention); set in
        # initialize_kv_cache.
        self._group_sliding_windows: list[int | None] = [None] * len(self.block_sizes)

        # Worker-facing attribute surface.
        # The model is published only after load_model() fully succeeds.
        self.model = None
        # A pooling model runs prefill graphs only and returns pooled hidden
        # states. The pooling runner is built by load_model.
        self._is_pooling = getattr(model_config, "runner_type", "generate") == "pooling"
        self._pooling_runner = None
        self._pending_pooling: _PendingPoolingStep | None = None
        # Host buffer that the pooling hidden states are read back into. It is
        # reused across steps, so its pages are mapped once instead of on every
        # device-to-host copy.
        self._pooling_host_buffer: torch.Tensor | None = None
        # Prompt embeddings enter every prefill graph as two more operands.
        self._prompt_embeds: NeuronPromptEmbedsState | None = None
        if getattr(model_config, "enable_prompt_embeds", False):
            dtype = getattr(model_config, "dtype", None)
            self._prompt_embeds = NeuronPromptEmbedsState(
                hidden_size=model_config.get_inputs_embeds_size(),
                dtype=dtype if isinstance(dtype, torch.dtype) else torch.bfloat16,
            )
        # Multi-LoRA. The worker reads lora_enabled to decide whether LoRA is
        # on, so keep the name lora_enabled the same as on the V1 runner.
        # load_model builds the slot manager. _lora_requests holds the adapter
        # of each live request.
        self.lora_config = getattr(vllm_config, "lora_config", None)
        self.lora_enabled = self.lora_config is not None
        self.lora_manager: NeuronLoRAManager | None = None
        self._lora_requests: dict[str, LoRARequest] = {}
        # The V2 runner owns its speculator (self._speculator) and its graphs.
        # Keep the V1 drafter attributes that the worker reads at their "off"
        # values, so the worker starts no V1 drafter path.
        self.speculative_config = None
        self.drafter = None
        self.encoder_neuron_config = None
        # Async-scheduling stats.
        self._async_steps = 0
        self._sync_fallback_steps = 0
        self._admission_drain_steps = 0
        self._debug_logits_dir = self.neuron_config.debug_logits_dir
        self._emit_debug_logits = self._debug_logits_dir is not None
        self._debug_logits_capture_index = 0
        self._logprobs_mode = getattr(model_config, "logprobs_mode", "raw_logprobs")
        # Match MRv1 migration semantics: _build_neuron_config inherits the
        # vLLM model value when Neuron max_logprobs is not explicitly set.
        self._logprobs_enabled = self.neuron_config.max_logprobs != 0
        # The output rank of the engine builds the host logprobs of a step, and the
        # step output waits for them. A pool of at most 8 threads, and at most one
        # in eight of the CPUs in the affinity mask of this worker, scores the rows.
        # A cgroup CPU quota does not change this count. The pool starts its threads
        # at the first use, so the other ranks and a step without logprobs start no
        # thread. Each DP engine has its own pool, so DP16 on one host can start 128.
        self._host_logprobs_threads = _host_logprobs_thread_count()
        self._host_logprobs_pool = (
            concurrent.futures.ThreadPoolExecutor(
                self._host_logprobs_threads, thread_name_prefix="neuron-logprobs"
            )
            if self._logprobs_enabled and self._host_logprobs_threads > 1
            else None
        )
        # Structured outputs: each target graph (or with split sampling, each
        # sampler graph) applies a mask before it samples. A step without a grammar
        # bitmask passes a cached mask that allows every token, so a server
        # compiles one graph per bucket for both cases.
        self._enable_structured_outputs = self.neuron_config.enable_structured_outputs
        # Jump-forward decoding: a decode step whose scheduler output carries
        # forced tokens runs the jump-forward graph, with W tokens per row (see
        # v2/jump_forward.py). A structured-output request needs synchronous
        # scheduling, so an asynchronous server never gets forced tokens and
        # builds no jump-forward graph.
        max_jump_forward_tokens = self.neuron_config.max_jump_forward_tokens
        self._jf_width = (
            1 + max_jump_forward_tokens
            if max_jump_forward_tokens > 0 and not self.use_async_scheduling
            else 0
        )
        if max_jump_forward_tokens > 0 and getattr(model_config, "uses_mrope", False):
            raise ValueError(
                "Jump Forward decoding is not supported for M-RoPE models."
            )
        if self._jf_width:
            # The platform refuses this already (see
            # NeuronPlatform._validate_jump_forward_dp), and each rank picks
            # the jump-forward graph from its own tokens.
            if self._dp_collectives_active():
                raise ValueError(
                    "Jump-forward decoding is not supported with expert "
                    "parallelism or component data parallelism across "
                    "data-parallel ranks. Set max_jump_forward_tokens to 0."
                )
            # The jump-forward graph has multi-token decode rows like the
            # verify graph, so it keeps the same two-slot floor (NCC-9824).
            self._state_capacity = max(self._state_capacity, 2)
        self._noop_logit_masks: dict[tuple, torch.Tensor] = {}
        self._logit_mask_shard: tuple[int, int] | None = None
        # Input-snapshot capture: the shared runner hook (one capturer, built
        # lazily) installed only around serve-time forwards when enabled.
        # Fails fast on configs the V2 capture wiring cannot honor (e.g. a
        # speculative draft window) instead of silently skewing selection.
        check_v2_capture_config(vllm_config)
        self._snapshot_hook = SnapshotRunnerHook()
        # KV-cache placeholders published by initialize_kv_cache.
        self._kv_cache_config = None
        self.kv_caches: dict = {}
        self._kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
        # Storage of the carriers that a zero-only step zeroes.
        self._kv_cache_zero_storages: set[int] = set()
        # Page-copy carriers of the published cache, built at the first use.
        self._kv_cache_page_copy_layout_cache: list | None = None
        self._kv_cache_page_copy_kernels: dict = {}
        self._kv_cache_page_copy_ready_buckets: dict[int, set[int]] = {}
        # Block-table snapshot for KV-cache analysis (accuracy debugger). The
        # first get_block_tables RPC enables snapshotting; execute_model then
        # keeps a slot-indexed host copy of the block rows each step so the
        # tables survive request freeing. Zero overhead until enabled.
        self._kv_snapshot_enabled: bool = False
        self._block_table_snapshot: list | None = None
        # Composed KV connector (DI). Defaults to the shared no-op; initialize_kv_cache
        # replaces it with an ActiveKVConnector when a KV-transfer group is present (DI on). Reused
        # verbatim from upstream MRv2. The no-op makes the non-DI path inert.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        self.request_state = NeuronRequestState(
            max_num_reqs=self._state_capacity,
            max_model_len=self.max_model_len,
            vocab_size=model_config.get_vocab_size(),
            device=self.device,
            block_sizes=self.block_sizes,
            dcp_size=self._dcp_size,
        )
        # A bounded list of in-flight submitted graphs, each an
        # ``(is_complete, touched_slots)`` pair, plus the set of slots freed while an in-flight graph
        # may still touch them. A quarantined slot is withheld from ``free_indices`` until every
        # touching graph completes. No per-slot generation state is needed.
        self._inflight_graphs: list[tuple[object, set[int]]] = []
        self._quarantined_slots: set[int] = set()
        # The compiled forward adapter plus the one in-flight
        # step's output-formatting state (execute_model -> sample_tokens).
        self._forward_adapter = None
        # Giga-kernel decode runs the stateless decode graph, the model compiled
        # on its own (see v2/stateless_decode.py).
        self._stateless_decode = False
        self._stateless_decode_model = None
        self._stateless_decode_capture_model = None
        self._stateless_state: StatelessDecodeState | None = None
        self._stateless_rank_by_device: dict = {}
        self._pending_step: _PendingStep | None = None
        # Retained on EVERY TP rank. The executor consumes the wrapper only on output_rank, but a later
        # new-request prefill may not depend on the previous decode future. At that join boundary every
        # rank materializes this same previous output before admission, completing its lazy TP sampling
        # collective without adding D2H to steady decode.
        self._last_async_output: _AsyncNeuronModelRunnerOutput | None = None
        # Async wrappers superseded before their fence was set; a discarded output would
        # strand it, quarantining its slots forever. Pruned on append, so it stays bounded.
        self._superseded_async_outputs: list[_AsyncNeuronModelRunnerOutput] = []
        # Producers the scheduler parked in its send-lane on the LAST step's
        # SchedulerOutput. Applied at the start of the next step; see
        # _apply_and_capture_parked_producers for why the release is deferred.
        self._pending_parked_producer_req_ids: list[str] = []
        # Keepalive for the most recent forward output (sampled + aliased bundle) on EVERY TP rank. The
        # adapter returns an NrtaFuture whose in-flight NRT input slices must remain alive. This protects
        # the future's lifetime only; the join-boundary drain above provides cross-rank execution ordering.
        self._submitted_forward_keepalive = None
        # Threading sampled tokens through a non-aliased output forces every TP
        # rank to finish the current sampling collective before the next decode
        # begins, preventing collective-order hangs. When new requests are
        # admitted, refresh it from request state so requests with cached context
        # have the token needed to decode immediately.
        self._next_token_by_slot = torch.zeros(
            self.request_state.num_state_rows, 1, dtype=torch.int32, device=self.device
        )
        # Public attributes the worker reads unconditionally (warmup path / EC
        # path). The legacy device backend publishes the adapter capture
        # sidecar here; CPU compile and native compilation leave it unset.
        self.capture_backend_model = None
        self.encoder_capture_backend = None
        self.encoder_cache = None
        # Multimodal state (Qwen3-VL, Qwen3-ASR). The worker reads
        # encoder_neuron_config and encoder_cache to compile and warm up the
        # encoder, so publish both here. A text model keeps them None.
        self.supports_mm_inputs = bool(
            getattr(model_config, "supports_multimodal_inputs", False)
        )
        self.mm_encoder_only = False
        self.mm_language_model_only = False
        self._mm_cache: NeuronEncoderCache | None = None
        # EC transfer hooks of an EPD pool, None otherwise.
        self._ec_connector: NeuronECConnector | None = None
        # Built by load_model, because both need the loaded model.
        self._encoder_runner: NeuronEncoderRunner | None = None
        self._rope_state: NeuronRopeState | None = None
        self._compiled_encoder_attr: str | None = None
        if self.supports_mm_inputs:
            self.encoder_neuron_config = build_encoder_neuron_config(vllm_config)
            enc = self.encoder_neuron_config
            if enc is not None:
                # An EPD pool builds half of the model. A language-only pool
                # has no encoder tower, and its encoder cache holds the
                # embeddings pulled from the encoder pool. An encoder-only pool
                # runs on NeuronMMEncoderModelRunnerV2, which the worker picks.
                self.mm_encoder_only = enc.mm_encoder_only
                self.mm_language_model_only = enc.mm_language_model_only
                self._mm_cache = build_encoder_cache(vllm_config, enc, device)
                self.encoder_cache = self._mm_cache.blocks
                self._ec_connector = get_ec_connector(vllm_config)
        # Set True by load_model for the synthetic (off-device test) model, which is never compiled.
        self._is_synthetic_model = False
        # Holds the latest idle-rank DP dummy output future so GC cannot free
        # its in-flight NRT input slices (see execute_dummy_batch).
        self._dp_dummy_output_keepalive = None
        # The same for the draft graph of an idle-rank DP dummy.
        self._dp_dummy_draft_keepalive = None
        self._dp_dummy_pages_keepalive = None
        # Private state tensors for DP dummies (see _dp_dummy_state_tensors).
        self._dp_dummy_state = None
        # Cached result of the DP shape-reduce identity proof. The flag
        # separates "not resolved yet" from a proven None. See
        # _dp_reduce_identity_rows.
        self._dp_identity_resolved = False
        self._dp_identity_rows: int | None = None
        # Persistent device buffers of the serving-path step operands, rotated
        # by step. See _upload_operand.
        self._stage_depth = max(envs.VLLM_NEURON_BATCH_QUEUE_DEPTH, 2) + 2
        self._stage_step = 0
        self._staged_operands: dict[tuple, list] = {}
        # torch.compile options shared by graph capture, parallel compilation,
        # and the serving adapter. alias_meta_to_neuron threads the aliased
        # state-bundle outputs back onto their inputs (the store-version chain).
        self.compile_options = {"alias_meta_to_neuron": True}
        # The plain runner's unit tests build partial configs without this field.
        speculative_config = getattr(vllm_config, "speculative_config", None)
        if speculative_config is not None:
            self._init_speculative_decoding(speculative_config)
        logger.info("Using the standalone V2 Neuron model runner.")

    def _init_speculative_decoding(self, speculative_config) -> None:
        """Build the speculator and the per-slot draft buffer.

        Args:
            speculative_config: The engine's speculative configuration.
        """
        num_spec = speculative_config.num_speculative_tokens
        self._speculator = init_speculator(self.vllm_config, self.device)
        self._num_spec_tokens = num_spec
        # Debug-logit captures of speculative steps take their index when the
        # output is read, which can run on the async output-copy thread.
        self._debug_logits_lock = threading.Lock()
        # Build on the host and copy once, to keep the device tensor contiguous.
        # One row per state row: padded output rows name the sink slot.
        self._draft_by_slot = torch.from_numpy(
            np.full(
                (self.request_state.num_state_rows, num_spec),
                NO_DRAFT_TOKEN,
                dtype=np.int32,
            )
        ).to(self.device)
        # Draft-graph buckets already captured for the parallel compile.
        self._captured_draft_keys: set[tuple] = set()
        logger.info(
            "V2 speculative decoding: method=%s K=%d async_scheduling=%s",
            speculative_config.method,
            num_spec,
            self.use_async_scheduling,
        )

    @property
    def _spec_width(self) -> int:
        """Return ``K + 1`` with speculative decoding, else zero."""
        return self._num_spec_tokens + 1 if self._speculator is not None else 0

    def _decode_window(self) -> int:
        """Return the token width of the decode attention window.

        This is the untrimmed block-table width of the narrowest attention
        group. Recurrent groups have no attention window. With DCP, each rank
        holds ``1 / dcp_size`` of the global window.
        """
        return min(
            block_row_width(self.max_model_len, self.block_sizes[group], self._dcp_size)
            * self.block_sizes[group]
            * self._dcp_size
            for group in self._attention_groups()
        )

    def _attention_groups(self) -> list[int]:
        """Return the cache group indices that hold attention layers."""
        from vllm.v1.kv_cache_interface import MambaSpec

        groups = getattr(getattr(self, "_kv_cache_config", None), "kv_cache_groups", ())
        if not groups:
            return list(range(len(self.block_sizes)))
        attention = [
            index
            for index, group in enumerate(groups)
            if not isinstance(group.kv_cache_spec, MambaSpec)
        ]
        if not attention:
            raise RuntimeError(
                "Model Runner V2 needs at least one attention cache group. "
                "Attention-free models use Model Runner V1."
            )
        return attention

    def _primary_attention_group(self) -> int:
        return self._attention_groups()[0]

    def _is_cpu_mode(self) -> bool:
        """Return whether the runner executes on CPU."""
        return envs.VLLM_NEURON_CPU_MODE or (
            self.device.type == "cpu" and not envs.VLLM_NEURON_CPU_COMPILE
        )

    # ------------------------------------------------------------------
    # Worker-facing attribute surface.
    # ------------------------------------------------------------------
    @property
    def is_pooling_model(self) -> bool:
        # A property (not a method) so attribute-style consumers see a bool, matching V1.
        return self._is_pooling

    def get_supported_tasks(self) -> tuple[str, ...]:
        """Return the tasks that the loaded model supports.

        A pooling model reports its pooling tasks. Add ``transcription`` for a
        model that supports it (Qwen3-ASR), so the API layer mounts
        ``/v1/audio/transcriptions``. This matches the V1 runner and the
        upstream GPU runner.

        Returns:
            The supported task names.
        """
        if self._is_pooling:
            from .v2.pool.pooling_runner import NeuronPoolingRunner

            return tuple(NeuronPoolingRunner.get_supported_tasks(self.model))
        from vllm.model_executor.models.interfaces import supports_transcription

        model = getattr(self.model, "_orig_mod", self.model)
        if model is not None and supports_transcription(model):
            if getattr(model, "supports_transcription_only", False):
                return ("transcription",)
            return ("generate", "transcription")
        return ("generate",)

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        """Return the per-request encoder timing, then clear it.

        The multimodal processor benchmark reads this through a collective
        RPC. A text model returns an empty mapping.

        Returns:
            A mapping from request ID to its encoder timing.
        """
        if self._encoder_runner is None:
            return {}
        return self._encoder_runner.get_encoder_timing_stats()

    def get_kv_cache_config(self) -> dict:
        """Return KVCacheConfig info as a serializable dict for KV reconstruction.

        Consumed by the accuracy-analysis pipeline
        (``vllm_neuron.accuracy.kv_cache_analysis``) over collective_rpc.

        Returns:
            Dict with:
            - groups: List of per-group dicts, each containing the group's
              layer_names and all fields from its KVCacheSpec (block_size,
              num_kv_heads, head_size, dtype, sliding_window, etc.)
              plus 'spec_type' indicating the spec class name.
            - tp_size: Tensor parallel size
            - total_num_kv_heads: Total KV heads across all TP ranks
            - dcp_size: Decode context parallel size
            - pcp_size: Prefill context parallel size (always 1 on Neuron)

        Example:
            >>> cfg = model_runner.get_kv_cache_config()
        """
        if self._kv_cache_config is None:
            return {}

        groups = []
        for g in self._kv_cache_config.kv_cache_groups:
            spec = g.kv_cache_spec
            group_info = {
                "layer_names": g.layer_names,
                "spec_type": type(spec).__name__,
            }
            for f in dc_fields(spec):
                val = getattr(spec, f.name)
                if isinstance(val, torch.dtype):
                    val = str(val)
                group_info[f.name] = val
            groups.append(group_info)

        parallel_config = self.vllm_config.parallel_config
        model_config = self.vllm_config.model_config

        return {
            "num_blocks": self._kv_cache_config.num_blocks,
            "groups": groups,
            "tp_size": parallel_config.tensor_parallel_size,
            "total_num_kv_heads": model_config.get_total_num_kv_heads(),
            "dcp_size": parallel_config.decode_context_parallel_size,
            "pcp_size": parallel_config.prefill_context_parallel_size,
        }

    def get_kv_caches(self) -> dict[str, bytes]:
        """Return attention KV cache tensors, serialized as bytes.

        Each layer serializes to ``torch.save({"k": ..., "v": ...})`` bytes
        with CPU tensors, keyed by the model layer name
        (``layers.{i}.self_attn``), the format the accuracy-analysis
        pipeline's TP-shard reconstruction and HF golden comparison load.
        Exclude recurrent state tensors. They do not use the attention KV ABI.

        Example:
            >>> kv = model_runner.get_kv_caches()
        """
        from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

        recurrent_layers = set()
        if self._kv_cache_config is not None:
            for group in self._kv_cache_config.kv_cache_groups:
                spec = group.kv_cache_spec
                if isinstance(spec, MambaSpec):
                    recurrent_layers.update(group.layer_names)
                elif isinstance(spec, UniformTypeKVCacheSpecs):
                    recurrent_layers.update(
                        name
                        for name, layer_spec in spec.kv_cache_specs.items()
                        if isinstance(layer_spec, MambaSpec)
                    )
        result = {}
        for layer_name, entry in self.kv_caches.items():
            if layer_name in recurrent_layers:
                continue
            if len(entry) != 2:
                # Key-only caches (MLA) are unsupported here; skip rather
                # than emit a half pair the analysis pipeline cannot load.
                continue
            k_cache, v_cache = entry
            buf = io.BytesIO()
            torch.save({"k": k_cache.detach().cpu(), "v": v_cache.detach().cpu()}, buf)
            result[layer_name] = buf.getvalue()
        return result

    # Tensor capture is a debug/accuracy tool unused by the first cell. Keep the
    # worker-facing hooks as no-ops.
    def enable_capture(self) -> None:
        pass

    def disable_capture(self) -> None:
        pass

    def init_tensor_capture(self) -> None:
        pass

    def init_tensor_replacement(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Worker-facing hooks for denylisted features.
    # ------------------------------------------------------------------
    # The worker calls these unconditionally (shutdown / post-warmup) or as collective_rpc targets. The
    # underlying KV-transfer shutdown is a no-op on the dense serve path. They exist so the worker never
    # AttributeErrors on a symbol the V1 runner had.
    def ensure_kv_transfer_shutdown(self) -> None:
        pass  # no KV-transfer group in the first cell (DI denylisted)

    def maybe_register_ec_cache(self) -> None:
        """Register the encoder cache with the EC connector of an EPD pool.

        The worker calls this after warmup, when the cache buffer is a
        materialized device tensor. No-op without EC transfer.
        """
        if self._ec_connector is not None and self._mm_cache is not None:
            self._ec_connector.register(self._mm_cache.blocks)

    def take_draft_token_ids(self):
        """Return ``-1`` draft placeholders for the requests of the last step.

        The drafts stay on the device. The scheduler only needs their count
        to schedule ``1 + K`` tokens per request. The sync engine core calls
        this after each step. Async scheduling sets the same placeholders in
        the scheduler itself.

        Returns:
            ``DraftTokenIds`` with ``K`` placeholders per request, or ``None``
            without speculative decoding.
        """
        if self._speculator is None:
            return None

        req_ids = list(self._spec_last_req_ids)
        placeholders = [NO_DRAFT_TOKEN] * self._num_spec_tokens
        return DraftTokenIds(req_ids, [list(placeholders) for _ in req_ids])

    # DI/EPD snapshot + EC accuracy RPCs: never on the dense serve path. RAISE (not empty data that could
    # look valid) so an out-of-cell collective_rpc fails loud with a clear message instead of corrupting.
    def _out_of_cell(self, name: str):
        raise NotImplementedError(
            f"{name} is not supported by the V2 standalone runner (route the config to V1)"
        )

    def enable_kv_snapshot(self) -> None:
        """Enable block-table snapshotting on subsequent forward passes.

        Call before the ``generate()`` whose block tables you want to read:
        each forward pass then keeps a host-side copy of the tables that
        survives request freeing. Zero overhead until enabled.

        Example:
            >>> model_runner.enable_kv_snapshot()
        """
        self._kv_snapshot_enabled = True

    def get_block_tables(self) -> list[bytes]:
        """Return block tables for all KV cache groups as serialized bytes.

        Return the live tables while requests hold blocks, otherwise the last
        snapshot taken during a forward pass (see ``enable_kv_snapshot``).

        Rows are slot-indexed ``[max_num_reqs, width]``: each request holds a
        stable slot (lowest free first), so the i-th admitted request of a
        fresh batch is row i -- the row order the analysis pipeline indexes
        with ``seq_idx``.

        Example:
            >>> tables = model_runner.get_block_tables()
        """
        rs = self.request_state
        if rs.has_allocated_blocks():
            tables = [rs.block_rows_snapshot(g) for g in range(len(self.block_sizes))]
        elif self._block_table_snapshot is not None:
            # Blocks freed — use the snapshot from the last forward pass.
            tables = self._block_table_snapshot
        else:
            return []

        result = []
        for table in tables:
            buf = io.BytesIO()
            torch.save(torch.from_numpy(np.ascontiguousarray(table)), buf)
            result.append(buf.getvalue())
        return result

    def clear_kv_snapshot(self) -> None:
        """Release block-table snapshot memory and disable snapshotting.

        Call after KV cache analysis is complete to free memory and restore
        zero-overhead production behavior.

        Example:
            >>> model_runner.clear_kv_snapshot()
        """
        self._kv_snapshot_enabled = False
        self._block_table_snapshot = None

    def get_block_table_info(self):
        self._out_of_cell("get_block_table_info")

    def get_encoder_cache(self):
        self._out_of_cell("get_encoder_cache")

    def enable_encoder_cache_snapshot(self):
        self._out_of_cell("enable_encoder_cache_snapshot")

    def clear_encoder_cache_snapshot(self):
        self._out_of_cell("clear_encoder_cache_snapshot")

    # ------------------------------------------------------------------
    # Model load and KV-cache specification.
    # ------------------------------------------------------------------
    def _bind_multimodal_state(self, model: torch.nn.Module) -> None:
        """Build the multimodal state that needs the loaded model.

        The M-RoPE state depends on the model, not on whether multimodal
        inputs are enabled: Qwen3-VL served text-only (every modality limit
        0, or ``--language-model-only``) still takes M-RoPE positions.
        ``get_rope_state`` returns ``None`` for a model without M-RoPE. The
        encoder runner exists only with an encoder cache.

        Args:
            model: The loaded (uncompiled) model.
        """
        self._rope_state = get_rope_state(self.vllm_config.model_config, model)
        if self._mm_cache is not None:
            observability = getattr(self.vllm_config, "observability_config", None)
            self._encoder_runner = NeuronEncoderRunner(
                model,
                self._mm_cache,
                enable_timing=bool(
                    getattr(observability, "enable_mm_processor_stats", False)
                ),
                ec_connector=self._ec_connector,
            )

    def load_model(self) -> None:
        """Load the dense Neuron model. Publishes ``self.model`` ONLY on full success.

        Reimplements V1's load path minimally: resolve the model class, build it on ``meta`` from the
        HF + Neuron configs, convert a generative model for a pooling runner, load weights (or
        compile-time constants during CPU compilation), and move to device. A multimodal model also
        gets its encoder configuration, and its encoder tower is compiled separately in
        ``_compile_forward_adapter``. An EPD pool checks that it loaded only
        the towers of its role. A LoRA config adds the per-slot LoRA weights
        before the move to the device (or to ``meta`` in CPU compilation), and
        then builds the slot manager on the device. The tensor-capture branch
        is dropped (those configs route to V1). A synthetic model
        short-circuits weight loading for off-device execution.
        """
        self._weight_load_intervals = []
        from vllm import ModelRegistry

        model_config = self.vllm_config.model_config
        # Clear any previously published model and adapter. A failed reload
        # must not leave stale state.
        self.model = None
        self._forward_adapter = None
        self._pending_step = None
        self._pending_pooling = None
        self._pooling_runner = None
        self._pooling_host_buffer = None
        self._submitted_forward_keepalive = None
        self.capture_backend_model = None
        self.lora_manager = None

        validate_lora_config(
            self.vllm_config,
            self.neuron_config,
            self.lora_config,
            dcp_size=self._dcp_size,
            is_pooling=self._is_pooling,
        )
        model_cls, _ = ModelRegistry.resolve_model_cls(
            model_config.architecture, model_config=model_config
        )

        from vllm_neuron.model.synthetic import SyntheticNeuronModel

        if issubclass(model_cls, SyntheticNeuronModel):
            # Synthetic model: no weights (off-device test path). The flag gates _compile_forward_adapter
            # to the uncompiled (eager) branch.
            self._is_synthetic_model = True
            self.model = model_cls.from_configs(model_config.hf_config)
        else:
            import torch as _torch

            with _torch.device("meta"):
                if self.encoder_neuron_config is not None:
                    # A multimodal model builds its encoder tower from the
                    # encoder configuration (same seam as V1).
                    model = model_cls.from_configs(
                        hf_config=model_config.hf_config,
                        text_neuron_config=self.neuron_config,
                        encoder_neuron_config=self.encoder_neuron_config,
                    )
                else:
                    model = model_cls.from_configs(
                        model_config.hf_config, self.neuron_config
                    )
            if self._is_pooling:
                # The V1 --convert seam: retype a generative model into a
                # pooling model before its weights load. A dedicated pooling
                # model is returned unchanged.
                from vllm_neuron.model.pooling_adapter import as_neuron_pooling_model

                model = as_neuron_pooling_model(
                    model, convert_type=model_config.convert_type
                )
            # Fail before the weight load; the checks read only the config and the
            # model class.
            self._check_split_sampling(model)
            self._check_draft_hidden_states(model)
            # The built model declares its LoRA modules. The registry class can
            # be a factory without the declarations.
            lora_model_config = (
                build_lora_model_config(self.lora_config, model)
                if self.lora_enabled
                else None
            )
            if lora_model_config is not None:
                from vllm.distributed.parallel_state import get_tp_group

                tp_group = get_tp_group()
                check_lora_sharding(model, tp_group.rank_in_group, tp_group.world_size)
            if envs.VLLM_NEURON_CPU_COMPILE:
                weight_load_start_time = time.perf_counter()
                if hasattr(model, "load_weights_lite"):
                    model.load_weights_lite(
                        model_config.model,
                        _torch.device("cpu"),
                        self.vllm_config.load_config.download_dir,
                    )
                # Add the LoRA weights before the meta cast, so that the
                # CPU-compiled graphs include them.
                if lora_model_config is not None:
                    model = apply_lora_to_model(model, lora_model_config)
                model = model.to("meta")
                self._weight_load_intervals.append(
                    (weight_load_start_time, time.perf_counter())
                )
            else:
                logger.info("Loading weights from %s", model_config.model)
                weight_load_start_time = time.perf_counter()
                model.load_weights(
                    model_config.model,
                    self.device,
                    self.vllm_config.load_config.download_dir,
                )
                logger.info(
                    "Weight loading completed in %.2f seconds",
                    time.perf_counter() - weight_load_start_time,
                )
                # The base loader has no mapping for the LoRA weights. Add them
                # after the load and before the move, so that they move with
                # the model.
                if lora_model_config is not None:
                    model = apply_lora_to_model(model, lora_model_config)
                logger.info("Moving model to device: %s", self.device)
                model = model.to(self.device)
                if lora_model_config is not None:
                    self.lora_manager = self._build_lora_manager(
                        model, lora_model_config
                    )

                weight_load_end_time = time.perf_counter()
                self._weight_load_intervals.append(
                    (weight_load_start_time, weight_load_end_time)
                )
                model_name = model_config.model
                MODEL_LOAD_TIME.labels(model_name=model_name).set(
                    weight_load_end_time - weight_load_start_time,
                )
                MODEL_LOAD_SIZE.labels(model_name=model_name).set(
                    sum(p.nbytes for p in model.parameters()),
                )
                _check_epd_footprint(model)
            # Publish only after the selected load path succeeds (no half-loaded self.model).
            self.model = model
            self._bind_multimodal_state(model)

            # Stamp each parallel group's rank_in_group as an on-device tensor
            # (SPMD): collective helpers (MoE all-to-all, routed-token permute)
            # read rank_in_group_tensor during tracing so the graph is
            # rank-invariant. Held to keep the tensors alive. Mirrors V1.
            from vllm_neuron.parallel.neuron_parallel_state import (
                stamp_spmd_rank_tensors,
            )

            self._spmd_rank_tensors = stamp_spmd_rank_tensors(self.device)

            hlo2tensorizer_opts = "--modular-flow-mac-threshold=10"
            from libtorch_neuronx_lite.compile.platform import get_platform_target

            has_fp8 = self.vllm_config.cache_config.cache_dtype in (
                "fp8",
                "fp8_e4m3",
            )
            if not has_fp8 and self.vllm_config.model_config.quantization in (
                "modelopt",
            ):
                has_fp8 = True
            if not has_fp8:
                has_fp8 = getattr(self.neuron_config, "quantization", None) == "fp8"
            if has_fp8 and get_platform_target() not in ("trn3", "trn3pre"):
                hlo2tensorizer_opts += " --experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
            self._set_compiler_args(hlo2tensorizer_opts)

        # Establish the compiled-adapter postcondition here (mirrors MRv1, which compiles at the end of
        # load_model). The native-fork worker re-decorates the adapter once after the package flush;
        # otherwise warmup/execute rely on this. Eager (CPU-sim / synthetic) publishes the uncompiled
        # adapter; device torch.compiles it.
        # If compilation fails, roll BOTH model and adapter aliases back to None so load_model is
        # all-or-nothing (no published model with a missing/stale adapter).
        try:
            if self._speculator is not None:
                self._load_draft_model()
            if self._is_pooling:
                from .v2.pool.pooling_runner import NeuronPoolingRunner

                self._pooling_runner = NeuronPoolingRunner(self.model, self.vllm_config)
            self._init_split_sampling()
            self._compile_forward_adapter()
        except Exception:
            self.model = None
            self._forward_adapter = None
            self._pending_step = None
            self.lora_manager = None
            self._pooling_runner = None
            self._submitted_forward_keepalive = None
            self.capture_backend_model = None
            self._draft_adapter = None
            self._draft_capture_model = None
            raise

    def _build_lora_manager(
        self, model: torch.nn.Module, lora_model_config: LoRAModelConfig
    ) -> NeuronLoRAManager:
        """Build the LoRA slot manager for a model on the device.

        Adapters load into slots on first use. The manager keys each adapter
        by the ``lora_int_id`` that vLLM assigns.

        Args:
            model: The model with the per-slot LoRA weights, on the device.
            lora_model_config: The slot layout of the weights.

        Returns:
            The slot manager.
        """
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
        manager = NeuronLoRAManager(
            model=model,
            max_loras=lora_model_config.max_loras,
            max_lora_rank=lora_model_config.max_lora_rank,
            tp_rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
        )
        logger.info(
            "Multi-LoRA enabled: slots=%d, max_lora_rank=%d, target_modules=%s, dtype=%s.",
            manager.capacity,
            lora_model_config.max_lora_rank,
            lora_model_config.target_modules,
            lora_model_config.dtype,
        )
        return manager

    def _check_draft_hidden_states(self, model: torch.nn.Module) -> None:
        """Check that the target can serve its speculator, before the load.

        An MTP draft reads the final hidden states, which the target returns
        only after ``enable_mtp_hidden_states``
        (:class:`~vllm_neuron.model.interfaces.SupportsMTPHiddenStates`). The
        verify step of a hybrid target asks for one recurrent checkpoint per
        verified token, whatever the speculative method, and the target must
        write them
        (:func:`~vllm_neuron.model.interfaces.supports_recurrent_state_checkpoints`).

        Args:
            model: The target model.

        Raises:
            ValueError: If the target cannot return its final hidden states,
                or a hybrid target cannot keep a recurrent state per verified
                token.

        Example:
            >>> runner._check_draft_hidden_states(model)  # doctest: +SKIP
        """
        from vllm_neuron.model.interfaces import (
            SupportsMTPHiddenStates,
            supports_recurrent_state_checkpoints,
        )

        speculator = self._speculator
        if speculator is None:
            return
        if getattr(speculator, "requires_final_hidden_states", False) is True:
            if not isinstance(model, SupportsMTPHiddenStates):
                raise ValueError(
                    f"{type(model).__name__} cannot return its final hidden "
                    "states. Use a target model that supports MTP."
                )
        if not getattr(self.vllm_config.model_config, "is_hybrid", False):
            return
        # Every speculative method asks a hybrid target for one checkpoint per
        # verified token (see with_recurrent_read_page), so this check does not
        # depend on the method.
        if not supports_recurrent_state_checkpoints(model):
            raise ValueError(
                f"{type(model).__name__} cannot keep a recurrent state for each "
                "verified token, so a verify step cannot keep the recurrent "
                "state of the accepted tokens. Serve it without speculative "
                "decoding, or use a hybrid model that supports it."
            )

    def _load_draft_model(self) -> None:
        """Enable the target hidden states that the draft reads, then load it.

        An EAGLE3 draft reads auxiliary layers. An MTP draft reads the final
        hidden states. ``load_model`` checks the MTP target before the weight
        load (see ``_check_draft_hidden_states``). The draft shares target
        weights before any graph is compiled.
        """
        speculator, model = self._speculator, self.model
        if getattr(speculator, "requires_final_hidden_states", False) is True:
            model.enable_mtp_hidden_states()
            aux_layers = ()
            self._num_draft_hidden_states = 1
        else:
            aux_layers = speculator.aux_hidden_state_layers(model)
            model.set_aux_hidden_state_layers(aux_layers)
            self._num_draft_hidden_states = len(aux_layers)
        get_pad_groups = getattr(model, "get_eagle3_hidden_pad_groups", None)
        # A multimodal checkpoint keeps the decoder layer count in its text
        # configuration.
        text_config = self.vllm_config.model_config.hf_text_config
        # A draft can take target weights during its load (see
        # NeuronMTPSpeculator), so it never allocates its own copies.
        speculator.load(
            model,
            target_num_layers=text_config.num_hidden_layers,
            target_hidden_size=model.config.hidden_size,
            target_hidden_pad_groups=get_pad_groups() if get_pad_groups else 1,
        )
        self._weight_load_intervals.extend(speculator._weight_load_intervals)
        speculator.share_target_weights(model)
        speculator.check_target_weights_shared(model)
        logger.info(
            "%s target auxiliary layers %s (%d hidden-state tensors), draft KV "
            "layers %s",
            type(speculator).__name__,
            aux_layers,
            self._num_draft_hidden_states,
            speculator.layer_names,
        )

    def get_kv_cache_spec(self) -> dict:
        """Build attention and recurrent cache specifications for each layer.

        Support homogeneous full attention and sliding-window layers. Windowed
        layers produce
        ``SlidingWindowSpec`` so the hybrid KV cache manager groups them
        separately from full-attention layers.

        Returns:
            A mapping from each model layer name to its scheduler cache specification.

        Raises:
            RuntimeError: If the target model is not loaded.
            ValueError: If the recurrent block size is not resolved, or if a
                recurrent block is off the checkpoint grid of the model with
                prefix caching.

        Example:
            >>> specs = runner.get_kv_cache_spec()
        """
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            MambaSpec,
            SlidingWindowSpec,
        )

        from vllm_neuron.model.kv_cache import RecurrentLayerSpec
        from vllm_neuron.utils.dtype_utils import kv_cache_dtype_str_to_dtype

        if self.model is None:
            raise RuntimeError("load_model() must run before get_kv_cache_spec()")
        block_size = self.vllm_config.cache_config.block_size
        kv_cache_dtype = kv_cache_dtype_str_to_dtype(
            self.vllm_config.cache_config.cache_dtype, self.vllm_config.model_config
        )
        specs: dict = {}
        layers = self.model.get_kv_spec().layers
        recurrent_layers = [
            layer for layer in layers if isinstance(layer, RecurrentLayerSpec)
        ]
        cache_config = self.vllm_config.cache_config
        mamba_block_size = cache_config.mamba_block_size
        num_speculative_blocks = (
            self._num_spec_tokens if self._speculator is not None else 0
        )
        if recurrent_layers:
            self._check_recurrent_cache_config(recurrent_layers[0].name)
        for layer in layers:
            if isinstance(layer, RecurrentLayerSpec):
                specs[layer.name] = MambaSpec(
                    block_size=mamba_block_size,
                    shapes=layer.state_shapes,
                    dtypes=layer.state_dtypes,
                    page_size_padded=cache_config.mamba_page_size_padded,
                    mamba_type=layer.state_backend_type,
                    mamba_cache_mode=cache_config.mamba_cache_mode,
                    num_speculative_blocks=num_speculative_blocks,
                    num_heads=layer.state_num_heads,
                    tokens_per_state=layer.state_tokens_per_state,
                    tp_replicated=layer.state_tp_replicated,
                    num_prefill_checkpoint_blocks=(
                        layer.state_num_prefill_checkpoint_blocks
                    ),
                    prefill_checkpoint_alignment=(
                        layer.state_prefill_checkpoint_alignment
                    ),
                )
                continue
            if getattr(layer, "key_only", False):
                specs[layer.name] = self._key_only_cache_spec(
                    layer, block_size, kv_cache_dtype
                )
                continue
            if getattr(layer, "sliding_window_size", None) is not None:
                # SlidingWindowSpec (not FullAttentionSpec) so the hybrid KV
                # cache manager creates a separate group whose blocks outside
                # the window are freed; the input builder trims that group's
                # kernel block rows to the window. Mirrors the V1 runner.
                specs[layer.name] = SlidingWindowSpec(
                    block_size=block_size,
                    num_kv_heads=layer.num_kv_heads,
                    head_size=layer.head_size,
                    dtype=kv_cache_dtype,
                    sliding_window=layer.sliding_window_size,
                )
                continue
            specs[layer.name] = FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=layer.num_kv_heads,
                head_size=layer.head_size,
                dtype=kv_cache_dtype,
                sliding_window=None,
                attention_chunk_size=getattr(layer, "chunk_size", None),
            )
        self._check_state_page_source(specs)
        self._check_state_checkpoint_grid(specs)
        if self._speculator is not None:
            # The draft model reads one block table, so its layers are full
            # attention and land in a full-attention KV-cache group.
            for layer in self._speculator.get_kv_spec().layers:
                if getattr(layer, "key_only", False):
                    specs[layer.name] = self._key_only_cache_spec(
                        layer, block_size, kv_cache_dtype
                    )
                    continue
                specs[layer.name] = FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=layer.num_kv_heads,
                    head_size=layer.head_size,
                    dtype=kv_cache_dtype,
                    sliding_window=None,
                    attention_chunk_size=None,
                )
        return self._pad_hybrid_pages(specs)

    @staticmethod
    def _key_only_cache_spec(layer, block_size: int, kv_cache_dtype: torch.dtype):
        """Return the cache specification of a key-only attention layer.

        A key-only layer (``LayerSpec.key_only``), such as an MLA latent
        cache, keeps one vector for each token and no V. A
        ``KeyOnlyAttentionSpec`` budgets one vector, as on Model Runner V1.
        ``initialize_kv_cache`` then binds a 1-element list for the layer.

        Args:
            layer: The ``LayerSpec`` of the layer.
            block_size: The cache block size in tokens.
            kv_cache_dtype: The dtype of the cache.

        Returns:
            The ``KeyOnlyAttentionSpec`` of the layer.

        Raises:
            NotImplementedError: If the layer also has a sliding window or
                chunked attention. ``MLAAttentionSpec.merge`` drops both
                fields, so the runner cannot apply them.

        Example:
            >>> spec = NeuronModelRunnerV2._key_only_cache_spec(
            ...     LayerSpec("layers.3.self_attn", 1, 576, torch.bfloat16,
            ...               key_only=True),
            ...     128,
            ...     torch.bfloat16,
            ... )
            >>> spec.page_size_bytes
            147456
        """
        from vllm_neuron.model.kv_cache import KeyOnlyAttentionSpec

        if (
            getattr(layer, "sliding_window_size", None) is not None
            or getattr(layer, "chunk_size", None) is not None
        ):
            raise NotImplementedError(
                f"The key-only layer {layer.name!r} has a sliding window or "
                "chunked attention. Model Runner V2 supports only full "
                "attention for a key-only cache. Remove the window or the "
                "chunk size from the layer."
            )
        return KeyOnlyAttentionSpec(
            block_size=block_size,
            num_kv_heads=layer.num_kv_heads,
            head_size=layer.head_size,
            dtype=kv_cache_dtype,
        )

    @staticmethod
    def _pad_hybrid_pages(specs: dict) -> dict:
        """Pad a hybrid attention page that is smaller than the state page.

        vLLM gives all cache groups one page size. The platform normally aligns
        the block size so that an attention page holds a recurrent state page.
        A prefix-caching model can keep a smaller requested block (see
        ``NeuronPlatform._keeps_user_hybrid_block_size``). Then pad each
        smaller page to the state page, instead of letting vLLM enlarge the
        attention block. A padded attention page keeps its K/V in a separate
        dense buffer.

        A key-only (MLA) page is padded in the same way. vLLM does not pad an
        MLA page itself, because a GPU sparse-MLA kernel reads the pool page
        in whole token rows. On Neuron, no kernel reads a padded pool page:
        ``initialize_kv_cache`` gives the latent cache a dense buffer.

        Args:
            specs: Cache specifications by layer name.

        Returns:
            The specifications, with each smaller attention page padded.

        Example:
            >>> specs = NeuronModelRunnerV2._pad_hybrid_pages(specs)
        """
        from dataclasses import replace

        from vllm.v1.kv_cache_interface import MambaSpec

        if not any(isinstance(spec, MambaSpec) for spec in specs.values()):
            return specs
        # vLLM pads a smaller state page itself. A smaller attention page needs
        # padding here, or vLLM grows its block instead. Pad to the largest
        # page of any layer, as vLLM unifies all pages to it.
        # TODO: Remove this padding when the recurrent-state groups get their
        # own pool that also works with prefix caching. Each pool then has its
        # own page size. A pool of a fixed size cannot hold the state pages of
        # a prefix cache, because each cached block keeps its own state page.
        largest_page = max(spec.page_size_bytes for spec in specs.values())
        padded = {}
        for name, spec in specs.items():
            if isinstance(spec, MambaSpec) or spec.page_size_bytes == largest_page:
                padded[name] = spec
            else:
                padded[name] = replace(spec, page_size_padded=largest_page)
        return padded

    def _build_neuron_config(self):
        """Build the Neuron model configuration and resolve graph buckets.

        Returns:
            NeuronConfig: The resolved Neuron model configuration.
        """
        from vllm_neuron.model.neuron_config import NeuronConfig

        raw = self._raw_neuron_config()
        neuron_cfg_dict = dict(raw)
        neuron_cfg_dict.setdefault(
            "max_logprobs",
            getattr(self.vllm_config.model_config, "max_logprobs", 0),
        )
        from vllm_neuron.utils.bucket_utils import (
            SUPPORTED_KV_SEGMENT_SIZES,
            get_default_kv_segment_size_buckets,
            get_default_num_seqs_buckets,
            resolve_num_batched_tokens_buckets,
            validate_kv_segment_size_buckets,
            validate_num_seqs_buckets,
        )

        user_set_prefill_buckets = "num_batched_tokens_buckets" in neuron_cfg_dict
        user_set_segment_buckets = "kv_segment_size_buckets" in neuron_cfg_dict

        # A DCP prefill chunk must cover whole virtual blocks (dcp * block_size
        # positions) so each rank owns the same number of tokens of it. Unless
        # --block-size is passed, cache_config.block_size is still the upstream
        # placeholder here, so initialize_kv_cache aligns the buckets again with
        # the final KV block size.
        dcp_size = self._dcp_size
        dcp_stride = (
            dcp_size * self.vllm_config.cache_config.block_size if dcp_size > 1 else 1
        )

        # Resolve the Q axis independently from the KV segment axis. Explicit
        # buckets keep their configured values; otherwise use the standard
        # power-of-two prefill buckets.
        prefill_buckets = resolve_num_batched_tokens_buckets(
            self.max_num_batched_tokens,
            configured_buckets=neuron_cfg_dict.get("num_batched_tokens_buckets"),
            use_configured_buckets=user_set_prefill_buckets,
            dcp_stride=dcp_stride,
        )

        if "num_seqs_buckets" in neuron_cfg_dict:
            decode_buckets = validate_num_seqs_buckets(
                neuron_cfg_dict["num_seqs_buckets"], self.max_num_reqs
            )
        else:
            decode_buckets = get_default_num_seqs_buckets(self.max_num_reqs)

        # Non-packed FP8 KV splits the two paths on purpose, matching V1:
        # an explicit request raises (unsatisfiable, and the fix is one line),
        # while a defaulted one falls back to full prefill -- auto-enabling
        # segmented prefill into a hard warmup failure is our bug, not the
        # user's. That auto-routing was the #1904 regression.
        cache_dtype = getattr(self.vllm_config.cache_config, "cache_dtype", None)
        kv_is_fp8 = isinstance(cache_dtype, str) and cache_dtype.startswith("fp8")
        non_packed_fp8_kv = kv_is_fp8 and not neuron_cfg_dict.get(
            "fp8_packed_kv", False
        )

        # bucket_utils.segmented_prefill_enabled makes the same decision for
        # request validation in the frontend. Keep the two in step.
        if user_set_segment_buckets:
            segment_buckets = validate_kv_segment_size_buckets(
                neuron_cfg_dict["kv_segment_size_buckets"]
            )
            if non_packed_fp8_kv:
                raise ValueError(
                    f"kv_segment_size_buckets={segment_buckets} requests "
                    "segmented prefill, but the segmented attention kernel "
                    "cannot read a non-packed FP8 K cache (cache_dtype="
                    f"{cache_dtype!r}, neuron_config.fp8_packed_kv is unset). "
                    "Set 'fp8_packed_kv': true in neuron_config to use "
                    "segmented prefill with an FP8 KV cache, or drop "
                    "kv_segment_size_buckets to run full prefill, which reads "
                    "dense BF16 K/V."
                )
        elif non_packed_fp8_kv:
            segment_buckets = None
            logger.warning(
                "Not defaulting segmented prefill on: KV cache dtype %s is FP8 "
                "without the packed layout (neuron_config.fp8_packed_kv is "
                "unset), which the segmented attention kernel cannot read. "
                "Using full prefill. Set 'fp8_packed_kv': true to enable "
                "segmented prefill for an FP8 KV cache.",
                cache_dtype,
            )
        else:
            # Keep the default segment axis to one value. The automatic Q
            # buckets may create off-diagonal pairs, but the segment axis does
            # not multiply them further.
            segment_buckets = get_default_kv_segment_size_buckets(
                self.max_num_batched_tokens, self.max_model_len
            )

        if segment_buckets is None and getattr(
            self.vllm_config.cache_config, "enable_prefix_caching", False
        ):
            raise ValueError(
                "Automatic Prefix Caching (APC) requires segmented prefill "
                "to be enabled. Either disable APC with "
                "'--no-enable-prefix-caching' or set "
                "'max_num_batched_tokens' to a supported segmented prefill "
                f"size {sorted(SUPPORTED_KV_SEGMENT_SIZES)} to auto-enable "
                "segmented prefill."
            )
        # A DCP prefill attends through the segmented context-parallel kernel,
        # which reads this rank's KV shard from the cache. Full prefill has no
        # DCP path.
        if segment_buckets is None and dcp_size > 1:
            raise ValueError(
                "Decode-context parallelism (--decode-context-parallel-size="
                f"{dcp_size}) requires segmented prefill to be enabled. Either "
                "disable DCP with '--decode-context-parallel-size 1' or set "
                "'kv_segment_size_buckets' in neuron_config (or "
                "'max_num_batched_tokens' to a supported segmented prefill "
                f"size {sorted(SUPPORTED_KV_SEGMENT_SIZES)})."
            )

        neuron_cfg_dict["num_batched_tokens_buckets"] = prefill_buckets
        neuron_cfg_dict["num_seqs_buckets"] = decode_buckets
        neuron_cfg_dict["kv_segment_size_buckets"] = segment_buckets
        neuron_cfg_dict["decode_context_length_buckets"] = (
            self._resolve_decode_context_length_buckets(
                neuron_cfg_dict.get("decode_context_length_buckets")
            )
        )
        return NeuronConfig.from_dict(neuron_cfg_dict)

    def _resolve_decode_context_length_buckets(self, buckets) -> list[int] | None:
        """Validate the decode context-length buckets for this runner.

        Args:
            buckets: The configured bucket list, or None when unset.

        Returns:
            The validated bucket list, or None when unset.

        Raises:
            ValueError: If the buckets are invalid.
        """
        if buckets is None:
            return None
        from vllm_neuron.utils.bucket_utils import (
            validate_decode_context_length_buckets,
        )

        return validate_decode_context_length_buckets(buckets, self.max_model_len)

    def _check_decode_context_length_buckets_dp(self) -> None:
        """Refuse decode context-length buckets with cross-DP collectives.

        The V2 runner picks the bucket per rank, so ranks that join one
        collective could dispatch decode graphs of different widths. Call
        this after ``self.neuron_config`` is set: ``_dp_collectives_active``
        reads its component-DP degrees.

        Raises:
            ValueError: If buckets are set and cross-DP collectives fire.
        """
        if self.neuron_config.decode_context_length_buckets is None:
            return
        if self._dp_collectives_active():
            raise ValueError(
                "decode_context_length_buckets is not supported with expert "
                "parallelism or component data parallelism across "
                "data-parallel ranks on the V2 model runner: the ranks would "
                "not agree on the decode graph. Remove the buckets or use the "
                "V1 runner (VLLM_USE_V2_MODEL_RUNNER=0)."
            )

    def _raw_neuron_config(self) -> dict:
        additional = getattr(self.vllm_config, "additional_config", None)
        if not isinstance(additional, dict):
            return {}
        raw = additional.get("neuron_config")
        return raw if isinstance(raw, dict) else {}

    def _select_segmented_attention(
        self, specs: dict, cache_hit_alignment_tokens: int | None
    ) -> None:
        """Choose the kernel or the torch fallback for each segmented prefill.

        The segmented NKI kernel (``attention_segmented_cte``) reads the tokens
        of a chunk from block ``prior_tokens // block_size``. A chunk that
        starts inside a KV block thus gets wrong attention without an error.
        The torch fallback is exact for each start. Models call
        ``NF.segmented_attention``, which reads the engine switch
        (``set_segmented_kernel_allowed``). Set the switch here, before the
        warmup traces the prefill graphs.

        vLLM lands each prefix hit on ``cache_hit_alignment_tokens``. With the
        default prefix match unit, this value is the KV block, so the kernel
        stays on. A ``--prefix-match-unit`` smaller than the block of a hybrid
        model lands hits inside a block. If the kernel computes an attention
        layer of the model, the engine then uses the fallback and logs a
        warning. A model that the kernel does not take, for example Qwen3.8
        with a head dimension of 256, keeps the fallback and logs nothing.

        Args:
            specs: The cache specifications by layer name.
            cache_hit_alignment_tokens: The token granularity of the prefix
                hits that the engine core resolved, or None when it is unknown.

        Example:
            >>> runner._select_segmented_attention(specs, 512)  # doctest: +SKIP
            >>> runner._segmented_kernel_block_sizes  # doctest: +SKIP
            (512,)
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        from vllm_neuron.functional.attention import (
            attention_segmented_cte as segmented_cte,
        )

        block_sizes: set[int] = set()
        # A DCP prefill uses the context-parallel kernel. _prepare_model_input
        # checks its start. Use the device check of _can_use_segmented_kernel.
        if (
            self.kv_segment_size
            and self._dcp_size == 1
            and segmented_cte.can_run_kernel(self.device)
        ):
            # A sliding window can only send a layer to the fallback, so treat
            # each layer as a full-attention layer here.
            block_sizes = {
                spec.block_size
                for spec in specs.values()
                if not isinstance(spec, MambaSpec)
                and segmented_cte.segmented_kernel_supported(
                    spec.head_size, self.kv_segment_size, spec.block_size
                )
            }
        inside = sorted(
            block_size
            for block_size in block_sizes
            if cache_hit_alignment_tokens and cache_hit_alignment_tokens % block_size
        )
        segmented_cte.set_segmented_kernel_allowed(not inside)
        if inside:
            logger.warning(
                "Prefix hits land every %d tokens, inside the %d-token KV block. "
                "The segmented attention kernel gives wrong attention for a "
                "chunk that starts inside a block. Thus each segmented prefill "
                "uses the torch attention. This attention reads all "
                "max_model_len positions for each chunk, so prefill is slower. "
                "To use the kernel, set --prefix-match-unit to %d, or remove it.",
                cache_hit_alignment_tokens,
                inside[0],
                inside[0],
            )
            block_sizes = set()
        self._segmented_kernel_block_sizes = tuple(sorted(block_sizes))

    def _check_segmented_prefill_start(
        self, num_computed: int, kv_segment_size: int, first_step: bool = False
    ) -> None:
        """Check the start of a segmented prefill chunk that the kernel computes.

        The segmented NKI kernel reads the tokens of a chunk from block
        ``num_computed // block_size``. A chunk that starts inside a KV block
        thus gets wrong attention without an error. The torch fallback has no
        such limit, so the check applies only to the layers that the kernel
        computes (see ``_select_segmented_attention``).

        The first step of a request starts at its prefix hit. The runner keeps
        the kernel only when each hit is on a block end. A start inside a block
        there is thus a defect, and the check raises. A later step starts where
        the scheduler ended the previous chunk. Two supported paths can end a
        chunk inside a block: a multimodal item that the encoder cache cannot
        hold (``NeuronScheduler._try_schedule_encoder_inputs``), and the token
        slots that vLLM keeps for the drafts of DFlash. Then the check warns one
        time.

        Args:
            num_computed: The prompt tokens before this chunk.
            kv_segment_size: The KV segment size of the step, or 0 for no
                segmented prefill.
            first_step: True when this step is the first step of the request.
                Its start then comes from a prefix-cache or KV-connector hit.

        Raises:
            RuntimeError: If the first step of a request starts inside a KV
                block of a layer that the kernel computes.

        Example:
            >>> runner._check_segmented_prefill_start(8192, 8192)  # doctest: +SKIP
        """
        if not kv_segment_size:
            return
        inside = [
            block_size
            for block_size in self._segmented_kernel_block_sizes
            if num_computed % block_size
        ]
        if not inside:
            return
        block_size = inside[0]
        if first_step:
            raise RuntimeError(
                f"Segmented prefill of a cached prefix starts at token "
                f"{num_computed}, inside a {block_size}-token KV block. The "
                "segmented attention kernel reads this chunk from block "
                f"{num_computed // block_size}, so the output would be wrong. "
                f"Make each prefix hit land on a multiple of {block_size} tokens. "
                f"Remove --prefix-match-unit, or set it to {block_size}."
            )
        if getattr(self, "_warned_misaligned_prefill", False):
            return
        self._warned_misaligned_prefill = True
        logger.warning(
            "Segmented prefill starts at token %d, inside a %d-token KV block. "
            "The segmented attention kernel reads this chunk from block %d, so "
            "the attention output of this chunk is wrong. The scheduler ended "
            "the previous chunk there, for example at a multimodal item or "
            "before the draft token slots of DFlash. Increase "
            "max_num_batched_tokens, so that each prompt prefills in one chunk.",
            num_computed,
            block_size,
            num_computed // block_size,
        )

    @staticmethod
    def _select_bucket(count: int, buckets: list[int], name: str) -> int:
        """Return the smallest compiled bucket that fits ``count``."""
        if count > buckets[-1]:
            raise ValueError(
                f"{name}={count} exceeds the largest configured bucket "
                f"{buckets[-1]} ({buckets})"
            )
        from vllm_neuron.utils.bucket_utils import get_bucket_for_count

        return get_bucket_for_count(count, buckets)

    def _check_recurrent_cache_config(self, layer_name: str) -> None:
        """Check the cache settings that recurrent layers need on this runner.

        Args:
            layer_name: Name of one recurrent layer, for the error message.

        Raises:
            ValueError: If the recurrent block size is unresolved, or is too
                small for the speculative tokens of the aligned mode.
            NotImplementedError: If the cache mode or the speculator cannot
                keep recurrent state.
        """
        cache_config = self.vllm_config.cache_config
        if not isinstance(cache_config.mamba_block_size, int):
            raise ValueError(
                f"The recurrent block size for layer {layer_name!r} is unresolved. "
                "Resolve mamba_block_size before building the cache specification."
            )
        if cache_config.mamba_cache_mode not in ("none", "align"):
            raise NotImplementedError(
                f"The recurrent cache mode {cache_config.mamba_cache_mode!r} "
                "is unsupported on Model Runner V2. Use the 'none' or "
                "'align' cache mode."
            )
        if self._speculator is None:
            return
        if not getattr(self._speculator, "supports_hybrid_cache", False):
            raise NotImplementedError(
                f"{type(self._speculator).__name__} does not keep the "
                "recurrent state of a hybrid target. Use an MTP speculator."
            )
        if (
            cache_config.mamba_cache_mode == "align"
            and cache_config.mamba_block_size <= self._num_spec_tokens
        ):
            # A verify step saves one state per token. Each block must end at
            # most once inside that window, so that the step writes the state
            # at the end of each block. See aligned_speculative_write_page_ids.
            raise ValueError(
                f"The recurrent block size ({cache_config.mamba_block_size}) is "
                f"not larger than the {self._num_spec_tokens} speculative tokens "
                "with prefix caching. Use a block size above the speculative "
                "token count."
            )

    def _check_state_page_source(self, specs: dict) -> None:
        """Check that the model class and the model report one state page size.

        The platform sizes the attention block of a hybrid model from the
        model class page. The cache spec reads the page from the loaded
        model. A smaller class page fails a bare vLLM assertion later, and a
        larger one pads every block without an error.

        Args:
            specs: Cache specifications by layer name.

        Raises:
            ValueError: If the two state page sizes differ.

        Example:
            >>> runner._check_state_page_source(runner.get_kv_cache_spec())
        """
        from dataclasses import replace

        from vllm.v1.kv_cache_interface import MambaSpec

        from .neuron_kv_cache_allocation import model_class_state_page_size

        model_config = self.vllm_config.model_config
        if not getattr(model_config, "is_hybrid", False):
            return
        state_pages = {
            name: replace(spec, page_size_padded=None).page_size_bytes
            for name, spec in specs.items()
            if isinstance(spec, MambaSpec)
        }
        if not state_pages:
            return
        class_page = model_class_state_page_size(self.vllm_config)
        if class_page is None:
            return
        name, model_page = max(state_pages.items(), key=lambda item: item[1])
        if model_page != class_page:
            raise ValueError(
                f"The model reports a {model_page}-byte state page for layer "
                f"{name!r}, but its model class reports {class_page} bytes for the "
                "block-size alignment. Build both from the same cache specification."
            )

    def _check_state_checkpoint_grid(self, specs: dict) -> None:
        """Check the recurrent blocks against the checkpoint grid of the model.

        The check applies with prefix caching (``mamba_cache_mode="align"``)
        only. Each recurrent layer declares the token alignment of its prefill
        checkpoints (``RecurrentLayerSpec.state_prefill_checkpoint_alignment``).
        The platform keeps the block on this grid, but it reads the alignment
        from ``get_mamba_specs_from_config`` of the model class. A model class
        without that method, or with another alignment, gives another grid
        than the loaded model, and a block off the grid gives no error. A
        resumed prefill then uses other chunks than a cold prefill, and the
        output drifts.

        Args:
            specs: Cache specifications by layer name.

        Raises:
            ValueError: If the model class and the loaded model declare
                different checkpoint alignments, or if a recurrent block is not
                a multiple of the alignment of its layer.

        Example:
            >>> runner._check_state_checkpoint_grid(runner.get_kv_cache_spec())
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        from .neuron_kv_cache_allocation import (
            check_state_checkpoint_grid,
            model_class_prefill_checkpoint_alignment,
        )

        recurrent = {
            name: spec
            for name, spec in specs.items()
            if isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align"
        }
        if not recurrent:
            return
        if getattr(self.vllm_config.model_config, "is_hybrid", False):
            alignments = [
                spec.prefill_checkpoint_alignment
                for spec in recurrent.values()
                if spec.num_prefill_checkpoint_blocks
                and spec.prefill_checkpoint_alignment
            ]
            model_alignment = math.lcm(*alignments) if alignments else None
            class_alignment = model_class_prefill_checkpoint_alignment(self.vllm_config)
            if class_alignment != model_alignment:

                def describe(alignment: int | None) -> str:
                    if alignment is None:
                        return "no checkpoint alignment"
                    return f"a {alignment}-token checkpoint alignment"

                raise ValueError(
                    "The recurrent layers of the model declare "
                    f"{describe(model_alignment)}, but the model class declares "
                    f"{describe(class_alignment)} in get_mamba_specs_from_config. "
                    "The platform sets the block size from the model class, so a "
                    "block can go off the checkpoint grid. Build "
                    "get_mamba_specs_from_config from the same RecurrentLayerSpec "
                    "entries as the model."
                )
        for name, spec in recurrent.items():
            check_state_checkpoint_grid(name, spec)

    # ------------------------------------------------------------------
    # KV-cache allocation: one-shot, preflight-validated, publish-last.
    # ------------------------------------------------------------------
    def initialize_kv_cache(self, kv_cache_config) -> dict[str, list[torch.Tensor]]:
        """Validate, allocate, and bind the attention and recurrent cache pages.

        Validate the complete configuration before device allocation or state changes.
        Give each recurrent buffer one complete allocation with mixed-dtype state views.
        Give padded attention pages separate dense allocations for contiguous graph inputs.
        In a hybrid model, give attention layers that share a recurrent buffer their own
        dense K/V buffers.
        Reuse the exact view objects for layers that share one buffer.

        Publish the configuration and cache views after the model binds them.
        Reload the model before a retry if the model fails during a partial bind.

        The method supports full attention, sliding-window attention, and
        recurrent cache groups. Dense and packed FP8 attention caches share
        the same allocation path.

        Args:
            kv_cache_config: Scheduler configuration with cache groups and physical buffers.

        Returns:
            The attention K/V views and recurrent state views for each layer.

        Example:
            >>> caches = runner.initialize_kv_cache(cache_config)
        """
        from copy import deepcopy

        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            MambaSpec,
            MLAAttentionSpec,
            SlidingWindowSpec,
            UniformTypeKVCacheSpecs,
        )
        from vllm_neuron.model.kv_cache import (
            carve_mamba_state_views,
            mamba_state_carrier_dtype,
        )
        from .neuron_kv_cache_allocation import (
            check_state_checkpoint_grid,
            dense_attention_page_size,
            dense_kv_page_size,
        )

        if self._kv_cache_config is not None:
            raise RuntimeError(
                "initialize_kv_cache called twice; the standalone V2 runner initializes the KV "
                "cache exactly once"
            )
        if self.model is None:
            raise RuntimeError("load_model() must run before initialize_kv_cache()")
        # Packed FP8 K layout opt-in: the K half of each fp8_e4m3fn cache is
        # allocated as the swizzled 5-D view
        # [num_blocks, num_kv_heads, block_size // 2, head_size, 2] (two tokens
        # per BF16-width slot; V is never packed; same byte footprint, so
        # page-size / block accounting is unchanged). bind_kv_cache on the model
        # side derives each layer's fp8_packed from the K/V rank delta, exactly
        # as on V1. e5m2 is excluded: the packed BF16-reinterpret relies on the
        # e4m3fn bit layout (mirrors V1's _kv_cache_is_fp8_packed).
        fp8_packed_kv = bool(getattr(self.neuron_config, "fp8_packed_kv", False))

        # --- preflight validation (host-only; ENTIRELY before any allocation) ---
        # Resolve each group into per-layer specs. Reject unsupported spec types
        # and chunked attention, and collect the sliding window per group.
        spec_by_layer: dict = {}
        group_of_layer: dict[str, int] = {}
        group_layers: list[str] = []
        resolved_block_sizes: list[int] = []
        max_num_blocks_per_req: list[int | None] = []
        group_sliding_windows: list[int | None] = []
        group_kv_dtypes: list[torch.dtype | None] = []
        recurrent_group_specs: dict[int, MambaSpec] = {}
        for group_idx, group in enumerate(kv_cache_config.kv_cache_groups):
            group_spec = group.kv_cache_spec
            # A UniformTypeKVCacheSpecs group (the DI/KV-transfer path) carries
            # one spec per layer; any other group spec applies to every layer.
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                group_names = set(group.layer_names)
                spec_names = set(group_spec.kv_cache_specs)
                if group_names != spec_names:
                    raise ValueError(
                        "UniformTypeKVCacheSpecs layer-name mismatch: "
                        f"group={sorted(group_names)}, specs={sorted(spec_names)}"
                    )
                layer_specs = group_spec.kv_cache_specs
                recurrent_children = [
                    spec for spec in layer_specs.values() if isinstance(spec, MambaSpec)
                ]
                if recurrent_children:
                    if len(recurrent_children) != len(layer_specs):
                        raise ValueError(
                            "One uniform cache group mixes attention and recurrent layers. "
                            "Use separate cache groups."
                        )
                    first_state_spec = recurrent_children[0]
                    if not first_state_spec.is_uniform_with_collection(layer_specs):
                        raise ValueError(
                            "The recurrent layers in a uniform group have different cache settings. "
                            "Use separate cache groups."
                        )
                    group_spec = first_state_spec
                    recurrent_group_specs[group_idx] = group_spec
            else:
                layer_specs = {name: group_spec for name in group.layer_names}
            # The block-table trim keys off the layer spec TYPE, not the
            # sliding_window field. A FullAttentionSpec that carries a window
            # (an HMA-off merged group) stays full-width; only SlidingWindowSpec
            # layers opt into the trim. A UniformTypeKVCacheSpecs group exposes
            # window and dtype only through its children, so derive both from
            # the per-layer specs (single-valued for a plain group, where every
            # layer_specs value is the group spec itself).
            windows = {
                spec.sliding_window if isinstance(spec, SlidingWindowSpec) else None
                for spec in layer_specs.values()
            }
            dtypes = {getattr(spec, "dtype", None) for spec in layer_specs.values()}
            if len(windows) != 1 or len(dtypes) != 1:
                raise ValueError(
                    f"KV cache group {group_idx} mixes sliding windows or KV "
                    f"dtypes across layers: windows={sorted(windows, key=repr)}, "
                    f"dtypes={sorted(dtypes, key=repr)}"
                )
            group_sliding_windows.append(next(iter(windows)))
            group_kv_dtypes.append(next(iter(dtypes)))
            resolved_block_sizes.append(group_spec.block_size)
            max_num_blocks_per_req.append(
                group_spec.max_num_blocks_per_req(self.vllm_config, self.max_model_len)
                if isinstance(group_spec, MambaSpec)
                else None
            )
            for name in group.layer_names:
                if name in spec_by_layer:
                    raise ValueError(
                        f"layer {name!r} appears in more than one KV cache group"
                    )
                layer_spec = layer_specs[name]
                if not isinstance(
                    layer_spec, (FullAttentionSpec, SlidingWindowSpec, MambaSpec)
                ):
                    raise NotImplementedError(
                        f"The cache specification {type(layer_spec).__name__} is "
                        f"unsupported for layer {name!r}. Use a supported cache type."
                    )
                if getattr(layer_spec, "attention_chunk_size", None) is not None:
                    raise NotImplementedError(
                        "V2 standalone runner does not support chunked attention "
                        f"(attention_chunk_size={layer_spec.attention_chunk_size}) "
                        f"for layer {name!r}; such configs must route to V1"
                    )
                if layer_spec.block_size != group_spec.block_size:
                    raise ValueError(
                        f"KV block-size mismatch for layer {name!r}: "
                        f"group={group_spec.block_size}, layer={layer_spec.block_size}"
                    )
                spec_by_layer[name] = layer_spec
                group_of_layer[name] = group_idx
                group_layers.append(name)

        # DCP geometry: the slot mapping interleaves every group in runs of its
        # block size, the only granularity the DCP kernels and the KV connector
        # read. The constructor aligned the prefill buckets with the block size
        # known then, so align them again with the final one. Warmup compiles
        # the buckets after this point, and the largest one is kept or raises.
        if self._dcp_size > 1:
            from vllm_neuron.utils.bucket_utils import align_prefill_buckets_for_dcp

            interleave = getattr(
                self.vllm_config.parallel_config, "cp_kv_cache_interleave_size", 1
            )
            for group_index, block_size in enumerate(resolved_block_sizes):
                group = kv_cache_config.kv_cache_groups[group_index]
                if isinstance(spec_by_layer[group.layer_names[0]], MambaSpec):
                    continue
                if interleave != block_size:
                    raise ValueError(
                        "DCP on the V2 runner requires cp_kv_cache_interleave_size "
                        f"to equal the KV block size (interleave={interleave}, "
                        f"block_size={block_size})."
                    )
                self.num_batched_tokens_buckets = align_prefill_buckets_for_dcp(
                    self.num_batched_tokens_buckets, self._dcp_size * block_size
                )
            self.neuron_config.num_batched_tokens_buckets = list(
                self.num_batched_tokens_buckets
            )

        # three-way layer-name bijection: groups == KV tensors == model spec, no dups/extras.
        tensors = kv_cache_config.kv_cache_tensors
        num_blocks = kv_cache_config.num_blocks
        sizes = {tensor.size for tensor in tensors}
        if len(sizes) != 1:
            raise ValueError(
                "The KV cache tensors have different pool sizes. "
                f"Use one pool size; got {sizes}."
            )
        pool_size = next(iter(sizes))
        for tensor in tensors:
            layer_span = num_blocks * tensor.block_stride
            if tensor.layer_stride != layer_span:
                raise NotImplementedError(
                    "V2 standalone runner needs a layer-outermost KV layout "
                    f"(layer_stride={tensor.layer_stride}, "
                    f"num_blocks*block_stride={layer_span})"
                )
            if not tensor.layers:
                raise ValueError("KVCacheTensor.layers is empty")
            if (
                tensor.offset < 0
                or tensor.offset + len(tensor.layers) * layer_span > pool_size
            ):
                raise ValueError(
                    "A KV cache tensor extends outside its pool. "
                    "Use offsets and sizes that fit the pool."
                )

        # Layers whose regions start at the same byte alias one buffer. Cache groups
        # overlay each other, so co-tenants are the layers at equal
        # (offset + layer_index * layer_stride) across tensors.
        cotenants: dict[int, list[str]] = {}
        for tensor in tensors:
            for layer_index, name in enumerate(tensor.layers):
                start = tensor.offset + layer_index * tensor.layer_stride
                cotenants.setdefault(start, []).append(name)

        pooled_layers: list[str] = []
        for names in cotenants.values():
            # Two layers of the SAME group must not share one buffer: they use one block table, so a
            # shared buffer would alias their KV and corrupt state. Sharing is only valid across groups.
            seen_groups: set[int] = set()
            for name in names:
                g = group_of_layer.get(name)
                if g is not None and g in seen_groups:
                    raise ValueError(
                        f"KV buffer shared by two layers of the same group ({name!r}); "
                        "same-group layers must not share one KV buffer"
                    )
                seen_groups.add(g)
            pooled_layers.extend(names)
        if len(pooled_layers) != len(set(pooled_layers)):
            raise ValueError("a layer appears in more than one KV cache tensor")
        model_layers = {layer.name for layer in self.model.get_kv_spec().layers}
        if self._speculator is not None:
            model_layers |= set(self._speculator.layer_names)
        group_set = set(group_layers)
        pooled_set = set(pooled_layers)
        if not (group_set == pooled_set == model_layers):
            raise ValueError(
                "KV cache layer-name mismatch: "
                f"groups={sorted(group_set)}, tensors={sorted(pooled_set)}, "
                f"model={sorted(model_layers)}"
            )

        # The draft model reads one block table: its layers must share one
        # full-attention group. The check above puts every draft layer in a
        # group.
        draft_kv_group = None
        if self._speculator is not None:
            draft_groups = {group_of_layer[n] for n in self._speculator.layer_names}
            draft_kv_group = next(iter(draft_groups))
            if (
                len(draft_groups) != 1
                or group_sliding_windows[draft_kv_group] is not None
            ):
                raise NotImplementedError(
                    "V2 speculative decoding needs every draft layer in one "
                    f"full-attention KV cache group; got groups {draft_groups} "
                    f"with sliding windows {group_sliding_windows}"
                )

        # per-layer page footprint must equal the tensor's block stride; config.num_blocks
        # stays authoritative for the block count (checked per layer, not just layers[0],
        # so a mismatched co-tenant fails here, before allocation).
        for tensor in tensors:
            for name in tensor.layers:
                page = spec_by_layer[name].page_size_bytes
                if page != tensor.block_stride:
                    raise ValueError(
                        f"layer {name!r} page_size_bytes {page} does not match KV tensor "
                        f"block_stride {tensor.block_stride}; the scheduler block count "
                        f"({num_blocks}) is authoritative"
                    )

        recurrent_specs = {
            name: spec
            for name, spec in spec_by_layer.items()
            if isinstance(spec, MambaSpec)
        }
        # The engine core resolves the prefix match unit after the cache
        # specification, so check it against the checkpoint grid here.
        hash_block_size = getattr(kv_cache_config, "hash_block_size", None)
        for name, spec in recurrent_specs.items():
            check_state_checkpoint_grid(name, spec, hash_block_size)
        # Choose the segmented attention before the warmup traces a prefill
        # graph. A prefix hit inside a KV block needs the torch fallback.
        self._select_segmented_attention(
            spec_by_layer, getattr(kv_cache_config, "cache_hit_alignment_tokens", None)
        )
        dense_attention_pages = {
            name: page
            for name, spec in spec_by_layer.items()
            if (page := dense_attention_page_size(spec)) is not None
        }
        if recurrent_specs:
            # Give each attention layer that shares a recurrent buffer its own
            # K/V buffer, so attention never reads K/V from a recurrent page.
            # An attention layer without a recurrent co-tenant keeps its pool
            # buffer, which has the same contiguous K/V layout.
            sharing = {
                name
                for names in cotenants.values()
                if any(name in recurrent_specs for name in names)
                for name in names
                if name not in recurrent_specs
            }
            reserved = self._attention_layers_sharing_recurrent_buffers(
                kv_cache_config.kv_cache_groups
            )
            if sharing - reserved:
                # The worker reserved dense pages only for the layers that the
                # cache groups overlay on a recurrent buffer.
                raise ValueError(
                    "The KV cache tensors put attention layers "
                    f"{sorted(sharing - reserved)} on recurrent buffers, but the "
                    "cache groups do not. The KV budget has no dense pages for them."
                )
            for name in sorted(sharing):
                if name in dense_attention_pages:
                    continue
                page = dense_kv_page_size(spec_by_layer[name])
                if page is None:
                    raise ValueError(
                        f"The layer {name!r} shares a recurrent buffer but has "
                        "no dense K/V page. Use a full or sliding-window "
                        "attention cache."
                    )
                dense_attention_pages[name] = page
        for spec in recurrent_specs.values():
            # Check dtype alignment and state sizes without device allocation.
            carve_mamba_state_views(
                torch.empty(spec.page_size_bytes, dtype=torch.int8, device="meta"),
                spec,
            )

        # Shared views of one cache type must have the same physical layout.
        # A key-only (latent) cache and a K/V cache have different layouts.
        for names in cotenants.values():
            attention_signatures = {
                name: (
                    spec_by_layer[name].dtype,
                    spec_by_layer[name].num_kv_heads,
                    spec_by_layer[name].block_size,
                    spec_by_layer[name].head_size,
                    isinstance(spec_by_layer[name], MLAAttentionSpec),
                )
                for name in names
                if name not in recurrent_specs and name not in dense_attention_pages
            }
            # Recurrent layers of different groups can share a buffer with
            # different state layouts: a block ID belongs to one group at a
            # time, and each layer carves its views from its own spec. The
            # layers need the same page size, and the same carrier dtype,
            # because the model gets one carrier base for each allocation
            # (prepare_mamba_state_cache).
            state_signatures = {
                name: (
                    spec_by_layer[name].page_size_bytes,
                    mamba_state_carrier_dtype(spec_by_layer[name].dtypes),
                )
                for name in names
                if name in recurrent_specs
            }
            if len(set(attention_signatures.values())) > 1:
                raise ValueError(
                    "The attention layers of one KV buffer have different cache "
                    "layouts (dtype, num_kv_heads, block_size, head_size, "
                    f"key_only): {attention_signatures}. The layers of one buffer "
                    "use the same K/V views. Give each attention layer of the "
                    "buffer the same cache layout."
                )
            if len(set(state_signatures.values())) > 1:
                raise ValueError(
                    "The recurrent layers of one buffer have different page sizes "
                    "or different smallest state dtypes (page bytes, carrier dtype): "
                    f"{state_signatures}. Give each recurrent layout the same page "
                    "size and the same smallest state dtype."
                )

        # This is the first authoritative block geometry the worker receives. The constructor ran
        # before the executor applied Neuron's backend default, so configure the host block rows from
        # the same validated group specs that size the scheduler and device KV cache.
        self.request_state.configure_block_sizes(
            resolved_block_sizes,
            max_num_blocks_per_req=max_num_blocks_per_req,
        )
        self.block_sizes = list(resolved_block_sizes)
        self._group_sliding_windows = list(group_sliding_windows)
        # Trimmed kernel block-row width per group and decode row bucket: None
        # for full-attention groups, a {row_bucket: width} map for
        # sliding-window groups (the LNC floor depends on the row bucket).
        # Computed once here so runtime and synthetic warmup inputs agree by
        # construction on the compiled block-table shape.
        num_spec = self._num_spec_tokens if self._speculator is not None else 0
        self._swa_num_blocks = [
            (
                {
                    rows: compute_swa_num_blocks(
                        window,
                        size,
                        self.max_model_len,
                        num_decode_rows=rows,
                        dcp_size=self._dcp_size,
                        fp8_packed=fp8_packed_kv and dtype == torch.float8_e4m3fn,
                        num_spec_tokens=num_spec,
                    )
                    for rows in self.num_seqs_buckets
                }
                if window is not None
                else None
            )
            for window, size, dtype in zip(
                group_sliding_windows, resolved_block_sizes, group_kv_dtypes
            )
        ]
        # The jump-forward graph puts W tokens of a row at the end of the
        # window, like a verify row with W - 1 drafts, so its sliding-window
        # tables are sized the same way. The plain decode graph keeps the
        # narrower tables above.
        self._swa_num_blocks_jf = [
            (
                {
                    rows: compute_swa_num_blocks(
                        window,
                        size,
                        self.max_model_len,
                        num_decode_rows=rows,
                        dcp_size=self._dcp_size,
                        fp8_packed=fp8_packed_kv and dtype == torch.float8_e4m3fn,
                        num_spec_tokens=self._jf_width - 1,
                    )
                    for rows in self.num_seqs_buckets
                }
                if window is not None and self._jf_width
                else None
            )
            for window, size, dtype in zip(
                group_sliding_windows, resolved_block_sizes, group_kv_dtypes
            )
        ]

        # Stacked-KV (GK mega-decode) models allocate one buffer per HMA cache
        # group; the branch performs bind + publish itself.
        if getattr(self.model, "use_stacked_kv_cache", False):
            return self._initialize_stacked_kv_cache(kv_cache_config, num_blocks)

        # --- allocate (validation passed) ---
        kv_cache_config = deepcopy(kv_cache_config)
        for group_idx, spec in recurrent_group_specs.items():
            kv_cache_config.kv_cache_groups[group_idx].kv_cache_spec = spec
        # Recurrent typed bases must cover complete allocations. Separate buffers
        # also keep their element offsets below the complete KV pool size.
        backing = (
            None
            if recurrent_specs
            else torch.zeros(pool_size, dtype=torch.int8, device=self.device)
        )
        raw_by_layer: dict[str, torch.Tensor] = {}
        for start, names in cotenants.items():
            span = spec_by_layer[names[0]].page_size_bytes * num_blocks
            raw = (
                torch.zeros(span, dtype=torch.int8, device=self.device)
                if backing is None
                else backing[start : start + span]
            )
            for name in names:
                raw_by_layer[name] = raw
        if dense_attention_pages and getattr(
            self.vllm_config.cache_config, "num_gpu_blocks_override", None
        ):
            # The worker reserves dense pages from the measured budget. An
            # override replaces that budget, so it must leave room for them.
            logger.warning(
                "num_gpu_blocks_override is set. The %d dense attention buffers "
                "add %.2f GiB outside the block pool. Size the override for both.",
                len(dense_attention_pages),
                num_blocks * sum(dense_attention_pages.values()) / (1024**3),
            )
        for name, page in dense_attention_pages.items():
            raw_by_layer[name] = torch.zeros(
                num_blocks * page, dtype=torch.int8, device=self.device
            )

        # Reuse ONE raw.view(dtype) per (raw, dtype) so layers pooled on one buffer share a single
        # reinterpret (the AOTAutograd merge_view_inputs alias-merge; V1's closure).
        dtype_views: dict[tuple[int, torch.dtype], torch.Tensor] = {}

        def shared_dtype_view(raw: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            key = (id(raw), dtype)
            view = dtype_views.get(key)
            if view is None:
                view = raw.view(dtype)
                dtype_views[key] = view
            return view

        # Reuse EXACT slice objects for pooled layers (#3325). Re-slicing shared
        # storage per layer gives Dynamo overlapping inputs that AOTAutograd merges
        # into a whole-buffer synthetic base, widening a slot-sized KV update into a
        # full-buffer write. The pooled-signature preflight above guarantees every
        # co-tenant resolves to the same (dtype, kv_shape) key, so one (K, V) pair
        # backs every layer on a shared buffer. id(raw) is a safe key: raw_by_layer,
        # dtype_views, and kv_slices all hold references for the whole build.
        # (k, v, full): the k and v binding views, plus the whole (2, ...) tensor.
        # The model binds [k, v]. The KV connector (DI) registers the full tensor.
        # A key-only cache has the shape (1, ...) and no v view.
        kv_slices: dict[
            tuple[int, torch.dtype, tuple[int, ...]],
            tuple[torch.Tensor, torch.Tensor | None, torch.Tensor],
        ] = {}

        def shared_kv_slices(
            raw: torch.Tensor,
            dtype: torch.dtype,
            kv_shape: tuple[int, ...],
            k_view_shape: tuple[int, ...] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
            # k_view_shape (the packed FP8 K reshape) is a pure function of
            # (dtype, kv_shape, neuron_config.fp8_packed_kv), so the existing
            # key already dedupes it: every co-tenant passes the same value and
            # receives the exact same (possibly packed) K object. Mirrors V1's
            # _shared_packed_k memoization.
            key = (id(raw), dtype, kv_shape)
            slices = kv_slices.get(key)
            if slices is None:
                typed = shared_dtype_view(raw, dtype).view(kv_shape)
                k = (
                    typed[0].view(k_view_shape)
                    if k_view_shape is not None
                    else typed[0]
                )
                slices = (k, typed[1] if kv_shape[0] == 2 else None, typed)
                kv_slices[key] = slices
            return slices

        state_views: dict[tuple, list[torch.Tensor]] = {}

        def shared_state_views(
            raw: torch.Tensor, spec: MambaSpec
        ) -> list[torch.Tensor]:
            key = (
                id(raw),
                tuple(spec.shapes),
                tuple(spec.dtypes),
                spec.page_size_bytes,
            )
            views = state_views.get(key)
            if views is None:
                carved = carve_mamba_state_views(raw, spec)
                views = [
                    torch.as_strided(
                        shared_dtype_view(raw, dtype),
                        size=view.shape,
                        stride=view.stride(),
                        storage_offset=view.storage_offset(),
                    )
                    for view, dtype in zip(carved, spec.dtypes, strict=True)
                ]
                state_views[key] = views
            return views

        kv_caches: dict[str, list[torch.Tensor]] = {}
        # Full per-layer (2, ...) tensors for KV-connector registration (DI). The connector splits K/V
        # itself, so it wants the whole tensor, not the [k, v] model-binding view (mirrors MRv1's
        # _kv_cache_full_tensors / get_kv_cache_view_for_connector_registration).
        kv_cache_full_tensors: dict[str, torch.Tensor] = {}
        for group in kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                spec = spec_by_layer[name]
                if isinstance(spec, MambaSpec):
                    raw = raw_by_layer[name]
                    kv_caches[name] = shared_state_views(raw, spec)
                    kv_cache_full_tensors[name] = raw
                    continue
                # A key-only (MLA) layer keeps one cache and no V, as its spec
                # budgets (LayerSpec.key_only).
                num_caches = 1 if isinstance(spec, MLAAttentionSpec) else 2
                kv_shape = (
                    num_caches,
                    num_blocks,
                    spec.num_kv_heads,
                    spec.block_size,
                    spec.head_size,
                )
                # Packed FP8 K: swizzled 5-D view, two tokens per BF16-width
                # slot. Same element count as the unpacked K slice
                # (block_size // 2 * 2 == block_size); V stays unpacked. The
                # model's bind_kv_cache derives fp8_packed from the K/V rank
                # delta, as on V1.
                k_view_shape = (
                    (
                        num_blocks,
                        spec.num_kv_heads,
                        spec.block_size // 2,
                        spec.head_size,
                        2,
                    )
                    if fp8_packed_kv and spec.dtype == torch.float8_e4m3fn
                    else None
                )
                k_cache, v_cache, typed = shared_kv_slices(
                    raw_by_layer[name],
                    spec.dtype,
                    kv_shape,
                    k_view_shape,
                )
                if v_cache is None:
                    # A key-only layer binds a 1-element list. The connector
                    # gets the one blocks-first slab, as for one K slab.
                    kv_caches[name] = [k_cache]
                    kv_cache_full_tensors[name] = typed[0]
                else:
                    kv_caches[name] = [k_cache, v_cache]
                    kv_cache_full_tensors[name] = typed

        # --- bind + publish (last) ---
        recurrent_page_state = self._make_accepted_recurrent_pages(kv_cache_config)
        self.model.bind_kv_cache(kv_caches)
        if self._speculator is not None:
            self._speculator.bind_kv_cache(kv_caches)
        self._kv_cache_config = kv_cache_config
        self.kv_caches = kv_caches
        self._kv_cache_raw_tensors = raw_by_layer
        self._kv_cache_page_copy_layout_cache = None
        self._kv_cache_zero_storages = self._zeroed_cache_carriers(
            spec_by_layer, raw_by_layer, recurrent_specs, dense_attention_pages
        )
        self._recurrent_read_pages_by_group = recurrent_page_state
        # Compose the KV connector AFTER publish (DI). No-op when no KV-transfer group is
        # present; otherwise ActiveKVConnector registers the full (2, ...) views. Reused verbatim from
        # upstream MRv2 -- the connector is device-neutral and set_host_xfer_buffer_ops self-neuters on
        # Neuron (device-to-device transfer).
        self.kv_connector = get_kv_connector(self.vllm_config, kv_cache_full_tensors)
        self._register_kv_connector_hooks()
        return kv_caches

    def _register_kv_connector_hooks(self) -> None:
        """Give a CPU offloading connector this runner's async-output drain.

        Called by both KV cache layouts, after the connector is created. A no-op
        without a KV transfer group, or with a connector that takes no drain.

        Example:
            >>> runner._register_kv_connector_hooks()  # doctest: +SKIP
        """
        if has_kv_transfer_group():
            neuron_offloading_connector.register_async_output_drain(
                get_kv_transfer_group(), self._drain_async_output_before_kv_copy
            )

    @staticmethod
    def _zeroed_cache_carriers(
        spec_by_layer: dict,
        raw_by_layer: dict[str, torch.Tensor],
        recurrent_specs: dict,
        dense_attention_pages: dict[str, int],
    ) -> set[int]:
        """Return the storage of each carrier whose new blocks must be zeroed.

        vLLM zeroes new attention blocks because a page can hold bytes of
        another cache type. Here that happens only in a pool buffer that
        attention layers of two dtypes share. A dense K/V buffer, a recurrent
        page and a single-dtype pool buffer only ever hold their own data.

        Args:
            spec_by_layer: Cache specification of each layer.
            raw_by_layer: Byte buffer of each layer.
            recurrent_specs: Specifications of the recurrent layers.
            dense_attention_pages: Dense page size of each layer with a
                separate dense K/V buffer.

        Returns:
            The storage key of each carrier that needs zeroing.
        """
        from .neuron_cache_page_copy import cache_storage_key

        pool_dtypes: dict[int, set[torch.dtype]] = {}
        for name, spec in spec_by_layer.items():
            if name in recurrent_specs or name in dense_attention_pages:
                continue
            storage = cache_storage_key(raw_by_layer[name])
            pool_dtypes.setdefault(storage, set()).add(spec.dtype)
        return {storage for storage, dtypes in pool_dtypes.items() if len(dtypes) > 1}

    def _make_accepted_recurrent_pages(self, kv_cache_config) -> tuple:
        """Allocate the accepted recurrent page ID of each slot for speculation.

        Returns:
            One ``[slots]`` int32 tensor per recurrent group and ``None`` per
            attention group, or ``()`` without speculation or recurrent state.
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        if self._speculator is None or not any(
            isinstance(group.kv_cache_spec, MambaSpec)
            for group in kv_cache_config.kv_cache_groups
        ):
            return ()
        return tuple(
            torch.zeros(
                self.request_state.num_state_rows,
                dtype=torch.int32,
                device=self.device,
            )
            if isinstance(group.kv_cache_spec, MambaSpec)
            else None
            for group in kv_cache_config.kv_cache_groups
        )

    def get_dense_attention_bytes_per_block(self, kv_cache_groups: list) -> int:
        """Return the extra dense attention bytes for each KV block.

        Args:
            kv_cache_groups: Scheduler cache groups before allocation.

        Returns:
            Extra bytes for dense pages outside the scheduler pool.

        Example:
            >>> extra = runner.get_dense_attention_bytes_per_block(groups)
        """
        from vllm.v1.kv_cache_interface import (
            MambaSpec,
            UniformTypeKVCacheSpecs,
        )

        from .neuron_kv_cache_allocation import (
            dense_attention_page_size,
            dense_kv_page_size,
        )

        if getattr(getattr(self, "model", None), "use_stacked_kv_cache", False):
            return 0
        shared = self._attention_layers_sharing_recurrent_buffers(kv_cache_groups)
        dense_bytes = 0
        for group in kv_cache_groups:
            group_spec = group.kv_cache_spec
            for name in group.layer_names:
                spec = (
                    group_spec.kv_cache_specs[name]
                    if isinstance(group_spec, UniformTypeKVCacheSpecs)
                    else group_spec
                )
                if isinstance(spec, MambaSpec):
                    continue
                page = dense_attention_page_size(spec)
                if page is None and name in shared:
                    page = dense_kv_page_size(spec)
                dense_bytes += page or 0
        return dense_bytes

    @staticmethod
    def _attention_layers_sharing_recurrent_buffers(kv_cache_groups: list) -> set[str]:
        """Return the attention layers that share a pool buffer with a recurrent layer.

        vLLM overlays the cache groups on one pool, so layer ``i`` of each
        group uses buffer ``i``. An attention layer shares a recurrent buffer
        when its index is below the length of the longest recurrent group.
        The worker reserves dense pages for these layers, and the runner
        checks the allocated tensors against the same set.

        Args:
            kv_cache_groups: Scheduler cache groups.

        Returns:
            The names of the attention layers that need a dense K/V buffer.

        Example:
            >>> runner._attention_layers_sharing_recurrent_buffers(groups)
            {'attention.0'}
        """
        from vllm.v1.kv_cache_interface import MambaSpec, iter_layer_specs

        def is_recurrent(group) -> bool:
            return any(
                isinstance(spec, MambaSpec)
                for spec in iter_layer_specs(group.kv_cache_spec)
            )

        recurrent_rows = max(
            (
                len(group.layer_names)
                for group in kv_cache_groups
                if is_recurrent(group)
            ),
            default=0,
        )
        return {
            name
            for group in kv_cache_groups
            if not is_recurrent(group)
            for index, name in enumerate(group.layer_names)
            if index < recurrent_rows
        }

    def needs_dense_attention_pages(self, kv_cache_specs: dict) -> bool:
        """Return whether a cache can need a separate dense attention page.

        The layer specifications come before vLLM unifies the page sizes, so an
        attention page is not padded yet. vLLM pads a page only when the page
        sizes differ. A hybrid model always needs dense pages. Check all three
        cases.

        Args:
            kv_cache_specs: Cache specifications by layer name.

        Returns:
            True when an attention layer has a padded page, when page
            unification can pad one, or for a hybrid model.

        Example:
            >>> runner.needs_dense_attention_pages(runner.get_kv_cache_spec())
            False
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        from .neuron_kv_cache_allocation import dense_attention_page_size

        if getattr(getattr(self, "model", None), "use_stacked_kv_cache", False):
            return False
        specs = list(kv_cache_specs.values())
        if len({spec.page_size_bytes for spec in specs}) > 1:
            return True
        if any(isinstance(spec, MambaSpec) for spec in specs) and not all(
            isinstance(spec, MambaSpec) for spec in specs
        ):
            return True
        return any(dense_attention_page_size(spec) for spec in specs)

    def _initialize_stacked_kv_cache(
        self, kv_cache_config, num_blocks: int
    ) -> dict[str, list[torch.Tensor]]:
        """Allocate the GK KV cache: one buffer per HMA cache group.

        Mirrors V1's ``_initialize_stacked_kv_cache``. ``model.gk_kv_layout``
        selects the layout. "per_buffer" (c128) makes one base-0
        ``[2, nb, kv, block, d]`` allocation for each group, so DI/NIXL
        registers one storage per group. "stacked" (c512, c1024) makes one
        ``[2, group_size, nb, kv, block, d]`` allocation, and buffer i is its
        slice ``[:, i]``. A paired (even-SWA / odd-full) layer pair shares one
        buffer. Packed FP8 K is a pure trailing 5-D view (``bind_kv_cache``
        infers packed from ``k.dim() == v.dim()+1``).

        With speculative decoding, the spec-decode kernel (c128spec) reads one
        stacked K cache and one stacked V cache. So the model with aux layers
        reports the "stacked" layout for c128 too, and it gets the stacked caches.
        c128spec maps layer ``i`` to buffer ``i // 2`` of the stack, so the
        stack holds the target buffers only, and each draft layer gets its own
        buffer outside the stack. The draft buffers go to the speculator and to
        the KV connector, which transfers the draft KV of the prompt.

        The buffer count is the number of distinct buffer identities, not
        ``len(tensors)``. ``_kv_buffer_identity`` comes from the V1 runner
        rather than a second copy here: both paths must agree on which layers
        share a buffer, and a duplicated rule is how they drift apart.
        """
        from copy import deepcopy

        from vllm_neuron.vllm.worker.neuron_model_runner import (
            _kv_buffer_identity,
            _kv_tensor_layer_names,
        )

        kv_cache_config = deepcopy(kv_cache_config)
        tensors = kv_cache_config.kv_cache_tensors
        if not tensors:
            raise ValueError("The GK KV path needs at least one KV cache tensor")
        # Uniform allocation: every group must share one (dtype, kv, block, d).
        specs = [g.kv_cache_spec for g in kv_cache_config.kv_cache_groups]
        geometries = {
            (s.dtype, s.num_kv_heads, s.block_size, s.head_size) for s in specs
        }
        if len(geometries) > 1:
            raise ValueError(
                f"GK stacking assumes uniform KV geometry across groups; got {geometries}"
            )
        spec = specs[0]
        page = spec.page_size_bytes  # ALREADY includes the K+V factor of 2

        sizes = {t.size for t in tensors}
        if len(sizes) != 1:
            raise ValueError(f"The GK KV path needs a uniform size; got {sizes}")

        # Reject the block-outermost layout: it strides a layer's bytes inside
        # each block, which a contiguous per-buffer allocation cannot address.
        for t in tensors:
            layer_stride = getattr(t, "layer_stride", None)
            block_stride = getattr(t, "block_stride", 0)
            layer_outermost = (
                block_stride == 0
                if layer_stride is None
                else layer_stride >= block_stride
            )
            if not layer_outermost:
                raise ValueError(
                    "The GK KV path needs a layer-outermost KV layout; got layer_stride "
                    f"{layer_stride} and block_stride {block_stride}"
                )

        # One buffer per distinct identity, so a paired even-SWA and odd-full
        # layer share one. The draft layers are not in this count.
        draft_layers = (
            set(self._speculator.layer_names) if self._speculator is not None else ()
        )
        buffer_of: dict[tuple, int] = {}
        buffer_of_layer: dict[str, int] = {}
        draft_identity: dict[str, tuple] = {}
        for tensor_index, t in enumerate(tensors):
            names = _kv_tensor_layer_names(t)
            for layer_index, name in enumerate(names):
                key = _kv_buffer_identity(t, tensor_index, layer_index)
                if name in draft_layers:
                    draft_identity[name] = key
                else:
                    buffer_of_layer[name] = buffer_of.setdefault(key, len(buffer_of))
            # With a layer stride a tensor spans one buffer per named layer,
            # else it IS the buffer. With a draft, an aliased tensor reports the
            # whole pool, which holds more buffers than the tensor names: the
            # draft layer adds one buffer to its full-attention group.
            spanned = len(names) if getattr(t, "layer_stride", None) is not None else 1
            want = num_blocks * page * spanned
            if t.size != want and (
                self._speculator is None
                or t.size % (num_blocks * page)
                or t.size < want
            ):
                raise ValueError(
                    f"KV tensor size {t.size} != num_blocks {num_blocks} x page {page} "
                    f"x {spanned} buffer(s); the scheduler block count is authoritative"
                )
        shared = sorted(n for n, key in draft_identity.items() if key in buffer_of)
        if shared:
            raise ValueError(
                f"The draft KV layers {shared} share a buffer with a target layer. "
                "The GK KV path needs a separate buffer for each draft layer."
            )
        # Aliased cache groups each report the whole pool, so take the largest
        # size and not the sum.
        aliased = getattr(tensors[0], "layer_stride", None) is not None
        budget = max(sizes) if aliased else sum(t.size for t in tensors)

        kv = spec.num_kv_heads
        block = spec.block_size
        d = spec.head_size
        group_size = len(buffer_of)

        packed = (
            bool(getattr(self.neuron_config, "fp8_packed_kv", False))
            and spec.dtype == torch.float8_e4m3fn
        )
        # The model reports the layout that its kernels read: c512 and c1024, and
        # c128spec, the kernel of a GK verify step, read the stack. The worker caps
        # the KV budget from the same property, so the cap and the allocation agree.
        stacked = getattr(self.model, "gk_kv_layout", "per_buffer") == "stacked"
        logger.info(
            "[GK][V2] KV cache: packed=%s group_size=%d num_blocks=%d kv=%d "
            "block=%d d=%d stacked=%s draft_layers=%s",
            packed,
            group_size,
            num_blocks,
            kv,
            block,
            d,
            stacked,
            sorted(draft_identity),
        )

        if stacked:
            # The c512 and c1024 kernels take ONE K and ONE V tensor for all buffers, so make one
            # allocation: the K half, then the V half. Buffer i is the slice [:, i], in the same
            # layer order, so DI/NIXL registers its K and V slabs as for the per-buffer layout.
            kv_stack = torch.zeros(
                2,
                group_size,
                num_blocks,
                kv,
                block,
                d,
                dtype=spec.dtype,
                device=self.device,
            )
            group_bufs = [kv_stack[:, i] for i in range(group_size)]
            logger.info(
                "[GK][V2] KV layout=stacked: one %s allocation", tuple(kv_stack.shape)
            )
        else:
            # One [2, nb, kv, block, d] tensor per HMA group, each its own base-0
            # allocation. Per-layer shape lets DI/NIXL register each group's storage.
            group_bufs = [
                torch.zeros(
                    2, num_blocks, kv, block, d, dtype=spec.dtype, device=self.device
                )
                for _ in range(group_size)
            ]
        # Each draft layer gets its own base-0 buffer in the target geometry.
        draft_bufs = {
            name: torch.zeros(
                2, num_blocks, kv, block, d, dtype=spec.dtype, device=self.device
            )
            for name in draft_identity
        }
        total_bytes = sum(
            buf.numel() * buf.element_size()
            for buf in [*group_bufs, *draft_bufs.values()]
        )
        if total_bytes != budget:
            raise ValueError(
                f"GK per-buffer KV bytes {total_bytes} != planner budget {budget}"
            )

        def k_view(buf: torch.Tensor) -> torch.Tensor:
            # Packed FP8: view the K half [nb, kv, block, d] as
            # [nb, kv, block//2, d, 2] (same numel); V stays 4-D.
            return buf[0].view(num_blocks, kv, block // 2, d, 2) if packed else buf[0]

        kv_caches: dict[str, list[torch.Tensor]] = {}
        # Full per-layer (2, nb, ...) tensors for KV-connector registration (DI):
        # the connector splits K/V itself, so it needs the whole per-group
        # buffer, not the [k, v] model-binding view. Mirrors V1's path.
        kv_cache_full_tensors: dict[str, torch.Tensor] = {}
        K_list = [k_view(gb) for gb in group_bufs]
        V_list = [gb[1] for gb in group_bufs]
        for layer_name, i in buffer_of_layer.items():
            kv_caches[layer_name] = [K_list[i], V_list[i]]
            kv_cache_full_tensors[layer_name] = group_bufs[i]
        for layer_name, buf in draft_bufs.items():
            kv_caches[layer_name] = [k_view(buf), buf[1]]
            kv_cache_full_tensors[layer_name] = buf

        # --- bind + publish (last) ---
        self.model.bind_kv_cache(kv_caches)
        self.model.set_kv_cache_buffers(K_list, V_list)
        if stacked:
            K_stack = kv_stack[0]
            if packed:
                K_stack = K_stack.view(group_size, num_blocks, kv, block // 2, d, 2)
            self.model.set_kv_cache_stack(K_stack, kv_stack[1])
        if self._speculator is not None:
            self._speculator.bind_kv_cache(kv_caches)
        self._kv_cache_config = kv_cache_config
        self.kv_caches = kv_caches
        self._kv_cache_raw_tensors = {}
        self._kv_cache_page_copy_layout_cache = None
        self._kv_cache_zero_storages = set()
        # Connector AFTER publish, as in the pooled path. GK is decode-only and
        # receives KV via DI; no-op when no KV-transfer group is present.
        self.kv_connector = get_kv_connector(self.vllm_config, kv_cache_full_tensors)
        self._register_kv_connector_hooks()
        return kv_caches

    # ------------------------------------------------------------------
    # Execute and sample: async two-phase loop.
    # ------------------------------------------------------------------
    @contextlib.contextmanager
    def _serve_forward_guard(self):
        """Apply the serving guard around forward calls.

        Yields:
            None: Control while the serving guard is active.
        """
        if self._is_cpu_mode() or self._is_synthetic_model:
            yield
            return
        with model_forward_context(self.vllm_config):
            yield

    def _set_compiler_args(self, hlo2tensorizer_opts: str) -> None:
        """Set the neuronx-cc arguments and the per-graph policy of the model.

        Args:
            hlo2tensorizer_opts: ``--internal-hlo2tensorizer-options`` value
                built so far.
        """
        # The native GK decode graph takes no FSDP tag on the sampling
        # all-gather, --model-type=generic and the DMA-order constraint file.
        # Keep the argument order below for it: the GK DMA-order schedule was
        # tuned on a graph compiled with these arguments in this order.
        native_gk_decode = (
            envs.is_native_backend()
            and not envs.VLLM_NEURON_CPU_MODE
            and getattr(self.model, "use_stacked_kv_cache", False)
        )
        if native_gk_decode:
            hlo2tensorizer_opts += " --enable-annotate-fsdp-cc=false"
        self.compile_options["compiler_args"] = [
            "--auto-cast=none",
            "--verbose=35",
            f"-O{self.vllm_config.optimization_level.value}",
            f"--internal-hlo2tensorizer-options={hlo2tensorizer_opts}",
            "--internal-backend-options=--enable-nested-dynamic-loop",
        ]
        if native_gk_decode:
            self.compile_options["compiler_args"].append("--model-type=generic")
        # The compiler arguments that the GK kernel variant needs (see gk_compiler_args).
        self.compile_options["compiler_args"] += list(
            getattr(self.model, "gk_compiler_args", ())
        )
        logger.info(
            "neuronx-cc optlevel -O%s (from vLLM optimization_level)",
            self.vllm_config.optimization_level.value,
        )
        # Lite adds --logical-nc-config after these arguments at each compile, from
        # NEURON_LOGICAL_NC_CONFIG. On the GK decode graph the argument then comes
        # after the DMA-order arguments.

        # Per-graph compiler args: a model's compiler_args_for(graph_type,
        # example_inputs, base) can raise -O per graph (e.g. decode/vision -O3).
        # An explicit caller optimization level wins, so enable the policy only
        # when the level was not set explicitly. resolve_graph_compiler_args()
        # reads these.
        base_model_for_opt = getattr(self.model, "_orig_mod", self.model)
        opt_level_explicit = getattr(
            self.vllm_config, "_neuron_optimization_level_explicit", False
        )
        policy = getattr(base_model_for_opt, "compiler_args_for", None)
        per_graph = not opt_level_explicit and policy is not None
        self._per_graph_compiler_args = per_graph
        self._compiler_args_policy = policy if per_graph else None
        if per_graph:
            base_model_for_opt._neuron_base_compiler_args = list(
                self.compile_options["compiler_args"]
            )
        logger.info("per-graph compiler-args policy=%s", "on" if per_graph else "off")
        if native_gk_decode:
            self._append_mega_decode_dma_order_args()

    def _append_mega_decode_dma_order_args(self) -> None:
        """Add the mega-decode DMA-order arguments to the compile options.

        ``VLLM_NEURON_MEGA_DMA_ORDER_DERIVE=1`` emits the compiler's own order. ``VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE``
        applies a constraint file, paired with the BIR SBUF allocator unless
        ``VLLM_NEURON_MEGA_SBUF_ALLOC`` is off.
        """
        args = self.compile_options["compiler_args"]
        if envs.VLLM_NEURON_MEGA_DMA_ORDER_DERIVE:
            args += [
                '--internal-dma-order-constraints={"timing_mode":2}',
                "--internal-bir-enable-sb-allocation",
            ]
            logger.info("mega decode DMA-order DERIVE mode (timing_mode:2)")
            return
        dma_order_file = (
            envs.VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE or ""
        ).strip()
        if not dma_order_file:
            return
        dma_order_file = os.path.abspath(dma_order_file)
        for i, arg in enumerate(args):
            if arg.startswith("--internal-backend-options="):
                args[i] = arg + f" --dma-order-constraint-file={dma_order_file}"
                args[i] += " --chain-xbar-transpose-all-collectives=true"
                break
        args.append("--native-int64=disabled")
        sb_alloc = envs.VLLM_NEURON_MEGA_SBUF_ALLOC
        if sb_alloc:
            args += ["--internal-bir-enable-sb-allocation"]
        # The constraint pass reports each bind at INFO, which the backend
        # logfile hides unless the verbosity is explicit.
        args += ["--logfile-verbose=20"]
        logger.info(
            "mega decode DMA-order constraints file: %s (sb-allocation=%s)",
            dma_order_file,
            "on" if sb_alloc else "off",
        )

    def resolve_graph_compiler_args(self, graph_type):
        """Return the concrete compiler arguments for ``graph_type``.

        Mirrors ``NeuronModelRunner.resolve_graph_compiler_args``. Read the
        base arguments from the compile options and delegate to the model's
        ``compiler_args_for`` policy. Return ``None`` when per-graph tuning is
        off (an explicit optimization level, or a model with no policy) or the
        graph type is ``None``, so the caller leaves the base arguments
        untouched.
        """
        if not getattr(self, "_per_graph_compiler_args", False) or graph_type is None:
            return None
        base = list((self.compile_options or {}).get("compiler_args") or [])
        return self._compiler_args_policy(graph_type, None, base)

    def _run_forward_adapter(
        self,
        model_input,
        stateless_plan: DecodeRowPlan | None = None,
        stateless_future: torch.Tensor | None = None,
        state_tensors: dict | None = None,
    ):
        """Invoke the serving graph with one fixed-shape model input.

        With the stateless decode graph, a decode input runs the model compiled
        on its own. ``stateless_plan`` and ``stateless_future`` carry the
        reorder operands of a real step; warmup passes neither and gets the
        no-op reorder. ``state_tensors`` replaces the live state tensors of
        the forward adapter (see :meth:`_build_forward_adapter_kwargs`); the
        stateless decode graph reads no state.
        """
        if self._runs_stateless_decode(model_input):
            return self._stateless_decode_model(
                **self._build_stateless_decode_kwargs(
                    model_input,
                    stateless_plan,
                    stateless_future,
                    stage=stateless_plan is not None,
                )
            )
        output = self._forward_adapter(
            **self._build_forward_adapter_kwargs(
                model_input, state_tensors=state_tensors
            )
        )
        if self._recurrent_read_pages_by_group:
            # A hybrid graph returns (outputs, accepted recurrent pages). Keep
            # the pages only when the graph read the live ones.
            output, pages = output
            if not state_tensors or not any(
                name.startswith("recurrent_read_pages_") for name in state_tensors
            ):
                self._recurrent_read_pages_by_group = pages
        return output

    def _runs_stateless_decode(self, model_input: NeuronModelInput) -> bool:
        """Return True when ``model_input`` runs the stateless decode graph."""
        return (
            getattr(self, "_stateless_decode", False)
            and not model_input.is_prefill
            and not model_input.spec_width
            and not model_input.jf_width
        )

    def _use_stateless_decode(self) -> bool:
        """Return whether decode runs the stateless decode graph.

        A giga-kernel (GK) decode model runs it unless a speculator is set:
        with speculative decoding, the V2 verify graph calls the GK spec-decode
        kernel. Every other model runs the decode graph of the forward adapter.

        Raises:
            RuntimeError: If a GK decode model needs a feature that the
                stateless decode graph does not provide.
        """
        if not getattr(self.neuron_config, "gk_decode", False):
            return False
        # The giga-kernel requirements already refuse jump-forward decoding on
        # either runner, because the kernel has no jump-forward graph.
        if getattr(self.neuron_config, "max_jump_forward_tokens", 0) > 0:
            raise RuntimeError(
                "Giga-kernel decode does not support jump-forward decoding. Set "
                "max_jump_forward_tokens to 0, or remove gk_decode."
            )
        if self._speculator is not None:
            logger.info("GK speculative decoding runs the V2 verify graph")
            return False
        unsupported = []
        if self._is_pooling:
            unsupported.append("pooling")
        if self._emit_debug_logits:
            unsupported.append("debug logits")
        if (
            getattr(self, "_rope_state", None) is not None
            or getattr(self, "_encoder_runner", None) is not None
        ):
            unsupported.append("multimodal inputs")
        if getattr(self, "_prompt_embeds", None) is not None:
            unsupported.append("prompt embeddings")
        if getattr(self.model, "supports_async_reorder", False) is not True:
            unsupported.append("a model without the in-graph async reorder")
        if unsupported:
            raise RuntimeError(
                "Giga-kernel decode on the V2 runner does not support "
                f"{', '.join(unsupported)}. Set VLLM_USE_V2_MODEL_RUNNER=0 to "
                "serve it on the V1 runner."
            )
        logger.info(
            "GK decode runs the stateless decode graph, which commits no request state"
        )
        return True

    def _stateless_lm_head_dp_size(self) -> int:
        """Return the LM-head data-parallel degree of the model."""
        return int(getattr(self.model, "lm_head_dp_size", 1) or 1)

    def _stateless_exchanges_logit_mask(self) -> bool:
        """Return whether the ranks exchange the structured-output mask.

        With LM-head data parallelism the model gathers the rows of the LM-head
        DP group, but each rank samples its own vocabulary shard, so a rank
        needs the mask of every row in the group for its own shard.
        """
        return (
            bool(self._enable_structured_outputs)
            and self._stateless_lm_head_dp_size() > 1
        )

    def _stateless_mask_send_buffer(
        self, shard_mask: Callable[[int, int], np.ndarray]
    ) -> np.ndarray:
        """Build this rank's send buffer of the LM-head DP mask exchange."""
        model = self.model
        return lm_head_dp_mask_send_buffer(
            shard_mask,
            int(model.lm_head_tp_rank),
            int(model.lm_head_tp_group.world_size),
            self._stateless_lm_head_dp_size(),
            int(model.lm_head.out_features_per_rank),
        )

    def _exchange_lm_head_dp_mask(self, send: np.ndarray) -> np.ndarray:
        """Exchange the mask over the CPU group of the LM-head DP group.

        Every rank of the group calls this once for each decode dispatch, an
        idle rank's dummy dispatch included, so the all-to-all always has its
        full group.
        """
        send_u8 = torch.from_numpy(np.ascontiguousarray(send, dtype=np.uint8))
        recv_u8 = torch.empty_like(send_u8)
        torch.distributed.all_to_all_single(
            recv_u8, send_u8, group=self.model.lm_head_dp_group.cpu_group
        )
        return recv_u8.numpy().astype(bool)

    def _stateless_logit_mask(
        self,
        model_input: NeuronModelInput,
        upload: Callable[..., torch.Tensor],
        stage: bool,
    ) -> torch.Tensor | None:
        """Return the logit mask of one stateless decode call.

        Without LM-head data parallelism, the call takes the step's
        ``[rows, shard]`` mask. With it, the call takes the exchanged
        ``[lm_head_dp_size * rows, shard]`` mask; warmup, compile and capture
        (``stage=False``) take an all-True mask of that shape and exchange
        nothing.
        """
        if not self._enable_structured_outputs:
            return None
        num_rows = int(model_input.sampling_positions.shape[0])
        if not self._stateless_exchanges_logit_mask():
            if model_input.logit_mask is not None:
                return model_input.logit_mask
            return self._noop_logit_mask(num_rows, model_input.positions.device)
        _, width = self._logit_mask_vocab_shard()
        all_true = np.ones(
            (self._stateless_lm_head_dp_size() * num_rows, width), dtype=bool
        )
        if not stage:
            return upload("logit_mask", all_true)
        send = model_input.logit_mask_send
        return upload(
            "logit_mask",
            self._exchange_lm_head_dp_mask(all_true if send is None else send),
        )

    def _build_stateless_decode_kwargs(
        self,
        model_input: NeuronModelInput,
        plan: DecodeRowPlan | None = None,
        future: torch.Tensor | None = None,
        *,
        stage: bool,
    ) -> dict:
        """Build the GK model's decode arguments for one decode input.

        The GK decode graph takes int32 input IDs, int64 positions, the
        attention metadata with ``cached_seq_len`` and ``kv_segment_size``,
        ``[B, 3]`` sampling parameters, a 0-d rank, the three reorder operands
        and the structured-output mask (None when structured outputs are off).
        Without a plan, use the no-op reorder (identity permutation, all-True
        mask, zero future), as warmup and idle ranks do.

        Args:
            model_input: Fixed-shape decode operands of the step.
            plan: Host reorder operands of a real step, or None.
            future: Previous decode output that the plan reorders, or None for
                a zero future.
            stage: Write the operands into the persistent step buffers.

        Returns:
            The keyword arguments of the model's forward.
        """
        num_rows = model_input.padded_num_reqs
        device = model_input.positions.device

        def upload(name, host, *key):
            return self._upload_operand(("stateless", name, *key), host, device, stage)

        attn_metadata = self._build_step_attention_metadata(model_input)
        # One metadata dict is shared by all layers of a KV group.
        group_metas = list({id(m): m for m in attn_metadata.values()}.values())
        for group_index, meta in enumerate(group_metas):
            # The model does not read these two fields. Keep them, with a new
            # tensor per group, so the traced inputs stay those of the graph the
            # GK DMA-order schedule was tuned on.
            meta["cached_seq_len"] = upload(
                "cached_seq_len", np.zeros((1, 1), dtype=np.int32), group_index
            )
            meta["kv_segment_size"] = 0

        if plan is None:
            input_ids = np.zeros(num_rows, dtype=np.int32)
            perm = np.arange(num_rows, dtype=np.int64)
            mask = np.ones(num_rows, dtype=bool)
            sampling = np.zeros((num_rows, SAMPLING_PARAM_COLUMNS), dtype=np.float32)
        else:
            input_ids, perm, mask = plan.host_input_ids, plan.perm, plan.mask
            sampling = self._stateless_state.host_sampling_params(
                model_input.idx_mapping_np.astype(np.int64), num_rows
            )
        if future is None:
            # A separate tensor from input_ids: torch.compile drops a duplicate
            # placeholder, which would change the graph's inputs.
            future = upload("future", np.zeros(num_rows, dtype=np.int32))
        positions = np.zeros(num_rows, dtype=np.int64)
        positions[:] = model_input.sample_position_ids[:num_rows]
        return {
            "input_ids": upload("input_ids", input_ids),
            "positions": upload("positions", positions),
            "attn_metadata": attn_metadata,
            "sampling_positions": model_input.sampling_positions,
            "sampling_params": upload("sampling_params", sampling),
            "spec_decode_metadata": None,
            "rank": self._stateless_rank_tensor(device),
            "async_reorder_future": future,
            "async_reorder_perm": upload("perm", perm),
            "async_reorder_mask": upload("mask", mask),
            "logit_mask": self._stateless_logit_mask(model_input, upload, stage),
        }

    def _build_forward_adapter_kwargs(
        self,
        model_input: NeuronModelInput,
        *,
        state_device: torch.device | None = None,
        state_tensors: dict | None = None,
    ) -> dict:
        """Build arguments for one forward-adapter call.

        Args:
            model_input: Fixed-shape operands for one step.
            state_device: Device for state-shaped placeholder tensors. When
                omitted, use the live request-state tensors.
            state_tensors: Named replacement state tensors. Idle-rank DP
                dummies pass their persistent private set so the adapter's
                unconditional in-place state writes (token_ids.index_put_,
                count updates) never alias live request state. Warmup passes
                fresh zero counts (see :meth:`_warmup_state_tensors`).

        Returns:
            Arguments accepted by :class:`NeuronForwardAdapter`.
        """
        attn_metadata = self._build_step_attention_metadata(model_input)
        rs = self.request_state

        def state_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
            if state_tensors is not None:
                return state_tensors[name]
            if state_device is None:
                return tensor
            return torch.empty(tensor.shape, dtype=tensor.dtype, device=state_device)

        rank = (
            self._rank_tensor()
            if state_device is None
            else torch.empty((1,), dtype=torch.int32, device=state_device)
        )
        prompt_embeds_kwargs = (
            {
                "inputs_embeds": model_input.inputs_embeds,
                "is_token_ids": model_input.is_token_ids,
            }
            if model_input.inputs_embeds is not None
            else {}
        )
        if self._is_pooling:
            # NeuronPoolingForwardAdapter: a prefill graph with no sampling
            # and no state commit.
            return {
                "positions": model_input.positions,
                "attn_metadata": attn_metadata,
                "input_valid_mask": model_input.input_valid_mask,
                "token_store": state_tensor("token_store", rs.token_ids),
                "rank": rank,
                "linear_idx": model_input.linear_idx,
                **prompt_embeds_kwargs,
            }
        kwargs = {
            "positions": model_input.positions,
            "attn_metadata": attn_metadata,
            "sampling_positions": model_input.sampling_positions,
            "row_to_slot": model_input.row_to_slot,
            "input_valid_mask": model_input.input_valid_mask,
            "slot_active_row": model_input.slot_active_row,
            "query_len_by_slot": model_input.query_len_by_slot,
            "prefill_len": model_input.prefill_len,
            "token_store": state_tensor("token_store", rs.token_ids),
            "num_computed_tokens": state_tensor(
                "num_computed_tokens", rs.num_computed_tokens
            ),
            "total_len": state_tensor("total_len", rs.total_len),
            "last_sampled_tokens": state_tensor(
                "last_sampled_tokens", rs.last_sampled_tokens
            ),
            "sampling_params": state_tensor("sampling_params", rs.sampling_params),
            "rank": rank,
            "linear_idx": model_input.linear_idx,
            "next_token_by_slot": state_tensor(
                "next_token_by_slot", self._next_token_by_slot
            ),
            **prompt_embeds_kwargs,
        }
        if model_input.logit_mask is not None:
            kwargs["logit_mask"] = model_input.logit_mask
        if model_input.spec_num_draft is not None:
            # The verify graph reads the drafts that the previous step's draft
            # graph stored by slot.
            kwargs["spec_num_draft"] = model_input.spec_num_draft
            kwargs["spec_block_rows_raw"] = model_input.spec_block_rows_raw
            kwargs["draft_by_slot"] = state_tensor("draft_by_slot", self._draft_by_slot)
        if model_input.jump_forward_tokens is not None:
            kwargs["jump_forward_tokens"] = model_input.jump_forward_tokens
            kwargs["jump_forward_num_tokens"] = model_input.jump_forward_num_tokens
        # Multimodal operands, only when the step has them, so a text model
        # keeps its exact adapter call.
        for name in (
            "rotary_position_ids",
            "encoder_embedding_buffer",
            "encoder_slot_mapping",
        ):
            value = getattr(model_input, name)
            if value is not None:
                kwargs[name] = value
        # The LoRA slot ids, only with LoRA, so a model without LoRA keeps its
        # exact adapter call.
        if model_input.adapter_ids is not None:
            kwargs["adapter_ids"] = model_input.adapter_ids
        if self._recurrent_read_pages_by_group:
            kwargs["recurrent_read_pages_by_group"] = tuple(
                state_tensor(f"recurrent_read_pages_{group}", pages)
                if pages is not None
                else None
                for group, pages in enumerate(self._recurrent_read_pages_by_group)
            )
        return kwargs

    def _build_step_attention_metadata(self, model_input: NeuronModelInput) -> dict:
        """Build fresh per-layer attention metadata for one graph of a step.

        Every call returns new dictionaries, so the target and draft graphs of
        one step never share a metadata object.

        Args:
            model_input: Fixed-shape operands for one step.

        Returns:
            A mapping from every KV-cache layer name to the metadata of its
            group.
        """
        if model_input.is_prefill:
            max_query_len = model_input.padded_num_tokens
            decode_token_threshold = 1
        elif model_input.spec_width or model_input.jf_width:
            # A fixed stride per row. The model decodes when
            # max_query_len <= decode_token_threshold.
            max_query_len = decode_token_threshold = (
                model_input.spec_width or model_input.jf_width
            )
        else:
            max_query_len = decode_token_threshold = 1
        cached_seq_len = (
            torch.tensor(
                [[model_input.cached_seq_len]],
                dtype=torch.int32,
                device=model_input.positions.device,
            )
            if model_input.kv_segment_size
            else None
        )
        metadata = build_attention_metadata(
            self._kv_cache_config.kv_cache_groups,
            model_input.block_tables,
            model_input.slot_mapping,
            max_query_len=max_query_len,
            decode_token_threshold=decode_token_threshold,
            cached_seq_len=cached_seq_len,
            kv_segment_size=model_input.kv_segment_size,
            slot_mappings=model_input.slot_mappings,
            swa_kv_pos_offsets=model_input.swa_kv_pos_offsets,
            recurrent_metadata=model_input.recurrent_metadata,
        )
        return metadata

    def _build_draft_adapter_kwargs(
        self,
        model_input: NeuronModelInput,
        forward_output,
        *,
        state_device: torch.device | None = None,
        draft_by_slot: torch.Tensor | None = None,
    ) -> dict:
        """Build arguments for the draft graph of one step.

        Args:
            model_input: The fixed-shape operands of the step, shared with the
                target graph.
            forward_output: The outputs of the target graph. A prefill step
                provides ``(sampled, bundle, next_token, aux)``. A verify step
                provides ``(output_tokens, bundle, next_token, aux, positions,
                slot_mappings_by_group)``. The token history in the bundle is the
                post-commit state.
            state_device: Device for state-shaped placeholder tensors (graph
                capture on ``meta``). When omitted, use the live tensors.
            draft_by_slot: Draft store to bind instead of the live one. An
                idle-rank DP dummy passes its private store.

        Returns:
            Arguments accepted by the draft-graph adapter of every method, for
            example
            :class:`~.v2.spec_decode.hidden_state.draft_adapter.NeuronHiddenStateDraftAdapter`.
        """
        sampled, bundle, _next_token, aux = forward_output[:4]
        if draft_by_slot is None:
            draft_by_slot = self._draft_by_slot
        if state_device is not None:
            draft_by_slot = torch.empty(
                draft_by_slot.shape, dtype=draft_by_slot.dtype, device=state_device
            )
        kwargs = {
            "aux_hidden_states": aux,
            "attn_metadata": self._speculator.draft_metadata(
                self._build_step_attention_metadata(model_input)
            ),
            "token_store": bundle[0],
            "row_to_slot": model_input.row_to_slot,
            "input_valid_mask": model_input.input_valid_mask,
            "slot_active_row": model_input.slot_active_row,
            "draft_by_slot": draft_by_slot,
            "sampled_tokens": sampled,
            "rank": (
                self._draft_rank_tensor()
                if state_device is None
                else torch.empty((1,), dtype=torch.int32, device=state_device)
            ),
        }
        if model_input.is_prefill:
            kwargs["positions"] = model_input.positions
            kwargs["linear_idx"] = model_input.linear_idx
            kwargs["sampling_positions"] = model_input.sampling_positions
        else:
            kwargs["positions"] = forward_output[4]
            kwargs["slot_mappings_by_group"] = forward_output[5]
            kwargs["spec_num_draft"] = model_input.spec_num_draft
        return kwargs

    def _synthetic_forward_output(
        self, model_input: NeuronModelInput, device: torch.device
    ) -> tuple:
        """Return placeholder target outputs with the serving shapes.

        Graph capture never runs the target graph, so the draft graph is
        captured against these placeholders. Only shapes and dtypes matter.
        """
        rs = self.request_state
        model = self.model

        def empty_like(tensor):
            return torch.empty(tensor.shape, dtype=tensor.dtype, device=device)

        bundle = (
            empty_like(rs.token_ids),
            empty_like(rs.num_computed_tokens),
            empty_like(rs.total_len),
            empty_like(rs.last_sampled_tokens),
        )
        num_tokens = model_input.padded_num_tokens
        width, dtype = self._draft_hidden_state_layout()
        aux = torch.empty((num_tokens, width), dtype=dtype, device=device)
        next_token = empty_like(self._next_token_by_slot)
        if model_input.is_prefill:
            sampled = torch.empty(
                (model_input.padded_sample_rows,), dtype=torch.int32, device=device
            )
            return sampled, bundle, next_token, aux
        # The verify graph returns its tokens as VERIFY_TOKEN_DTYPE.
        output_tokens = torch.empty(
            (model_input.padded_num_reqs, model_input.spec_width),
            dtype=VERIFY_TOKEN_DTYPE,
            device=device,
        )
        positions = torch.empty((num_tokens,), dtype=torch.int32, device=device)
        slots_by_group = tuple(
            None
            if rows is None
            else torch.empty((num_tokens,), dtype=torch.int64, device=device)
            for rows in model_input.spec_block_rows_raw
        )
        return output_tokens, bundle, next_token, aux, positions, slots_by_group

    def _draft_hidden_state_layout(self) -> tuple[int, torch.dtype]:
        """Return the width and the dtype of the hidden states that the draft reads.

        The parallel precompile compiles the draft graph without the target
        graph, against a placeholder of this layout. The target model declares
        the layout in ``model.config``: ``hidden_size`` is the width of one
        hidden-state tensor, and ``torch_dtype`` is its dtype. The draft reads
        ``_num_draft_hidden_states`` tensors side by side, so the width is
        ``_num_draft_hidden_states * hidden_size``.

        Returns:
            The width and the dtype of the hidden-state output of the target.

        Raises:
            ValueError: If ``model.config`` does not give a positive integer
                ``hidden_size`` and a ``torch.dtype`` ``torch_dtype``.

        Example:
            >>> runner._draft_hidden_state_layout()  # doctest: +SKIP
            (5120, torch.bfloat16)
        """
        config = getattr(self.model, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        dtype = getattr(config, "torch_dtype", None)
        if (
            not isinstance(hidden_size, int)
            or isinstance(hidden_size, bool)
            or hidden_size <= 0
            or not isinstance(dtype, torch.dtype)
        ):
            raise ValueError(
                f"{type(self.model).__name__}.config does not declare its hidden "
                f"states (hidden_size={hidden_size!r}, torch_dtype={dtype!r}). The "
                "speculative draft reads them, and the draft precompile needs both "
                "values. Set config.hidden_size to the width and config.torch_dtype "
                "to the dtype of the hidden states that forward returns."
            )
        return self._num_draft_hidden_states * hidden_size, dtype

    def _run_draft_adapter(self, model_input: NeuronModelInput, forward_output):
        """Submit the draft graph of one step without a readback."""
        return self._draft_adapter(
            **self._build_draft_adapter_kwargs(model_input, forward_output)
        )

    def _trace_draft_graph(self, model_input: NeuronModelInput) -> None:
        """Run the draft graph of one input against placeholder target outputs.

        A native precompile lane calls this to compile the draft graph that
        warmup runs after the target graph of the same input. The placeholders
        are built in the lane, where device tensors take no device memory.
        """
        forward_output = self._synthetic_forward_output(
            model_input, model_input.positions.device
        )
        self._run_draft_adapter(model_input, forward_output)

    @staticmethod
    def _target_bucket_name(model_input: NeuronModelInput) -> str:
        """Return the metric bucket name of a target graph.

        The names match the V1 runner, so a server reports the same metrics on
        either runner.

        Args:
            model_input: Model input that identifies the graph bucket.

        Returns:
            ``prefill_s{tokens}``, with ``_kv{segment}`` for segmented prefill,
            ``jf_decode_b{rows}_s{tokens per row}`` for jump-forward decoding,
            or ``decode_b{rows}``, with ``_s{tokens per row}`` for speculative
            decoding.

        Example:
            >>> NeuronModelRunnerV2._target_bucket_name(model_input)  # doctest: +SKIP
            'decode_b1_s4'
        """
        if model_input.is_prefill:
            bucket_name = f"prefill_s{model_input.padded_num_tokens}"
            if model_input.kv_segment_size:
                bucket_name += f"_kv{model_input.kv_segment_size}"
            return bucket_name
        if model_input.jf_width:
            return f"jf_decode_b{model_input.padded_num_reqs}_s{model_input.jf_width}"
        bucket_name = f"decode_b{model_input.padded_num_reqs}"
        if model_input.spec_width:
            bucket_name += f"_s{model_input.spec_width}"
        return bucket_name

    def _draft_bucket_name(self, model_input: NeuronModelInput) -> str:
        """Return the metric bucket name of a draft graph, as on the V1 runner."""
        return self._speculator.draft_bucket_name(model_input.padded_num_tokens)

    def _record_neff_execution(
        self, model_input: NeuronModelInput, draft: bool = False
    ) -> None:
        """Record one dispatch in the compatible execution metric bucket.

        A draft graph is recorded under the draft model name.

        Args:
            model_input: Model input that identifies the graph bucket.
            draft: Record the draft graph of the step instead of its target
                graph.
        """
        if draft:
            model_name = self._speculator.draft_model_path
            bucket_name = self._draft_bucket_name(model_input)
        else:
            model_name = self.vllm_config.model_config.model
            bucket_name = self._target_bucket_name(model_input)
        NEFF_EXECUTION_COUNT.labels(
            model_name=model_name,
            bucket_name=bucket_name,
        ).inc()

    def execute_model(self, scheduler_output, kv_caches=None):
        """Submit one model step and save its pending output.

        Complete any required async join, update request state, and submit the
        model graph. Store the returned state tensors immediately so the next
        graph depends on them without a device-to-host wait. ``sample_tokens``
        formats the pending output.

        With split sampling, the forward graph ends at the logits, and
        ``sample_tokens`` samples and commits the step.
        """
        if self._forward_adapter is None:
            raise RuntimeError(
                "The compiled forward adapter is not initialized. Run "
                "load_model() and warmup before execute_model()."
            )

        assert (
            not scheduler_output.scheduled_new_reqs
            or scheduler_output.total_num_scheduled_tokens > 0
        ), (
            "Admission must have model work in the same step. "
            "The forward fence covers the admission write."
        )

        # Before this step overwrites ``_pending_step``, which would leave a lingering
        # orphan's fence unreachable.
        self._retire_pending_orphan()
        defer_superseded_retire = self._defers_superseded_retire(scheduler_output)
        if not defer_superseded_retire:
            self._retire_superseded_outputs()
        self._drain_async_output_for_new_request_join(scheduler_output)
        # After the drain has set the fences, before the reap: parked producers release
        # their slots here, so admission sees them as ordinary free slots.
        self._apply_and_capture_parked_producers(scheduler_output)

        # Reap completed graphs before allocation. update_states then frees
        # finished/preempted slots (quarantine-aware) and
        # admits new requests.
        self.reap_quarantined()
        with record_function_or_nullcontext("neuron_model_runner: update_states"):
            self.update_states(scheduler_output)
        self._apply_kv_cache_block_copies(scheduler_output)

        if scheduler_output.total_num_scheduled_tokens == 0:
            # A KV-only DI step still drains the connector's finished sends/receives. The no-op
            # connector returns EMPTY_MODEL_RUNNER_OUTPUT, so the non-DI path is unchanged.
            return self.kv_connector.no_forward(scheduler_output)

        # Snapshot slot-indexed block rows for KV-cache analysis so the tables
        # survive request freeing (armed by the enable_kv_snapshot RPC; no-op
        # otherwise). Taken after update_states so this step's admissions and
        # frees are reflected, and only on a step that runs the model: a
        # finished-only step (zero scheduled tokens) frees its slots in
        # update_states, and snapshotting there would overwrite the last
        # forward's valid tables with cleared (-1) rows before generate()
        # returns to the debugger.
        if self._kv_snapshot_enabled:
            self._block_table_snapshot = [
                self.request_state.block_rows_snapshot(g)
                for g in range(len(self.block_sizes))
            ]

        # Encode the scheduled multimodal items into the on-device cache before
        # the prefill input gathers them (prefill only: decode has no encoder
        # inputs). The encoder graph is queued before this step's model graph.
        if self._encoder_runner is not None and getattr(
            scheduler_output, "scheduled_encoder_inputs", None
        ):
            with record_function_or_nullcontext(
                "neuron_model_runner: execute_mm_encoder"
            ):
                self._encoder_runner.execute_mm_encoder(scheduler_output)
        # An EC consumer has no encoder tower: start pulling this step's remote
        # items into its encoder cache. The prefill operands wait for them.
        if self._ec_connector is not None and self._mm_cache is not None:
            self._ec_connector.start_load(self._mm_cache.blocks, scheduler_output)

        with record_function_or_nullcontext("neuron_model_runner: prepare_input"):
            model_input = self._prepare_model_input(scheduler_output)
        # The submitted rows this step runs (scheduler order): scope the input-snapshot
        # capture now; associate output + quarantine after the forward.
        active_req_ids = [r.req_id for r in scheduler_output.scheduled_new_reqs] + list(
            scheduler_output.scheduled_cached_reqs.req_ids
        )
        # Serve-time forward under the V1-parity no-recompile guard (fail_on_recompile): a Dynamo retrace
        # at serve time raises rather than silently recompiling. The snapshot capture scope (opt-in
        # debug, no-op when disabled) wraps only serve forwards -- never warmup -- so the capturer's
        # per-NEFF call index counts post-warmup calls, matching V1.
        # spec_window is left at its default of 1. The V2 policy routes every
        # speculative config to V1 except EAGLE3 and DFlash behind their gates,
        # and check_v2_capture_config (called at init) rejects capture together
        # with speculative decoding, so no draft window reaches this call.
        # pre_forward binds connector metadata + starts the async KV load; ActiveKVConnector.pre_forward
        # sets its own vLLM forward context when none is active (kv_connector.py:71-75), so no wrapper is
        # needed here (model_forward_context is a Dynamo stance, not the vLLM forward context). The
        # except path clears connector metadata if the forward raises after binding (no-op on the no-op
        # connector, which never binds).
        draft_output = None
        stateless_plan = stateless_future = None
        if self._runs_stateless_decode(model_input):
            rs = self.request_state
            row_slots = model_input.idx_mapping_np.astype(np.int64)
            stateless_plan, stateless_future = self._stateless_state.plan(
                active_req_ids,
                row_slots,
                rs.scheduler_num_computed_tokens[row_slots],
                rs.prefill_len[row_slots],
                model_input.padded_num_reqs,
            )
        with self._snapshot_hook.capture_context(
            req_ids=active_req_ids,
            positions=model_input.positions,
            is_decode=not model_input.is_prefill,
        ):
            with self._serve_forward_guard():
                self.kv_connector.pre_forward(scheduler_output)
                # nrta KV copies queued from here on wait for this graph too.
                neuron_offloading_connector.READBACK_GATE.note_graph_submit()
                try:
                    forward_output = self._run_forward_adapter(
                        model_input, stateless_plan, stateless_future
                    )
                    if self._speculator is not None:
                        # The draft graph follows the target graph on the
                        # device queue and reads its committed outputs.
                        draft_output = self._run_draft_adapter(
                            model_input, forward_output
                        )
                except Exception:
                    # Cleanup only: a failed forward has no response on which to
                    # publish the connector output, so discard it deliberately.
                    self.kv_connector.post_forward(scheduler_output.finished_req_ids)
                    raise
        self._record_neff_execution(model_input)
        split_inputs = None
        if self._is_pooling:
            return self._finish_pooling_submit(
                scheduler_output, model_input, active_req_ids, forward_output
            )
        if self._runs_stateless_decode(model_input):
            # The stateless decode graph returns (sampled, gathered_logits) and
            # commits no request state. Its sampled tokens are the next step's reorder
            # future. The gathered logits are None unless logprobs are on.
            sampled = _reinterpret_uint32_as_int32(forward_output[0], torch.int32)
            gathered_logits_future = (
                forward_output[1] if self._logprobs_enabled else None
            )
            self._submitted_forward_keepalive = forward_output
            self._stateless_state.record_decode(sampled, active_req_ids)
        elif self._split_sampling:
            logits, gathered_logits_future = forward_output
            sampled = None
            self._submitted_forward_keepalive = forward_output
            split_inputs = (logits, model_input)
        else:
            if draft_output is not None:
                self._record_neff_execution(model_input, draft=True)
                _, bundle, next_token_by_slot = forward_output[:3]
                gathered_logits_future = (
                    forward_output[-1]
                    if self._emit_debug_logits or self._logprobs_enabled
                    else None
                )
                # Take the tokens of the step from the computed copy of the draft
                # graph, so the output readback (and with it any KV-transfer
                # completion report) waits for the draft KV-cache writes.
                self._draft_by_slot, sampled = draft_output
                self._submitted_draft_keepalive = draft_output
            elif self._emit_debug_logits or self._logprobs_enabled:
                if len(forward_output) != 4:
                    raise RuntimeError(
                        "MRv2 expected 4 forward outputs with gathered logits enabled "
                        f"but got {len(forward_output)}; a recompile is required "
                        "(or set neuron_config.max_logprobs=0)."
                    )
                sampled, bundle, next_token_by_slot, gathered_logits_future = (
                    forward_output
                )
            else:
                sampled, bundle, next_token_by_slot = forward_output
                gathered_logits_future = None
            # Save the non-aliased next-token output for the next decode. Every TP
            # rank consumes it, which keeps sampling collectives in order.
            self._next_token_by_slot = next_token_by_slot
            # Keep this rank's forward output (its NrtaFuture) alive until the NEXT forward supersedes it, so
            # its in-flight NRT input slices are not GC-freed mid-collective on non-driver ranks (the async
            # TP hang). Replacing here (after the new forward is submitted) is safe: the prior step's future
            # is only released once this step's is in flight. No readback (no-D2H).
            self._submitted_forward_keepalive = forward_output

            # Store the state returned by this forward before the next step.
            self.apply_committed_state(*bundle)
            if self._stateless_state is not None and model_input.is_prefill:
                self._stateless_state.record_prefill(
                    sampled, active_req_ids[0], bool(model_input.valid_rows[0])
                )

        # Post-forward KV-connector work (DI): wait_for_save + finished sends/receives. Runs on EVERY
        # rank (execute_model runs on all ranks, unlike get_output). Carried on the pending step -- not
        # self -- so an overlapped next step cannot overwrite it before this step's response is built.
        # No-op connector returns None. active_req_ids is already built before the forward (snapshot
        # capture scope), so this path does not recompute it.
        # Ordering dependency: Neuron NIXL does not stage through a host buffer, so wait_for_save is a
        # no-op and the decode peer pulls KV. The sampled-token readback in sample_tokens (or async
        # get_output) completes this graph before kv_connector_output can be returned to the scheduler.
        kv_connector_output = self.kv_connector.post_forward(
            scheduler_output.finished_req_ids
        )
        if self._speculator is not None:
            debug_logits = self._prepare_spec_debug_logits(
                model_input, active_req_ids, forward_output
            )
        else:
            debug_logits = self._prepare_pending_debug_logits(
                model_input,
                active_req_ids,
            )
        touched_slots = {int(s) for s in model_input.idx_mapping_np.tolist()}
        completed = {"done": False}
        self.note_graph_submitted(lambda: completed["done"], touched_slots)

        if self._logprobs_enabled:
            num_logprobs_by_row = tuple(
                int(self.request_state.num_logprobs[int(slot)])
                for slot in model_input.idx_mapping_np
            )
        else:
            num_logprobs_by_row = ()

        self._pending_step = _PendingStep(
            req_ids=list(active_req_ids),
            sampled_future=sampled,
            valid_rows=model_input.valid_rows,
            completed=completed,
            debug_logits=debug_logits,
            gathered_logits_future=gathered_logits_future,
            num_logprobs_by_row=num_logprobs_by_row,
            kv_connector_output=kv_connector_output,
            spec_width=model_input.spec_width,
            split_inputs=split_inputs,
            jf_width=model_input.jf_width,
            vocab_size=self._output_vocab_size,
        )
        if self._speculator is not None:
            self._spec_last_req_ids = tuple(active_req_ids)
        if defer_superseded_retire:
            # The graph of this step is queued and recorded, so the device runs it
            # while this rank reads the superseded outputs back. Their fences are
            # set now, so reap the graphs they complete.
            self._retire_superseded_outputs()
            self.reap_quarantined()
        return None

    @functools.cached_property
    def _output_vocab_size(self) -> int | None:
        """Return the vocabulary size that bounds an emitted token, if known.

        The runner reads the size at the first step and keeps it. vLLM gives 0
        when the text config has no ``vocab_size``. A size of 0 or less is not
        known, so the host does not check the token range of a row.

        Returns:
            The vocabulary size of the served model, or ``None`` when it is not
            known or the runner has no model configuration (some unit tests).

        Example:
            >>> runner._output_vocab_size  # doctest: +SKIP
            248320
        """
        model_config = getattr(getattr(self, "vllm_config", None), "model_config", None)
        get_vocab_size = getattr(model_config, "get_vocab_size", None)
        if get_vocab_size is None:
            return None
        try:
            vocab_size = int(get_vocab_size())
        except (AttributeError, TypeError, ValueError):
            return None
        return vocab_size if vocab_size > 0 else None

    def sample_tokens(self, grammar_output=None):
        """Format the pending step's output (phase 2).

        Without split sampling, phase 1 applied the state bundle. With split
        sampling, this phase first runs the sampler graph of the step
        (``_run_split_step``).

        Trims padded / non-final-prefill rows from the output using the HOST ``valid_rows`` (never a
        device read of a mask). Sync: materialize the sampled future to CPU now, set the completion
        fence, return the ``ModelRunnerOutput``. Async: return an :class:`AsyncModelRunnerOutput` whose
        ``get_output`` materializes on readback and sets the fence.
        """
        if self._pending_pooling is not None:
            return self._pool_pending_step()
        with record_function_or_nullcontext("neuron_model_runner: sample"):
            if self._pending_step is not None and self._pending_step.split_inputs:
                self._run_split_step(grammar_output)
            pending = self._pending_step
            self._pending_step = None
            if pending is None:
                raise RuntimeError(
                    "sample_tokens called without a pending execute_model step"
                )
            if not self.use_async_scheduling:
                sampled_tokens = pending.sampled_future.reshape(-1).cpu().tolist()
                token_lists = _trim_step_output(pending, sampled_tokens)

        with record_function_or_nullcontext("neuron_model_runner: postprocess"):
            if self.use_async_scheduling:
                self._async_steps += 1
                output = _AsyncNeuronModelRunnerOutput(self, pending)
                prev = self._last_async_output
                if prev is not None and not prev._pending.completed["done"]:
                    # Superseding it here would strand its fence; retire it at the join boundary.
                    self._superseded_async_outputs = [
                        w
                        for w in self._superseded_async_outputs
                        if not w._pending.completed["done"]
                    ]
                    self._superseded_async_outputs.append(prev)
                self._last_async_output = output
                return output

            self._sync_fallback_steps += 1
            logprobs = self._materialize_gathered_logits(pending, token_lists)
            pending.completed["done"] = True  # completion fence (output materialized)
            return self.get_output(
                pending.req_ids,
                token_lists,
                logprobs=logprobs,
                kv_connector_output=pending.kv_connector_output,
            )

    def _finish_pooling_submit(
        self, scheduler_output, model_input, active_req_ids, hidden_states
    ):
        """Save a submitted pooling step for ``sample_tokens``.

        The pooling graph commits no request state. ``sample_tokens`` reads the
        hidden states back and runs the pooler.

        Returns:
            None: The output comes from ``sample_tokens``.
        """
        self._submitted_forward_keepalive = hidden_states
        kv_connector_output = self.kv_connector.post_forward(
            scheduler_output.finished_req_ids
        )
        slots = model_input.idx_mapping_np.astype(np.int64)
        completed = {"done": False}
        self.note_graph_submitted(lambda: completed["done"], {int(s) for s in slots})
        rs = self.request_state
        self._pending_pooling = _PendingPoolingStep(
            req_ids=list(active_req_ids),
            hidden_states=hidden_states,
            slots=slots,
            num_scheduled_tokens=np.array(
                [scheduler_output.num_scheduled_tokens[r] for r in active_req_ids],
                dtype=np.int64,
            ),
            num_computed_tokens=rs.scheduler_num_computed_tokens[slots].astype(
                np.int64
            ),
            prompt_lens=rs.prompt_len[slots].astype(np.int64),
            completed=completed,
            kv_connector_output=kv_connector_output,
        )
        return None

    def _pool_pending_step(self) -> ModelRunnerOutput:
        """Read back the hidden states of the pending pooling step and pool them.

        Copy the whole ``[T, H]`` output to the host and run the pooler there,
        as Model Runner V1 does.
        """
        pending = self._pending_pooling
        self._pending_pooling = None
        with record_function_or_nullcontext("neuron_model_runner: pool"):
            hidden_states = self._read_back_pooling_hidden_states(pending.hidden_states)
            pending.completed["done"] = True
            pooler_output = self._pooling_runner.pool_step(
                hidden_states,
                req_ids=pending.req_ids,
                slots=pending.slots,
                num_scheduled_tokens=pending.num_scheduled_tokens,
                num_computed_tokens=pending.num_computed_tokens,
                prompt_lens=pending.prompt_lens,
            )
            # The next step overwrites the host buffer, so an output that is a
            # view of it must own its data.
            buffer_ptr = hidden_states.untyped_storage().data_ptr()
            pooler_output = [
                row.clone()
                if row is not None and row.untyped_storage().data_ptr() == buffer_ptr
                else row
                for row in pooler_output
            ]
        return ModelRunnerOutput(
            req_ids=list(pending.req_ids),
            req_id_to_index={req_id: i for i, req_id in enumerate(pending.req_ids)},
            pooler_output=pooler_output,
            kv_connector_output=pending.kv_connector_output,
        )

    def _read_back_pooling_hidden_states(self, hidden_states: torch.Tensor):
        """Copy the ``[T, H]`` hidden states into the reused host buffer.

        A fresh host tensor maps its pages during the device-to-host copy, which
        makes the copy slower. The buffer has rows for the largest prefill
        bucket, so it is allocated once.

        Args:
            hidden_states: The ``[T, H]`` hidden states on the device.

        Returns:
            A view of the first ``T`` rows of the host buffer.
        """
        num_rows = hidden_states.shape[0]
        buffer = self._pooling_host_buffer
        if (
            buffer is None
            or buffer.dtype != hidden_states.dtype
            or buffer.shape[1:] != hidden_states.shape[1:]
            or buffer.shape[0] < num_rows
        ):
            capacity = max(num_rows, max(self.neuron_config.num_batched_tokens_buckets))
            buffer = torch.empty(
                (capacity, *hidden_states.shape[1:]), dtype=hidden_states.dtype
            )
            self._pooling_host_buffer = buffer
        out = buffer[:num_rows]
        out.copy_(hidden_states)
        return out

    def _prepare_pending_debug_logits(
        self,
        model_input: NeuronModelInput,
        req_ids: list[str],
    ) -> _PendingDebugLogits | None:
        """Snapshot the exact active rows and positions for deferred publication."""
        if not self._emit_debug_logits:
            return None

        assert len(req_ids) == model_input.num_active
        assert len(model_input.valid_rows) == model_input.padded_sample_rows
        assert len(model_input.sample_position_ids) == model_input.padded_sample_rows
        assert not any(model_input.valid_rows[model_input.num_active :])

        rows = []
        final_req_ids = []
        jf_widths = []
        for row, req_id in enumerate(req_ids):
            if not model_input.valid_rows[row]:
                continue
            slot = int(model_input.idx_mapping_np[row])
            position_id = model_input.sample_position_ids[row]
            # A jump-forward row emits its forced tokens and then the token
            # sampled at position_id, so its first emitted token follows the
            # logit position position_id - width.
            width = model_input.jump_forward_widths[row] if model_input.jf_width else 0
            # max_seq_len is prompt_len + max_tokens, so the last in-budget logit
            # sits at max_seq_len - 2. It predicts output token max_tokens - 1.
            # A row is written when its first emitted token is in the budget.
            last_position_id = int(self.request_state.max_seq_len[slot]) - 2
            if position_id - width > last_position_id:
                continue
            if position_id >= last_position_id:
                final_req_ids.append(req_id)
            rows.append(
                _DebugLogitRow(
                    logit_row=row,
                    batch_idx=_debug_batch_idx(req_id, row),
                    position_id=position_id,
                )
            )
            jf_widths.append(width)

        if not rows:
            return None
        capture_index = self._debug_logits_capture_index
        self._debug_logits_capture_index += 1
        return _PendingDebugLogits(
            capture_index,
            tuple(rows),
            tuple(final_req_ids),
            tuple(jf_widths) if model_input.jf_width else (),
        )

    def _prepare_spec_debug_logits(
        self,
        model_input: NeuronModelInput,
        req_ids: list[str],
        forward_output: tuple,
    ) -> _PendingSpecDebugLogits | None:
        """Snapshot the active rows of a speculative step for debug logits.

        Args:
            model_input: Operands of the step.
            req_ids: Request IDs of the output rows.
            forward_output: Target-graph outputs. A verify step holds the
                device position of every token at index 4.

        Returns:
            The pending rows, or ``None`` when debug logits are disabled.
        """
        if not self._emit_debug_logits:
            return None
        rows = []
        for row, req_id in enumerate(req_ids):
            if not model_input.valid_rows[row]:
                continue
            slot = int(model_input.idx_mapping_np[row])
            rows.append(
                _SpecDebugLogitRow(
                    output_row=row,
                    batch_idx=_debug_batch_idx(req_id, row),
                    last_position_id=int(self.request_state.max_seq_len[slot]) - 2,
                    req_id=req_id,
                )
            )
        positions = (
            model_input.sample_position_ids
            if model_input.is_prefill
            else forward_output[4]
        )
        return _PendingSpecDebugLogits(tuple(rows), positions)

    def _resolve_spec_debug_logits(
        self,
        pending: _PendingSpecDebugLogits,
        token_lists: list[list[int]],
        stride: int,
    ) -> _PendingDebugLogits | None:
        """Build the debug-logit rows of the emitted tokens of one step.

        Token ``j`` of output row ``r`` reads logit row ``r * stride + j``.
        A step whose rows all lie outside the token budget takes no capture
        index, like a plain step.
        """
        positions = pending.positions
        if torch.is_tensor(positions):
            positions = positions.cpu().tolist()
        rows = []
        final_req_ids = []
        for spec_row in pending.rows:
            for j in range(len(token_lists[spec_row.output_row])):
                logit_row = spec_row.output_row * stride + j
                position_id = int(positions[logit_row])
                if position_id > spec_row.last_position_id:
                    break
                if position_id == spec_row.last_position_id:
                    final_req_ids.append(spec_row.req_id)
                rows.append(
                    _DebugLogitRow(
                        logit_row=logit_row,
                        batch_idx=spec_row.batch_idx,
                        position_id=position_id,
                    )
                )
        if not rows:
            return None
        with self._debug_logits_lock:
            capture_index = self._debug_logits_capture_index
            self._debug_logits_capture_index += 1
        return _PendingDebugLogits(capture_index, tuple(rows), tuple(final_req_ids))

    def _write_pending_debug_logits(
        self,
        pending: _PendingDebugLogits,
        gathered_logits_cpu: torch.Tensor,
    ) -> None:
        """Write pending debug logits to the configured output directory."""
        if not self._is_tp_rank_zero():
            return

        gathered_logits = gathered_logits_cpu.to(torch.float32).numpy()
        debug_records = [
            (row.batch_idx, row.position_id, gathered_logits[row.logit_row])
            for row in pending.rows
        ]
        parallel_config = getattr(self.vllm_config, "parallel_config", None)
        # data_parallel_index, NOT data_parallel_rank: vLLM resets
        # data_parallel_rank to 0 for dense (non-MoE) DP engines (each is an
        # independent DP=1 server), so under replica DP every engine would
        # write the same step_*_dp0.bin and clobber its peers.
        # data_parallel_index reflects the true engine index for both dense
        # and MoE engines (same rule as core assignment and CCOM rendezvous
        # in neuron_worker.py). Only a real int is trusted; anything else
        # falls back to data_parallel_rank.
        dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if not isinstance(dp_rank, int) or isinstance(dp_rank, bool):
            dp_rank = getattr(parallel_config, "data_parallel_rank", 0)

        logit_rows = [
            np.asarray(record[2], dtype=np.float32).reshape(-1)
            for record in debug_records
        ]
        vocab_size = logit_rows[0].size
        if any(row.size != vocab_size for row in logit_rows):
            raise ValueError("all debug-logit rows must have the same vocabulary size")

        os.makedirs(self._debug_logits_dir, exist_ok=True)
        if pending.jf_widths:
            # The JF sidecar maps str(batch_idx) to the forced-token count of
            # the row, as on the V1 runner. A reader opens it once it sees the
            # step file, so publish it first.
            jf_tmp_path = os.path.join(
                self._debug_logits_dir,
                f"step_{pending.capture_index}_dp{dp_rank}.jf.tmp",
            )
            with open(jf_tmp_path, "w") as file:
                json.dump(
                    {
                        str(row.batch_idx): width
                        for row, width in zip(pending.rows, pending.jf_widths)
                    },
                    file,
                )
            os.rename(
                jf_tmp_path,
                os.path.join(
                    self._debug_logits_dir,
                    f"step_{pending.capture_index}_dp{dp_rank}.jf.json",
                ),
            )
        tmp_path = os.path.join(
            self._debug_logits_dir,
            f"step_{pending.capture_index}_dp{dp_rank}.tmp",
        )
        final_path = os.path.join(
            self._debug_logits_dir,
            f"step_{pending.capture_index}_dp{dp_rank}.bin",
        )
        with open(tmp_path, "wb") as file:
            np.asarray([len(debug_records), vocab_size], dtype=np.int64).tofile(file)
            for (batch_idx, position_id, _), row in zip(debug_records, logit_rows):
                np.asarray([batch_idx, position_id], dtype=np.int64).tofile(file)
                row.tofile(file)
        os.rename(tmp_path, final_path)

        # Rename each sentinel AFTER the step file it closes. A reader that sees
        # the sentinel then knows every step file of that request is on disk.
        for req_id in pending.final_req_ids:
            self._write_debug_logits_sentinel(
                req_id,
                dp_rank,
                pending.capture_index,
            )

    def _write_debug_logits_sentinel(
        self,
        req_id: str,
        dp_rank: int,
        capture_index: int,
    ) -> None:
        """Write the ``done_<req_id>_dp{rank}`` sentinel of one request.

        The body holds the capture index of the request's last step file. A test
        harness waits for one sentinel per request. This gives it a deterministic
        barrier instead of a race against the writer.

        Args:
            req_id (str): Request ID as the worker sees it.
            dp_rank (int): Data parallel rank that writes the sentinel.
            capture_index (int): Capture index of the request's last step file.

        Example:
            >>> runner._write_debug_logits_sentinel("cmpl-abc-0", 0, 41)
            # writes <debug_logits_dir>/done_cmpl-abc-0_dp0 with body "41"
        """
        # A request ID can hold a path separator, so it cannot go into a filename.
        safe_req_id = req_id.replace("/", "_")
        tmp_path = os.path.join(
            self._debug_logits_dir,
            f"done_{safe_req_id}_dp{dp_rank}.tmp",
        )
        final_path = os.path.join(
            self._debug_logits_dir,
            f"done_{safe_req_id}_dp{dp_rank}",
        )
        with open(tmp_path, "w") as file:
            file.write(str(capture_index))
        os.rename(tmp_path, final_path)

    def _materialize_gathered_logits(
        self,
        pending: _PendingStep,
        token_lists: list[list[int]],
    ) -> LogprobsLists | None:
        """Materialize requested debug logits and log-probability results.

        Args:
            pending (_PendingStep): Output data for the completed model step.
            token_lists (list[list[int]]): Sampled token IDs for each request
                in output order.

        Returns:
            LogprobsLists | None: Log-probability lists aligned with the output
            requests, or ``None`` when no log-probability result is produced.

        Raises:
            RuntimeError: If required token scores are unavailable.
        """
        if not self._is_tp_rank_zero():
            return None

        # A verify row owns spec_width logit rows, one per verify token.
        stride = pending.spec_width or 1
        debug_logits = pending.debug_logits
        if isinstance(debug_logits, _PendingSpecDebugLogits):
            debug_logits = self._resolve_spec_debug_logits(
                debug_logits, token_lists, stride
            )

        num_output_rows = len(pending.req_ids)
        logprob_rows = (
            [
                row
                for row in range(num_output_rows)
                if token_lists[row] and pending.num_logprobs_by_row[row] != NO_LOGPROBS
            ]
            if self._logprobs_enabled
            else []
        )

        gathered_logits_cpu = None
        if debug_logits is not None or logprob_rows:
            if pending.gathered_logits_future is None:
                raise RuntimeError(
                    "MRv2 gathered logits were requested but no logits future "
                    "was retained"
                )
            gathered_logits_cpu = pending.gathered_logits_future.cpu()

        if debug_logits is not None:
            assert gathered_logits_cpu is not None
            self._write_pending_debug_logits(debug_logits, gathered_logits_cpu)

        if not logprob_rows:
            return None
        assert gathered_logits_cpu is not None

        vocab_size = gathered_logits_cpu.shape[-1]
        max_num_logprobs = min(
            max(pending.num_logprobs_by_row[row] for row in logprob_rows),
            vocab_size,
        )
        if pending.spec_width:
            return self._build_verify_logprobs(
                gathered_logits_cpu,
                token_lists,
                logprob_rows,
                stride,
                max_num_logprobs,
            )
        # The logit row of an output row samples its last emitted token. Only
        # a jump-forward row emits more than one token, and the scheduler
        # rejects log probabilities for the requests that get forced tokens.
        sampled_token_ids = torch.tensor(
            [int(token_lists[row][-1]) for row in logprob_rows],
            dtype=torch.int64,
        )
        return _build_sampled_token_logprobs(
            logits=gathered_logits_cpu,
            logit_rows=logprob_rows,
            sampled_token_ids=sampled_token_ids,
            output_row_indices=logprob_rows,
            max_num_logprobs=max_num_logprobs,
            num_output_rows=num_output_rows,
            logprobs_mode=self._logprobs_mode,
            pool=self._host_logprobs_pool,
            num_threads=self._host_logprobs_threads,
        )

    def _build_verify_logprobs(
        self,
        gathered_logits_cpu: torch.Tensor,
        token_lists: list[list[int]],
        logprob_rows: list[int],
        stride: int,
        max_num_logprobs: int,
    ) -> LogprobsLists:
        """Build log probabilities for the emitted tokens of a verify step.

        The output has one row per emitted token, in request order, and
        ``cu_num_generated_tokens`` holds the first row of each request.
        Emitted token ``j`` of output row ``r`` is the target sampled at verify
        token ``j``, so it reads logit row ``r * stride + j``. Rows of requests
        without log probabilities stay zero.

        Example:
            Token lists ``[[5, 6], [7]]`` with stride 4 read logit rows
            ``0, 1, 4`` and return ``cu_num_generated_tokens == [0, 2]``.
        """
        first_rows = np.cumsum([0] + [len(t) for t in token_lists[:-1]]).tolist()
        logit_rows, output_rows, sampled = [], [], []
        for row in logprob_rows:
            for j, token in enumerate(token_lists[row]):
                logit_rows.append(row * stride + j)
                output_rows.append(first_rows[row] + j)
                sampled.append(int(token))
        lists = _build_sampled_token_logprobs(
            logits=gathered_logits_cpu,
            logit_rows=logit_rows,
            sampled_token_ids=torch.tensor(sampled, dtype=torch.int64),
            output_row_indices=output_rows,
            max_num_logprobs=max_num_logprobs,
            num_output_rows=sum(len(t) for t in token_lists),
            logprobs_mode=self._logprobs_mode,
            pool=self._host_logprobs_pool,
            num_threads=self._host_logprobs_threads,
        )
        return lists._replace(cu_num_generated_tokens=first_rows)

    def _cp_rank(self) -> int:
        """Return this rank's index in the decode-context-parallel group.

        The same rule as the V1 runner, ``tp_rank % dcp_size``, so both runners
        write the interleaved KV layout that the DCP kernels and the KV
        connector read.

        Returns:
            The DCP rank, or zero without DCP.
        """
        if self._cp_rank_value is None:
            if self._dcp_size <= 1:
                self._cp_rank_value = 0
            else:
                from vllm.distributed.parallel_state import get_tp_group

                self._cp_rank_value = get_tp_group().rank_in_group % self._dcp_size
        return self._cp_rank_value

    def _is_tp_rank_zero(self) -> bool:
        """Return whether this worker is the sole writer for its TP group."""
        from vllm.distributed.parallel_state import get_tp_group

        try:
            tp_group = get_tp_group()
        except AssertionError:
            if not (self._is_cpu_mode() or self._is_synthetic_model):
                raise
            return True
        return tp_group is None or tp_group.rank_in_group == 0

    def _retire_output_orphans(self) -> None:
        """Set the completion fence of steps whose output the engine never consumed.

        Ordinarily ``sample_tokens`` or the async wrapper's ``get_output`` sets it. A step
        whose output is discarded would leave it unset forever, permanently quarantining
        every slot its graph touched. Materializing the orphan is a small bounded D2H read
        and, the device queue being ordered, evidences every earlier graph too.
        """
        self._retire_pending_orphan()
        self._retire_superseded_outputs()

    def _defers_superseded_retire(self, scheduler_output) -> bool:
        """Return whether this step reads superseded async outputs back after its submit.

        The executor hands async outputs to its copy thread on the output rank only. On
        every other TP rank, each step's output is superseded unread, and the next
        ``execute_model`` reads it back to set its fence. Before the submit, the device
        idles for that blocking read. A steady decode step changes no slot ownership,
        so it reads no fence before its submit, and it can submit first.

        Every other step keeps the read before its submit. Admission, finish and
        preemption free or allocate slots. A step with no tokens returns before any
        submit. A wider row (prefill, verify, jump-forward) runs a graph with its own
        join rules. A pooling step has no async output.
        """
        if not self.use_async_scheduling or self._is_pooling:
            return False
        padded = getattr(scheduler_output, "num_scheduled_tokens_padded", None)
        return (
            bool(padded)
            and max(padded.values()) == 1
            and not scheduler_output.scheduled_new_reqs
            and not scheduler_output.finished_req_ids
            and not getattr(scheduler_output, "preempted_req_ids", None)
        )

    def _retire_pending_orphan(self) -> None:
        """Retire a submitted step whose ``sample_tokens`` call the engine skipped."""
        if self._pending_step is not None and self._pending_step.split_inputs:
            # The engine skipped sample_tokens for a step of split sampling. Commit
            # the step with a mask that allows every token. Every rank gets the same
            # RPCs, so every rank runs this sampler graph.
            self._run_split_step(None)
        orphan = self._pending_step
        if orphan is not None:
            # execute_model ran but sample_tokens was skipped for that step.
            self._pending_step = None
            orphan.sampled_future.reshape(-1).cpu()
            orphan.completed["done"] = True

    def _retire_superseded_outputs(self) -> None:
        """Read back the async outputs that a later step superseded before the engine did."""
        superseded = self._superseded_async_outputs
        if superseded:
            self._superseded_async_outputs = []
            for wrapper in superseded:
                # Lock + cache inside get_output make a concurrent engine-side
                # materialization safe; either caller sets the fence.
                wrapper.get_output()

    def _drain_async_output_for_new_request_join(self, scheduler_output) -> None:
        """Complete the previous lazy TP sampling collective before a prefill-graph step.

        Steady decode keeps its device-to-device chain and never enters this path. A newly scheduled
        request can instead run a prefill whose prompt inputs do not consume the previous decode's sampled
        future. Since the executor materializes async output only on output_rank, that would strand the
        output rank inside distributed argmax. Materializing the retained wrapper here runs on every TP
        rank because ``execute_model`` is an all-rank RPC.

        Only a step that will run the PREFILL graph needs this join: the decode and verify graphs consume
        the previous step's sampled carry as an input (DI bootstrap rows included, which select their
        first uncached token from the token store inside the same graph), so a decode-graph admission
        keeps the collective on the device chain. The prefill test mirrors ``_prepare_model_input``'s
        classification: any padded query width > 1, or with speculative decoding any new row that is
        not a bootstrap row.

        A pure KV producer skips the join for prefill-graph steps too, as the V1 runner does: it never
        decodes, so no later step reads the previous request's sampled token, and the spare
        request-state row lets the next request take a row outside the in-flight batch.

        The latest materialization also completes every earlier graph in the ordered device chain, so all
        pre-join quarantine records can be retired before admission.

        Admission correctness does not rely on this join, with or without speculative decoding: the
        decode, verify and draft graphs write only the state rows of the slots their output rows name
        (padded rows name the sink), and quarantine withholds those slots from reuse until the graph
        completes. A speculative runner keeps a spare state row for the request that replaces one
        whose slot is still quarantined.
        """
        if (
            not self.use_async_scheduling
            or not scheduler_output.scheduled_new_reqs
            or self._last_async_output is None
        ):
            return

        if not self._admission_runs_prefill_graph(scheduler_output):
            # The step runs the decode or verify graph, which consumes the
            # sampled carry. No host join is needed.
            return

        if self._pure_producer:
            # Prefill-only node: the new request's prefill reads only its own
            # admitted row, the previous request is never decoded here, and its
            # sampled token reaches the scheduler through the output rank's own
            # materialization. Graph completions are retired one step later by
            # _retire_output_orphans.
            return

        self._force_drain_async_output()

    def _admission_runs_prefill_graph(self, scheduler_output) -> bool:
        """Return whether an admission step runs the prefill graph.

        Apply ``_prepare_model_input``'s classification before ``update_states``
        admits the new requests. Without speculative decoding, any padded query
        width above one is prefill. With it, verify rows are ``K + 1`` wide, so
        a new request is prefill unless it is a bootstrap row. A prefill row
        runs alone, so the new requests decide the step.
        """
        if self._speculator is None:
            padded = getattr(scheduler_output, "num_scheduled_tokens_padded", None)
            return not padded or max(padded.values()) > 1
        for new_req in scheduler_output.scheduled_new_reqs:
            prefill_token_ids = new_req.prefill_token_ids
            if prefill_token_ids is None or not self._spec_bootstrap_rows(
                new_req.num_computed_tokens,
                scheduler_output.num_scheduled_tokens.get(new_req.req_id, 0),
                len(prefill_token_ids),
            ):
                return True
        return False

    def _spec_bootstrap_rows(self, num_computed, query_lens, prefill_lens):
        """Return which rows are speculative bootstrap rows.

        A row at the last prompt position (``num_computed == prefill_len - 1``)
        with one to ``K + 1`` scheduled tokens runs as a verify row with its
        one token at ``j = 0``. A prefill-only server compiles no verify graph,
        so it has no bootstrap rows. Takes NumPy arrays or Python ints.
        """
        return (
            (query_lens >= 1)
            & (query_lens <= self._spec_width)
            & (num_computed == prefill_lens - 1)
            & (not self._pure_producer)
        )

    def _force_drain_async_output(self) -> None:
        """Retire orphaned steps, then materialize the retained async output and clear the ledger.

        The latest materialization completes every earlier graph in the ordered device chain, so the
        whole in-flight ledger can be dropped.
        """
        self._retire_output_orphans()
        if self._last_async_output is None:
            return
        self._last_async_output.get_output()
        self._last_async_output = None
        self._inflight_graphs.clear()

    def _drain_async_output_before_kv_copy(self) -> None:
        """Read the in-flight steps' async outputs back on this thread.

        Registered with the CPU offloading connector, which calls it on any
        step that will copy KV. libtorchneuron supports one waiter per in-flight
        execution, and the executor's output thread is already waiting on this
        output's future; a KV copy on this thread would wait on the same
        execution and one of the two threads would never wake. The connector
        makes the same decision on every TP rank, so this materializes on all
        ranks together, like the new-request join.
        """
        if not self.use_async_scheduling:
            return
        self._force_drain_async_output()

    def _rank_tensor(self):
        """Build and cache the tensor-parallel rank tensor.

        Use the worker's tensor-parallel local rank for vocabulary-shard
        embedding and sampling offsets. Fall back to rank zero only during
        single-shard CPU simulation.

        Returns:
            torch.Tensor: A cached int32 ``[1]`` rank tensor on the runner
            device.

        Raises:
            AssertionError: If the tensor-parallel group is unavailable during
                device execution.
        """
        cached = getattr(self, "_rank_tensor_cache", None)
        if cached is None:
            cached = torch.full(
                (1,), self._tp_rank(), dtype=torch.int32, device=self.device
            )
            self._rank_tensor_cache = cached
        return cached

    def _draft_rank_tensor(self):
        """Build and cache the world rank tensor of the draft graph.

        The EAGLE3 draft derives every group rank it needs from one world rank
        input: ``rank % tp_size`` for the plain TP shards, and
        ``rank % group_size`` and ``(rank // tp_size) % dp_size`` for the
        enlarged embedding, LM-head and MLP groups of component data
        parallelism. Without component DP the two ranks agree on every shard.

        Returns:
            torch.Tensor: A cached int32 ``[1]`` world rank tensor on the
            runner device. Falls back to the tensor-parallel rank when the
            world group is unavailable (CPU simulation).
        """
        cached = getattr(self, "_draft_rank_tensor_cache", None)
        if cached is None:
            from vllm.distributed.parallel_state import get_world_group

            try:
                world_rank = get_world_group().rank
            except AssertionError:
                if not (self._is_cpu_mode() or self._is_synthetic_model):
                    raise
                world_rank = int(self._rank_tensor()[0])
            cached = torch.full((1,), world_rank, dtype=torch.int32, device=self.device)
            self._draft_rank_tensor_cache = cached
        return cached

    def _split_sampling_off_reasons(self, model: torch.nn.Module) -> list[str]:
        """Return why the forward graph cannot end at the logits, or nothing."""
        reasons = []
        if self.neuron_config.on_device_sampling_config is None:
            reasons.append("on-device sampling is off")
        if self._speculator is not None:
            reasons.append("speculative decoding is on")
        if self.neuron_config.max_jump_forward_tokens > 0:
            reasons.append("jump-forward decoding is on")
        if self._emit_debug_logits:
            reasons.append("the debug logits directory is set")
        if self._is_pooling:
            reasons.append("the model is a pooling model")
        if getattr(self.neuron_config, "gk_decode", False):
            # Giga-kernel decode runs the stateless decode graph, which samples
            # in the graph.
            reasons.append("giga-kernel decode is on")
        if self._is_synthetic_model:
            reasons.append("the model is synthetic")
        if not self._is_cpu_mode() and not envs.is_native_backend():
            reasons.append("the XLA route is on")
        if not isinstance(model, SplitSamplingMixin):
            name = f"{type(model).__module__}.{type(model).__qualname__}"
            reasons.append(f"{name} does not support it")
        return reasons

    def _check_split_sampling(self, model: torch.nn.Module) -> bool:
        """Return True if this server needs split sampling.

        With async scheduling, the engine sends the grammar bitmask of a step to
        ``sample_tokens`` after the forward graph starts. Only a separate sampler
        graph can apply it.

        Args:
            model: The model. It can be on the meta device before the weight load.

        Raises:
            ValueError: Structured outputs and async scheduling are on, but split
                sampling cannot apply.
        """
        if not (self._enable_structured_outputs and self.use_async_scheduling):
            return False
        reasons = self._split_sampling_off_reasons(model)
        if reasons:
            raise ValueError(
                "Structured outputs with async scheduling need split sampling, but "
                f"split sampling is off ({'; '.join(reasons)}). Start the server with "
                "--no-async-scheduling, or set enable_structured_outputs to false in "
                "neuron_config."
            )
        return True

    def _init_split_sampling(self) -> None:
        """Turn on split sampling if ``_check_split_sampling`` says so."""
        self._split_sampling = False
        if not self._check_split_sampling(self.model):
            return
        self.model.enable_split_sampling()
        self._split_sampling = True
        logger.info(
            "Split sampling for structured outputs: enabled. The forward graph ends "
            "at the logits, and a sampler graph applies the grammar bitmask (vocab "
            "shard %s of %d tokens).",
            self.model.split_sampling_vocab_shard,
            self.model.config.vocab_size,
        )

    def _run_split_step(self, grammar_output) -> None:
        """Run the sampler graph of the pending step of split sampling.

        The sampler graph applies the grammar bitmask of ``grammar_output``,
        samples, and commits the tokens to the slot state. The pending step then
        has its sampled tokens.

        Args:
            grammar_output: The grammar output of the engine for the step, or None
                to allow every token.
        """
        pending = self._pending_step
        logits, model_input = pending.split_inputs
        token_bitmask = self._split_token_bitmask(
            grammar_output, pending.req_ids, int(logits.shape[0]), logits.device
        )
        tokens, bundle = self._run_split_sampler(logits, token_bitmask, model_input)
        # A queued graph reads its inputs after the host launches it. Keep them
        # until the next sampler graph is in flight, as for the forward graph.
        self._submitted_sampler_keepalive = (token_bitmask, model_input, tokens, bundle)
        self.apply_committed_state(*bundle)
        self._pending_step = pending._replace(sampled_future=tokens, split_inputs=None)

    def _split_token_bitmask(
        self, grammar_output, req_ids: list[str], rows: int, device: torch.device
    ) -> torch.Tensor:
        """Return the packed grammar bitmask for the vocab shard of this rank.

        The shard is ``split_sampling_vocab_shard``. The bits stay packed, so a step
        copies 1 bit for each token, and the sampler graph unpacks them.

        Args:
            grammar_output: The grammar output of the engine, or None.
            req_ids: The request of each output row of the step, in row order.
            rows: Number of output rows of the step, padding included.
            device: The device of the logits.

        Returns:
            uint8 ``[rows, ceil(width / 8)]`` bitmask of the ``width`` tokens of
            the shard. A step without structured output gets a cached bitmask that
            allows every token.
        """
        if (
            grammar_output is None
            or grammar_output.grammar_bitmask is None
            or not grammar_output.structured_output_request_ids
        ):
            return self._allow_all_token_bitmask(rows, device)
        vocab_start, vocab_width = self.model.split_sampling_vocab_shard
        token_bitmask = build_token_bitmask(
            grammar_output.grammar_bitmask,
            grammar_output.structured_output_request_ids,
            req_ids,
            rows,
            vocab_start,
            vocab_width,
        )
        # A new device tensor for each step, so the copy never writes a buffer that a
        # queued sampler graph still reads.
        return torch.from_numpy(token_bitmask).to(device)

    def _run_split_sampler(
        self,
        logits: torch.Tensor,
        token_bitmask: torch.Tensor,
        model_input,
        *,
        warmup: bool = False,
    ):
        """Run the sampler graph of one step. See ``NeuronSplitSamplerAdapter``.

        Returns:
            The sampled tokens and the state tensors that the graph commits.
        """
        rs = self.request_state
        guard = contextlib.nullcontext() if warmup else self._serve_forward_guard()
        # Use the base compiler args, also inside the decode scope of
        # warmup_decode, so each row count gets one sampler graph.
        with guard, scoped_compiler_args(None):
            return self._split_sampler_adapter(
                logits,
                token_bitmask,
                rs.sampling_params,
                model_input.row_to_slot,
                model_input.slot_active_row,
                model_input.query_len_by_slot,
                model_input.prefill_len,
                rs.token_ids,
                rs.num_computed_tokens,
                rs.total_len,
                rs.last_sampled_tokens,
            )

    def _logit_mask_vocab_shard(self) -> tuple[int, int]:
        """Return the vocabulary shard that the local LM head samples from.

        With on-device sampling, each rank samples from its own shard of the
        column-parallel LM head. The runner sends only that shard of the
        structured-output mask to the device. The shard is read from the LM
        head itself, so the mask follows the group that the LM head is sharded
        over.

        Returns:
            The ``(vocab_start, vocab_width)`` pair of the local shard.
        """
        if self._logit_mask_shard is None:
            lm_head = self.model.lm_head
            width = lm_head.out_features_per_rank
            self._logit_mask_shard = (lm_head.tp_rank * width, width)
        return self._logit_mask_shard

    def _noop_logit_mask(self, num_rows: int, device: torch.device) -> torch.Tensor:
        """Return a cached all-True mask for a step without a grammar bitmask.

        The graphs only read the mask, so one tensor for each row count and
        device can serve every step, including steps that are still in flight.

        Args:
            num_rows: Padded output-row count of the graph.
            device: Device of the step operands.

        Returns:
            A ``[num_rows, vocab_width]`` bool tensor of ``True`` values.
        """
        key = (num_rows, device)
        mask = self._noop_logit_masks.get(key)
        if mask is None:
            _, width = self._logit_mask_vocab_shard()
            mask = torch.ones((num_rows, width), dtype=torch.bool, device=device)
            self._noop_logit_masks[key] = mask
        return mask

    def _allow_all_token_bitmask(
        self, num_rows: int, device: torch.device
    ) -> torch.Tensor:
        """Return a cached packed bitmask of the sampler graph that allows every token.

        Args:
            num_rows: Padded output-row count of the sampler graph.
            device: Device of the step operands.

        Returns:
            A uint8 ``[num_rows, ceil(width / 8)]`` tensor of 255 for the ``width``
            tokens of ``split_sampling_vocab_shard``.
        """
        key = ("bitmask", num_rows, device)
        bitmask = self._noop_logit_masks.get(key)
        if bitmask is None:
            _, width = self.model.split_sampling_vocab_shard
            bitmask = torch.full((num_rows, -(-width // 8)), 255, dtype=torch.uint8)
            bitmask = bitmask.to(device)
            self._noop_logit_masks[key] = bitmask
        return bitmask

    def _tp_rank(self) -> int:
        """Return this worker's tensor-parallel rank (zero in CPU simulation).

        Raises:
            AssertionError: If the tensor-parallel group is unavailable during
                device execution.
        """
        from vllm.distributed.parallel_state import get_tp_group

        # get_tp_group() ASSERTS the group is initialized. In CPU-simulation tests it is not, so fall
        # back to rank 0 (single-shard) only there. On the real device the group MUST be initialized;
        # do not swallow the assertion there: a silent rank-0 fallback
        # would corrupt shard-local embedding and token offsets.
        try:
            tp_group = get_tp_group()
            return tp_group.rank_in_group if tp_group is not None else 0
        except AssertionError:
            if not (self._is_cpu_mode() or self._is_synthetic_model):
                raise
            return 0

    def _stateless_rank_tensor(self, device: torch.device) -> torch.Tensor:
        """Return the rank tensor of the stateless decode call: a 0-d int32 tensor.

        The forward adapter takes a ``[1]`` rank tensor. The shape is part of
        the traced graph, and the GK decode graph takes a 0-d one.
        """
        cache = self.__dict__.setdefault("_stateless_rank_by_device", {})
        tensor = cache.get(device)
        if tensor is None:
            tensor = torch.tensor(self._tp_rank(), dtype=torch.int32, device=device)
            cache[device] = tensor
        return tensor

    # ------------------------------------------------------------------
    # Compile and warmup.
    # ------------------------------------------------------------------
    def redecorate_compiled_model(self) -> None:
        """Compile the forward adapter again, so it loads the flushed package.

        A multimodal model also gets a fresh encoder wrapper.

        Examples:
            >>> runner.redecorate_compiled_model()  # doctest: +SKIP
        """
        self._kv_cache_page_copy_kernels = {}
        self._kv_cache_page_copy_ready_buckets = {}
        self._compile_forward_adapter()

    def _encoder_attr(self) -> str | None:
        """Return the model attribute that holds the encoder tower, or None.

        Qwen3-VL names its encoder ``visual`` and Qwen3-ASR names it
        ``audio_tower``. ``embed_multimodal`` calls ``self.<attr>(...)``, so
        the compiled wrapper must replace that same attribute.
        """
        if self.encoder_neuron_config is None or self.model is None:
            return None
        for attr in ("visual", "audio_tower"):
            if getattr(self.model, attr, None) is not None:
                return attr
        return None

    def _compile_encoder(self, fullgraph_enabled: bool, use_capture: bool) -> None:
        """Compile the multimodal encoder tower separately from the adapter.

        The encoder runs from ``embed_multimodal``, not from the model forward
        that the adapter traces, so the adapter compile does not cover it.
        Mirror ``NeuronModelRunner.load_model``: compile with the same backend
        and options, and publish a graph-capture wrapper on the XLA route.
        Compile the unwrapped tower each time, so a re-decoration does not
        nest wrappers.

        Args:
            fullgraph_enabled: Whether to compile with ``fullgraph``.
            use_capture: Whether to publish a graph-capture wrapper.
        """
        attr = self._encoder_attr()
        self._compiled_encoder_attr = attr
        if attr is None:
            self.encoder_capture_backend = None
            return
        encoder = getattr(self.model, attr)
        encoder = getattr(encoder, "_orig_mod", encoder)
        self.encoder_capture_backend = (
            torch.compile(
                encoder,
                backend="neuron_libtorch_graph_capture",
                fullgraph=fullgraph_enabled,
                options=self.compile_options,
            )
            if use_capture
            else None
        )
        # torch.compile pops guard_filter_fn from options, so build a fresh dict.
        guard_filter_fn = envs.get_precompile_guard_filter_fn()
        guard_opt = {"guard_filter_fn": guard_filter_fn} if guard_filter_fn else {}
        setattr(
            self.model,
            attr,
            torch.compile(
                encoder,
                backend=envs.get_compile_backend_name(),
                fullgraph=fullgraph_enabled,
                options={**self.compile_options, **guard_opt},
            ),
        )
        logger.info("Multimodal encoder (%s) compiled separately", attr)

    def _compile_forward_adapter(self) -> None:
        """Compile and publish the forward adapter for the loaded model.

        Compile the adapter unless eager mode or the synthetic model is in use.
        When supported, also publish a graph-capture adapter for parallel
        compilation. Debug mode allows graph breaks and disables graph capture.

        Raises:
            RuntimeError: If the model is not loaded or device eager execution
                is requested.
        """
        if self.model is None:
            raise RuntimeError(
                "load_model() must run before _compile_forward_adapter()"
            )
        emit_gathered_logits = self._emit_debug_logits or self._logprobs_enabled
        adapter: torch.nn.Module
        if self._speculator is not None:
            # A step with recurrent read pages asks the model for per-token
            # checkpoints. See NeuronSpecVerifyAdapter.
            adapter = NeuronSpecVerifyAdapter(
                self.model,
                emit_gathered_logits=emit_gathered_logits,
                synthetic_acceptance_rates=_synthetic_acceptance_rates(
                    self.vllm_config.speculative_config
                ),
            )
        elif self._is_pooling:
            adapter = NeuronPoolingForwardAdapter(self.model)
        else:
            adapter = NeuronForwardAdapter(
                self.model,
                emit_gathered_logits=emit_gathered_logits,
                split_sampling=self._split_sampling,
            )
        split_sampler = (
            NeuronSplitSamplerAdapter(self.model) if self._split_sampling else None
        )

        # Match Model Runner V1: configured buckets intentionally specialize
        # the compiled forward, so a static Dynamo cache limit adds no value.
        torch._dynamo.config.cache_size_limit = 2**62
        # Trace one static graph for each bucket. An NKI kernel cannot trace a
        # symbolic dim.
        torch._dynamo.config.automatic_dynamic_shapes = False

        self._stateless_decode = self._use_stateless_decode()
        if self._stateless_decode and self._stateless_state is None:
            self._stateless_state = StatelessDecodeState(
                self.request_state.num_state_rows
            )

        cpu_mode = self._is_cpu_mode()
        eager_mode = self.vllm_config.model_config.enforce_eager
        debug_mode = envs.VLLM_NEURON_DEBUG_MODE
        fullgraph_enabled = not debug_mode and bool(
            getattr(self.model, "neuron_compile_fullgraph", True)
        )
        # TODO: Temporary. Explicit compile regions exist for the recurrent
        # cache child graphs of hybrid models, which break the forward into
        # several graphs (see v2/trace_jobs.py). Remove this path when hybrid
        # models compile as one graph.
        explicit_regions = bool(
            getattr(self.model, "uses_explicit_neuron_compile_regions", False)
        )
        if not fullgraph_enabled and not debug_mode and not explicit_regions:
            raise ValueError(
                "The model disables full-graph compilation without explicit "
                "compile regions. Add the regions or enable full-graph compilation."
            )
        self._fullgraph_enabled = fullgraph_enabled
        if eager_mode and not cpu_mode:
            raise RuntimeError(
                "enforce_eager is not supported on Neuron for the V2 runner; "
                "it is permitted only in CPU mode."
            )
        if eager_mode:
            torch.compiler.set_stance("force_eager")
        if debug_mode:
            logger.info(
                "VLLM_NEURON_DEBUG_MODE enabled: fullgraph=False "
                "(allows print statements and graph breaks)"
            )
        if eager_mode or self._is_synthetic_model:
            self._forward_adapter = adapter
            self._split_sampler_adapter = split_sampler
            self.capture_backend_model = None
            self._stateless_decode_model = (
                self.model if self._stateless_decode else None
            )
            self._stateless_decode_capture_model = None
            if self._speculator is not None:
                self._draft_adapter, self._draft_capture_model = (
                    self._speculator.compile_adapter(
                        eager=True,
                        backend=envs.get_compile_backend_name(),
                        fullgraph=not debug_mode,
                        options=self.compile_options,
                        capture=False,
                    )
                )
            return

        from libtorch_neuronx_lite import envs as libtorch_envs

        skip_graph_capture_backend = (
            libtorch_envs.NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND
        )
        use_capture = not (
            cpu_mode
            or envs.is_native_backend()
            or debug_mode
            or skip_graph_capture_backend
            or explicit_regions
        )
        guard_filter = envs.get_precompile_guard_filter_fn()
        guard_options = {"guard_filter_fn": guard_filter} if guard_filter else {}
        prepare_regions = getattr(self.model, "prepare_neuron_compile_regions", None)
        if prepare_regions is not None:
            # The model retains this callback for its child graphs. Keep the
            # runner and its native connector out of the cached guard payload.
            region_backend = envs.get_compile_backend_name()
            region_options = {**self.compile_options, **guard_options}

            def compile_region(module: torch.nn.Module) -> torch.nn.Module:
                return torch.compile(
                    module,
                    backend=region_backend,
                    fullgraph=True,
                    options=dict(region_options),
                )

            prepare_regions(compile_region)
        if not use_capture:
            self.capture_backend_model = None
        else:
            self.capture_backend_model = torch.compile(
                adapter,
                backend="neuron_libtorch_graph_capture",
                fullgraph=fullgraph_enabled,
                options={**self.compile_options, **guard_options},
            )

        self._forward_adapter = torch.compile(
            adapter,
            backend=envs.get_compile_backend_name(),
            fullgraph=fullgraph_enabled,
            options={**self.compile_options, **guard_options},
        )
        if split_sampler is not None:
            self._split_sampler_adapter = torch.compile(
                split_sampler,
                backend=envs.get_compile_backend_name(),
                fullgraph=fullgraph_enabled,
                options=self.compile_options,
            )
        if self._stateless_decode:
            # Compile the model itself, so the decode graph is traced from the
            # model's own forward.
            # torch.compile pops guard_filter_fn from options, so build a fresh dict.
            guard_filter_fn = envs.get_precompile_guard_filter_fn()
            guard_opt = {"guard_filter_fn": guard_filter_fn} if guard_filter_fn else {}
            self._stateless_decode_model = torch.compile(
                self.model,
                backend=envs.get_compile_backend_name(),
                fullgraph=fullgraph_enabled,
                options={**self.compile_options, **guard_opt},
            )
            self._stateless_decode_capture_model = (
                torch.compile(
                    self.model,
                    backend="neuron_libtorch_graph_capture",
                    fullgraph=fullgraph_enabled,
                    options=self.compile_options,
                )
                if use_capture
                else None
            )
        else:
            self._stateless_decode_model = None
            self._stateless_decode_capture_model = None
        # Explicit compile regions belong to the target model. The encoder and
        # the draft graph keep full-graph compilation, so a graph break there
        # still fails instead of splitting the graph.
        self._compile_encoder(not debug_mode, use_capture)
        if self._speculator is not None:
            # Same backend, options, and capture route as the target graph.
            self._draft_adapter, self._draft_capture_model = (
                self._speculator.compile_adapter(
                    eager=False,
                    backend=envs.get_compile_backend_name(),
                    fullgraph=not debug_mode,
                    options=self.compile_options,
                    capture=use_capture,
                )
            )

    def _materialize_output(self, output) -> None:
        """Bring every tensor in a forward output (the ``(sampled, bundle, next_token_by_slot)`` nest) to CPU.

        Async ``self._forward_adapter(...)`` returns device futures; warmup discards the result, so
        without an explicit readback the future never resolves and lingers in the NRT queue. Recurse so
        the sampled tensor, the 4-tuple state bundle, AND the ordinary-future carry are all drained.
        """
        if torch.is_tensor(output):
            output.cpu()
        elif isinstance(output, (tuple, list)):
            for item in output:
                self._materialize_output(item)

    def _warmup(self, model_input) -> None:
        """Run one synthetic input through the adapter.

        Materialize asynchronous output so all warmup futures complete.

        Args:
            model_input (NeuronModelInput): Synthetic fixed-shape graph input.

        Raises:
            RuntimeError: If the adapter or KV cache has not been initialized.
        """
        if self._forward_adapter is None:
            raise RuntimeError(
                "_compile_forward_adapter() must run before warmup (adapter not published)"
            )
        if self._kv_cache_config is None:
            raise RuntimeError("initialize_kv_cache() must run before warmup")
        # Held for the whole call, like the operands of model_input.
        state = self._warmup_state_tensors()
        output = self._run_forward_adapter(model_input, state_tensors=state)
        if self._split_sampling:
            # Compile the sampler graph of the rows of this forward graph. The
            # parallel trace pool captures only the forward graphs, so the sampler
            # graph compiles here, in process.
            logits = output[0]
            rows = int(logits.shape[0])
            sampled = self._run_split_sampler(
                logits,
                self._split_token_bitmask(None, [], rows, logits.device),
                model_input,
                warmup=True,
            )
            output = (output, sampled)
        if self._speculator is not None:
            # Compile the draft graph of the same bucket. Like the verify
            # graph, it writes the live state in place (see warmup_decode).
            draft_output = self._run_draft_adapter(model_input, output)
            output = (output, draft_output)
        if (
            self.use_async_scheduling
            or self._speculator is not None
            or envs.is_native_backend()
        ):
            # Decode warmup writes the speculative state back from the host
            # after each graph. Read the outputs first, so that no graph in
            # flight writes the state after that restore.
            self._materialize_output(output)

    def _warmup_state_tensors(self) -> dict:
        """Return the state tensors that one warmup graph binds.

        The graphs advance the computed-token counts in place, and the verify
        graph computes its positions from them. With the live counts, a count
        that an earlier warmup graph left behind (the prefill bucket in slot
        zero) puts the synthetic rows at positions that their block rows do
        not hold. Each warmup graph gets fresh zero counts, the values of the
        host-built synthetic rows. The other state keeps the live tensors.

        Returns:
            Named state tensors for :meth:`_build_forward_adapter_kwargs`.
        """
        rs = self.request_state
        state = {
            "token_store": rs.token_ids,
            "num_computed_tokens": torch.zeros_like(rs.num_computed_tokens),
            "total_len": torch.zeros_like(rs.total_len),
            "last_sampled_tokens": torch.zeros_like(rs.last_sampled_tokens),
            "sampling_params": rs.sampling_params,
            "next_token_by_slot": self._next_token_by_slot,
        }
        if self._draft_by_slot is not None:
            state["draft_by_slot"] = self._draft_by_slot
        # A hybrid speculative graph also reads and commits the accepted
        # recurrent page of each slot. Zero pages read cold state, like the
        # zero counts, and leave the live pages unchanged. Allocate them once
        # and clear them for each graph.
        if self._warmup_recurrent_pages is None:
            self._warmup_recurrent_pages = {}
        warmup_pages = self._warmup_recurrent_pages
        for group, pages in enumerate(self._recurrent_read_pages_by_group):
            if pages is None:
                continue
            zero_pages = warmup_pages.get(group)
            if zero_pages is None or zero_pages.shape != pages.shape:
                zero_pages = torch.zeros_like(pages)
                warmup_pages[group] = zero_pages
            else:
                zero_pages.zero_()
            state[f"recurrent_read_pages_{group}"] = zero_pages
        return state

    def warmup_prefill(self, bucket_size: int, kv_segment_size: int = 0) -> None:
        """Compile one configured prefill graph via the synthetic prefill input."""
        self._validate_prefill_compile_target(bucket_size, kv_segment_size)
        self._warmup(self._build_prefill_synthetic_inputs(bucket_size, kv_segment_size))

    def _capture_model_input(self, model_input: NeuronModelInput) -> None:
        """Capture one synthetic input with the graph-capture adapter."""
        if self.capture_backend_model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        input_device = model_input.positions.device
        if self._runs_stateless_decode(model_input):
            if self._stateless_decode_capture_model is None:
                raise RuntimeError("Stateless decode capture model is not compiled.")
            try:
                self._stateless_decode_capture_model(
                    **self._build_stateless_decode_kwargs(model_input, stage=False)
                )
            except CaptureComplete:
                pass
            return
        kwargs = self._build_forward_adapter_kwargs(
            model_input,
            state_device=None if input_device == self.device else input_device,
        )
        try:
            self.capture_backend_model(**kwargs)
        except CaptureComplete:
            pass
        self._capture_draft_model_input(model_input)

    def _capture_draft_model_input(self, model_input: NeuronModelInput) -> None:
        """Capture the draft graph of one bucket, when capture is on.

        The draft graph is captured against placeholder target outputs of the
        serving shapes. Each bucket is captured once.
        """
        if self._draft_capture_model is None:
            return
        key = (
            model_input.is_prefill,
            model_input.padded_num_tokens,
            model_input.padded_num_reqs,
            model_input.kv_segment_size,
        )
        captured = self._captured_draft_keys
        if key in captured:
            return
        captured.add(key)
        input_device = model_input.positions.device
        state_device = None if input_device == self.device else input_device
        forward_output = self._synthetic_forward_output(model_input, input_device)
        kwargs = self._build_draft_adapter_kwargs(
            model_input, forward_output, state_device=state_device
        )
        try:
            self._draft_capture_model(**kwargs)
        except CaptureComplete:
            pass

    def _capture_draft_graphs(self) -> None:
        """Capture every draft graph that this server warms up.

        The parallel trace pool of the worker captures only the target graphs,
        so capture the draft graphs here, in process, before the parallel
        compile. The bucket set follows warmup: prefill buckets unless this is
        a decode-only server, decode row buckets unless this is a prefill-only
        server.
        """
        if self._draft_capture_model is None:
            return
        kv_cfg = self.vllm_config.kv_transfer_config
        producer = kv_cfg is not None and kv_cfg.is_kv_producer
        consumer = kv_cfg is not None and kv_cfg.is_kv_consumer
        if not (consumer and not producer):
            for bucket in self.num_batched_tokens_buckets:
                for segment in self.neuron_config.kv_segment_size_buckets or [0]:
                    self._capture_draft_model_input(
                        self._build_prefill_synthetic_inputs(bucket, segment)
                    )
        if not (producer and not consumer):
            for batch_size in self.num_seqs_buckets:
                with scoped_compiler_args(self.resolve_graph_compiler_args("decode")):
                    for model_input in self._decode_graph_inputs(batch_size):
                        self._capture_draft_model_input(model_input)

    def extract_prefill_graphs(
        self,
        bucket_size: int,
        kv_segment_size: int,
        device: torch.device | None = None,
    ) -> None:
        """Capture one prefill graph in the current process."""
        logger.info(
            "Capturing prefill graphs for: bucket_size=%s, kv_segment_size=%s",
            bucket_size,
            kv_segment_size,
        )
        model_input = self._build_prefill_synthetic_inputs(
            bucket_size,
            kv_segment_size,
            device=device,
        )
        self._capture_model_input(model_input)
        logger.debug(
            "Graph capture for prefill completed: bucket_size=%s, kv_segment_size=%s",
            bucket_size,
            kv_segment_size,
        )

    def extract_decode_graphs(
        self,
        batch_size: int,
        context_len: int = 256,
        ctx_bucket: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Capture one decode graph in the current process."""
        logger.info("Capturing decode graphs for: batch_size=%s", batch_size)
        # Scope the decode graph's per-graph compiler args (mirrors V1's
        # _plain_decode_capture); a no-op (None) when per-graph tuning is off.
        with scoped_compiler_args(self.resolve_graph_compiler_args("decode")):
            for model_input in self._decode_graph_inputs(
                batch_size, ctx_bucket=ctx_bucket, device=device
            ):
                self._capture_model_input(model_input)
        logger.debug("Graph capture for decode completed: batch_size=%s", batch_size)

    def warmup_decode(
        self, batch_size: int, context_len: int = 0, ctx_bucket=None
    ) -> None:
        """Compile the configured decode graphs via the synthetic decode inputs.

        With speculative decoding, this compiles the verify graph and the
        one-token graph. These graphs and the draft graph write the request
        state and the drafts in place. Each graph starts from the state that
        decode warmup found, and that state is back when this returns.
        """
        self._validate_decode_bucket(batch_size)
        restore_state = self._snapshot_spec_warmup_state()
        # Scope the decode graph's per-graph compiler args (mirrors V1's
        # _plain_decode_forward); a no-op (None) when per-graph tuning is off.
        with scoped_compiler_args(self.resolve_graph_compiler_args("decode")):
            for model_input in self._decode_graph_inputs(
                batch_size, ctx_bucket=ctx_bucket
            ):
                restore_state()
                self._warmup(model_input)
        restore_state()

    def _snapshot_spec_warmup_state(self) -> Callable[[], None]:
        """Save the speculative state that decode warmup changes.

        The verify graph commits the counts, the token rows and the last
        sampled tokens in place, and the draft graph stores its drafts in
        place. A hybrid warmup graph commits its accepted recurrent pages into
        the zero pages of ``_warmup_state_tensors``, so the live pages do not
        change; their restore below only guards against a warmup path that
        binds them. Without a restore, the one-token graph starts from the counts
        of the verify graph. Its synthetic rows then run at positions that
        warmup did not choose. Before warmup rows had their own KV blocks,
        this state made the decode warmup of a GPT-OSS EAGLE3 server fail.
        The failure was an out-of-bounds access in the MoE decode kernel.

        Returns:
            A function that writes the saved values back. Without a
            speculator, the function does nothing.

        Example:
            >>> restore = runner._snapshot_spec_warmup_state()  # doctest: +SKIP
            >>> restore()  # doctest: +SKIP
        """
        if self._speculator is None:
            return lambda: None
        rs = self.request_state
        names = ("num_computed_tokens", "total_len", "last_sampled_tokens", "token_ids")
        # On a CPU device, cpu() returns the live tensor, so clone it.
        saved = {name: getattr(rs, name).cpu().clone() for name in names}
        drafts = self._draft_by_slot
        saved_drafts = drafts.cpu().clone() if drafts is not None else None
        # A warmup graph commits into the private zero pages of
        # _warmup_state_tensors, so the live pages below do not change. Keep
        # their values anyway, so a warmup path that binds the live pages
        # cannot leak a committed page into serving.
        saved_pages = tuple(
            pages.cpu().clone() if pages is not None else None
            for pages in self._recurrent_read_pages_by_group
        )

        def restore() -> None:
            for name in names:
                live = getattr(rs, name)
                live.copy_(saved[name].to(live.device))
            if saved_drafts is not None:
                drafts.copy_(saved_drafts.to(drafts.device))
            for live, pages in zip(
                self._recurrent_read_pages_by_group, saved_pages, strict=True
            ):
                if pages is not None:
                    live.copy_(pages.to(live.device))

        return restore

    def parallel_compile(self) -> None:
        """Compile captured HLOs once across this tensor-parallel group."""
        if self.capture_backend_model is None:
            return
        self._capture_draft_graphs()

        from vllm.distributed.parallel_state import get_tp_group

        from libtorch_neuronx_lite import envs as libtorch_envs
        from libtorch_neuronx_lite.compile.parallel_compile import (
            parallel_compile as neuron_parallel_compile,
        )

        tp_group = get_tp_group()
        neuron_parallel_compile(
            options=self.compile_options,
            # Graph capture uses rank-scoped cache directories whenever
            # torch.distributed is initialized, including TP=1. Preserve that
            # layout contract by always selecting distributed discovery here.
            rank=tp_group.rank_in_group,
            world_size=tp_group.world_size,
            remote_cache_dir=libtorch_envs.NEURON_LIBTORCH_REMOTE_CACHE,
        )

    def _validate_prefill_compile_target(
        self, bucket_size: int, kv_segment_size: int
    ) -> None:
        config = self.neuron_config
        if bucket_size not in config.num_batched_tokens_buckets:
            raise ValueError(
                f"prefill bucket {bucket_size} is not configured; expected one of "
                f"{config.num_batched_tokens_buckets}"
            )
        segment_buckets = config.kv_segment_size_buckets or [0]
        if kv_segment_size not in segment_buckets:
            raise ValueError(
                f"KV segment size {kv_segment_size} is not configured; expected one of "
                f"{segment_buckets}"
            )

    def _validate_decode_bucket(self, batch_size: int) -> None:
        buckets = self.num_seqs_buckets
        if batch_size not in buckets:
            raise ValueError(
                f"decode batch bucket {batch_size} is not configured; expected one of "
                f"{buckets}"
            )

    def _dp_collectives_active(self) -> bool:
        """Whether cross-DP collectives fire inside this deployment's graphs.

        True for data_parallel_size > 1 with expert parallelism or component
        DP (same rule as V1): the MoE all-to-all and the embedding/LM-head DP
        gathers then span DP ranks, so every participant must dispatch a NEFF
        with the same token dimension. Draft MLP DP counts only with
        speculative decoding, the only mode that runs the draft graph.
        Replica DP (dense) runs each engine as an independent DP=1 process and
        never reaches here.
        """
        parallel_config = self.vllm_config.parallel_config
        if getattr(parallel_config, "data_parallel_size", 1) <= 1:
            return False
        nc = self.neuron_config
        if bool(getattr(parallel_config, "enable_expert_parallel", False)) or any(
            getattr(nc, name, 1) > 1
            for name in (
                "attention_dp_size",
                "embedding_dp_size",
                "mlp_dp_size",
                "lm_head_dp_size",
            )
        ):
            return True
        return (
            getattr(self.vllm_config, "speculative_config", None) is not None
            and (getattr(nc, "draft_mlp_dp_size", None) or 1) > 1
        )

    def _draft_dp_collectives_active(self) -> bool:
        """Whether the EAGLE3 draft graph runs collectives that span DP ranks.

        The draft model shards its embedding vocab, its LM-head vocab and its
        MLP intermediate over the enlarged TP groups of component data
        parallelism (it reads the process-wide groups, not its own neuron
        config), so the draft graph then gathers across DP ranks like the
        target does. Expert parallelism alone adds no draft collective: the
        draft is dense.

        Returns:
            True when a rank that skips the draft graph would leave the draft
            collectives of the busy ranks without a partner.
        """
        if self._speculator is None or not self._dp_collectives_active():
            return False
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_draft_mlp_dp_size,
            get_neuron_embedding_dp_size,
            get_neuron_lm_head_dp_size,
        )

        return (
            max(
                get_neuron_embedding_dp_size(),
                get_neuron_lm_head_dp_size(),
                get_neuron_draft_mlp_dp_size(),
            )
            > 1
        )

    def _dp_sync_shape(
        self, prefill_tokens: int, decode_rows: int, narrow: bool = False
    ) -> tuple[int, int, bool]:
        """MAX-reduce the per-step shape vote across the DP group, per phase.

        The vote is a 3-element ``[prefill_tokens, decode_rows, narrow]``
        tensor: a prefilling rank votes ``(tokens, 0, 0)``, a decoding rank
        ``(0, rows, narrow)``, an idle rank ``(0, 0, 0)``. The two phases MUST
        stay in separate channels: a single scalar lets a prefill token count
        reach an idle rank that reads it as a decode row count and selects
        from the wrong bucket list. Every rank runs exactly one collective per
        step, so the reduce pairs by order regardless of phase.

        ``narrow`` votes the verify row width of speculative decoding: a rank
        with a row near max_model_len needs one token per row instead of
        ``K + 1``. The width is part of the verify graph's token dimension, so
        the group runs one token per row when any rank needs it. Running a
        row without its drafts is correct at any length.

        The reduced values are the INPUT to bucket selection; every rank then
        picks the bucket independently, keeping the picker pure (boundaries are
        identical across ranks). CPU-side reduce: the result selects the NEFF
        to dispatch and must materialize as a Python int before any device op.

        On V2 decode context-length buckets are refused at startup when DP
        collectives are active (see
        :meth:`_resolve_decode_context_length_buckets`). Speculative decoding
        needs no spec/non-spec channel: every decode step runs the verify graph,
        bootstrap rows included, so V1's ``local_force_nonspec`` channel for KV
        transfer has no V2 counterpart.

        Returns:
            ``(group_tokens, group_rows, group_narrow)``.
        """
        if not self._dp_collectives_active():
            return prefill_tokens, decode_rows, narrow

        pinned_rows = self._dp_reduce_identity_rows()
        if pinned_rows is not None:
            # A collective is all or nothing: a rank that fell back into the
            # reduce while its peers skipped it would block until the timeout.
            # So a prefill-shape step raises instead of reducing.
            if prefill_tokens:
                raise RuntimeError(
                    "The DP shape-reduce identity holds only for decode-shape steps on "
                    f"a pure KV consumer, but this rank has prefill_tokens={prefill_tokens}. "
                    "Change the configuration so the fast path turns off, or report this."
                )
            # An idle rank cannot see whether a peer is busy, so it assumes the
            # group decodes. The answer is uniform, so every rank dispatches the
            # same graph; the cost is one dummy decode on an all-idle step.
            return 0, pinned_rows, False

        from vllm.distributed.parallel_state import get_dp_group

        group = get_dp_group().cpu_group
        t = torch.tensor(
            [prefill_tokens, decode_rows, int(narrow)], device="cpu", dtype=torch.int32
        )
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=group)
        group_tokens, group_rows, group_narrow = int(t[0]), int(t[1]), bool(t[2])
        if group_tokens > 0 and group_rows > 0:
            # Hard raise (not assert, which -O strips): a bypassed guard lets
            # an idle rank dispatch a prefill NEFF into a decode rank's
            # all-to-all — a silent shape mismatch.
            raise RuntimeError(
                f"DP ranks disagree on phase this step: prefill_tokens={group_tokens} "
                f"and decode_rows={group_rows} are both nonzero. Mixed prefill/decode "
                "phases across the EP-spanning DP group dispatch NEFFs with different "
                "token dimensions and are not reconciled on V2 (same posture as V1, "
                "where production wide-EP separates prefill and decode fleets via "
                "disaggregated inference)."
            )
        return group_tokens, group_rows, group_narrow

    def _dp_reduce_identity_rows(self) -> int | None:
        """Return the decode row count the DP shape reduce always yields, or None.

        The reduce in :meth:`_dp_sync_shape` is an identity when configuration
        pins its result, so each rank can pick the group's graph locally and
        skip the per-step host collective:

        1. Asynchronous scheduling. The reduce is also what paces an idle rank;
           its replacement, the dummy readback in :meth:`execute_dummy_batch`,
           relies on the asynchronous path.
        2. A pure KV consumer. Every prompt arrives over the network, so no
           rank runs a prefill-shape step and every vote is a decode row count
           or an idle zero.
        3. The Neuron scheduler, whose worst-case KV admission keeps a decode
           node from preempting. A preempted request resumes as a local prefill.
        4. ``kv_load_failure_policy`` is not ``"recompute"``, which reschedules
           a failed KV load as a local prefill.
        5. One ``num_seqs_buckets`` entry, so every rank selects that bucket
           whatever the MAX is.
        6. No speculative decoding. The verify row width is a per-rank
           decision near max_model_len (see :meth:`_dp_sync_shape`), so
           configuration does not pin it.

        Decode context-length buckets are already excluded on V2 when DP
        collectives are active (see :meth:`_dp_sync_shape`). Same proof as the
        V1 runner's ``_dp_reduce_identity_constant``. All inputs are static
        configuration, so one check at first use is sound.

        Returns:
            The pinned decode row count, or None when the reduce must run.
        """
        if self._dp_identity_resolved:
            return self._dp_identity_rows
        kv_cfg = getattr(self.vllm_config, "kv_transfer_config", None)
        pure_consumer = (
            kv_cfg is not None
            and bool(kv_cfg.is_kv_consumer)
            and not bool(kv_cfg.is_kv_producer)
        )
        from vllm_neuron.vllm.model_runner_v2_policy import _scheduler_class_path

        scheduler_path = _scheduler_class_path(
            self.vllm_config.scheduler_config.scheduler_cls
        )
        neuron_scheduler = scheduler_path in (
            "vllm_neuron.vllm.core.scheduler.NeuronScheduler",
            "vllm_neuron.vllm.core.scheduler.NeuronAsyncScheduler",
        )
        load_failure_policy = (
            kv_cfg.kv_load_failure_policy if kv_cfg is not None else None
        )
        buckets = list(self.num_seqs_buckets)
        speculative = self._speculator is not None
        pinned = (
            self.use_async_scheduling
            and pure_consumer
            and neuron_scheduler
            and load_failure_policy != "recompute"
            and len(buckets) == 1
            and not speculative
        )
        self._dp_identity_rows = int(buckets[0]) if pinned else None
        self._dp_identity_resolved = True
        logger.info(
            "V2 DP shape-reduce identity fast path: %s. async_scheduling=%s, "
            "pure_kv_consumer=%s, scheduler=%s, kv_load_failure_policy=%s, "
            "num_seqs_buckets=%s, speculative_decoding=%s",
            "enabled" if pinned else "not provable, so the reduce runs",
            self.use_async_scheduling,
            pure_consumer,
            scheduler_path,
            load_failure_policy,
            buckets,
            speculative,
        )
        return self._dp_identity_rows

    def _build_dp_dummy_inputs(
        self,
        *,
        is_prefill: bool,
        token_bucket: int,
        row_bucket: int,
        spec_width: int = 0,
    ) -> NeuronModelInput:
        """Build a zero-active-row input for an idle-rank DP dummy dispatch.

        Runtime dummies MUST NOT touch live request state: unlike startup
        warmup, live requests may occupy slots when a dummy fires. An empty
        active set keeps every row padding (``input_valid_mask`` and
        ``valid_rows`` all False) and every slot-mapping entry
        ``NULL_BLOCK_ID``, so KV writes land in the reserved null block and no
        token store is read or written. The graph still dispatches at the
        group's bucket, which is all the cross-DP collective needs. A nonzero
        ``spec_width`` selects the verify graph of that row width.
        """
        empty32 = np.zeros(0, dtype=np.int32)
        empty64 = np.zeros(0, dtype=np.int64)
        return self._assemble_model_input(
            idx_mapping_np=empty32,
            num_computed=empty64,
            query_lens=empty64,
            prefill_lens_active=empty64,
            is_prefill=is_prefill,
            token_bucket=token_bucket,
            row_bucket=row_bucket,
            kv_segment_size=self.kv_segment_size if is_prefill else 0,
            spec_width=spec_width,
            stage=True,
        )

    def execute_dummy_batch(self) -> None:
        """Run an idle-rank synthetic dispatch for cross-DP EP synchronization.

        With expert parallelism across DP ranks, the MoE all-to-all inside the
        NEFF spans the DP group: a rank with no scheduled requests must still
        dispatch a graph with the group's token dimension or the busy ranks'
        collectives deadlock. Participate in the shape sync with a zero vote,
        read the group's phase from which channel is nonzero, and dispatch a
        zero-active-row input at the group's bucket (prefill or decode).

        The output is NOT read back while the shape reduce runs: nobody
        consumes a dummy's tokens, and a device-to-host copy would land on the
        critical path between consecutive NEFFs. A Python reference to the
        returned future is held instead (same rationale as the V1 dummy path /
        #3960): dropping it would let GC free the in-flight NRT input slices.
        The reference is superseded by the next dispatch. When the identity
        fast path skips the reduce, the previous dummy is read back instead to
        pace the idle rank. Under replica DP (dense) no cross-DP collective
        exists and this remains a no-op.

        With speculative decoding the group's decode graph is the verify graph
        at the group's row width. A busy rank runs the draft graph after every
        target graph. With expert parallelism alone the draft runs only
        tensor-parallel collectives, so an idle rank dispatches no draft graph.
        With component data parallelism the draft gathers across DP ranks (see
        :meth:`_draft_dp_collectives_active`), so the idle rank also
        dispatches the draft graph after its target dummy.

        With split sampling, the idle rank runs only the forward graph. No
        sampler graph has a collective outside one replica (see
        ``SplitSamplingMixin.enable_split_sampling``), so it needs none.
        """
        if not self._dp_collectives_active():
            return None
        group_tokens, group_rows, group_narrow = self._dp_sync_shape(0, 0)
        if group_tokens > 0:
            token_bucket = self._select_bucket(
                group_tokens,
                self.neuron_config.num_batched_tokens_buckets,
                "dp_dummy_tokens",
            )
            model_input = self._build_dp_dummy_inputs(
                is_prefill=True, token_bucket=token_bucket, row_bucket=1
            )
        elif group_rows > 0:
            row_bucket = self._select_bucket(
                group_rows, self.num_seqs_buckets, "dp_dummy_rows"
            )
            spec_width = self._spec_width
            if spec_width and group_narrow:
                spec_width = 1
            model_input = self._build_dp_dummy_inputs(
                is_prefill=False,
                token_bucket=row_bucket * max(spec_width, 1),
                row_bucket=row_bucket,
                spec_width=spec_width,
            )
        else:
            return None
        draft_output = None
        with self._serve_forward_guard():
            if self._runs_stateless_decode(model_input):
                # The busy ranks run the stateless decode graph, so the idle rank
                # must dispatch the same NEFF. The no-op reorder reads no state.
                output = self._stateless_decode_model(
                    **self._build_stateless_decode_kwargs(model_input, stage=True)
                )
            else:
                state_tensors = self._dp_dummy_state_tensors()
                output = self._forward_adapter(
                    **self._build_forward_adapter_kwargs(
                        model_input, state_tensors=state_tensors
                    )
                )
                if self._recurrent_read_pages_by_group:
                    # The dummy keeps its private pages. Hold the page outputs
                    # until the next dummy step, like the target outputs.
                    output, self._dp_dummy_pages_keepalive = output
                if self._draft_dp_collectives_active():
                    # A busy rank runs the draft graph after every target graph,
                    # and with component DP the draft gathers across DP ranks, so
                    # the idle rank runs it too, on its private draft store.
                    draft_output = self._draft_adapter(
                        **self._build_draft_adapter_kwargs(
                            model_input,
                            output,
                            draft_by_slot=state_tensors["draft_by_slot"],
                        )
                    )
        previous = self._dp_dummy_output_keepalive
        self._dp_dummy_output_keepalive = output
        # Hold the draft future for the same reason as the target future.
        self._dp_dummy_draft_keepalive = draft_output
        if previous is not None and self._dp_reduce_identity_rows() is not None:
            # Without the reduce nothing paces this rank, so an idle queue
            # could free-run ahead of the group. Read the previous dummy back
            # after submitting this one: at most two dummies stay in flight and
            # a busy peer always has a collective partner. The first output (the
            # sampled tokens, or the logits with split sampling) completes with
            # the whole graph, so reading one element of it is enough.
            previous[0].reshape(-1)[:1].cpu()
        return None

    def _dp_dummy_state_tensors(self) -> dict:
        """Persistent private state tensors for idle-rank DP dummies.

        Without split sampling, the forward adapter writes its state operands
        in place unconditionally (``token_ids.index_put_`` writes back the old value
        on non-committing rows), and a dummy future is not tracked in
        ``_inflight_graphs`` and therefore never drained before admission
        copies into request state. Binding live state tensors would be an
        aliased concurrent mutation; the dummy binds this private set
        instead. Allocated once (zeros match request-state startup values)
        and reused so every dummy dispatch aliases the same stable buffers.
        With speculative decoding the verify graph also reads the stored
        drafts, which the next draft graph replaces, so the set carries a
        private draft buffer too. A hybrid speculative graph also commits the
        accepted recurrent page of each slot, so the set carries private zero
        pages for each recurrent group once the cache exists.
        """
        if self._dp_dummy_state is None:
            rs = self.request_state
            self._dp_dummy_state = {
                "token_store": torch.zeros_like(rs.token_ids),
                "num_computed_tokens": torch.zeros_like(rs.num_computed_tokens),
                "total_len": torch.zeros_like(rs.total_len),
                "last_sampled_tokens": torch.zeros_like(rs.last_sampled_tokens),
                "sampling_params": torch.zeros_like(rs.sampling_params),
                "next_token_by_slot": torch.zeros_like(self._next_token_by_slot),
            }
            if self._draft_by_slot is not None:
                self._dp_dummy_state["draft_by_slot"] = torch.full_like(
                    self._draft_by_slot, NO_DRAFT_TOKEN
                )
        # A hybrid speculative graph also reads and commits the accepted
        # recurrent page of each slot. Give the dummy its own zero pages, so it
        # reads cold state and leaves the live pages of each slot unchanged.
        for group, pages in enumerate(self._recurrent_read_pages_by_group):
            name = f"recurrent_read_pages_{group}"
            if pages is not None and name not in self._dp_dummy_state:
                self._dp_dummy_state[name] = torch.zeros_like(pages)
        return self._dp_dummy_state

    # ------------------------------------------------------------------
    # State returned by compiled graphs.
    # ------------------------------------------------------------------
    def apply_committed_state(
        self,
        token_ids,
        num_computed_tokens,
        total_len,
        last_sampled_tokens,
    ) -> None:
        """Store the state tensors returned by the model graph.

        The step graphs, the speculative verify graph included, update their
        output rows' slots in place, so each returned tensor aliases its input.
        Saving those exact tensors makes the next graph depend on the current
        graph.

        Those graphs write only the slots their output rows name; padded rows
        name the sink. Slot quarantine keeps those slots from admission while the
        graph is in flight, so an admission copy into a free slot is not
        overwritten. The draft graph writes ``draft_by_slot`` the same way. The
        sampler graph of split sampling also writes only the slots of its rows.
        """
        rs = self.request_state
        rs.token_ids = token_ids
        rs.num_computed_tokens = num_computed_tokens
        rs.total_len = total_len
        rs.last_sampled_tokens = last_sampled_tokens

    # ------------------------------------------------------------------
    # Quarantine ledger for async recycle safety.
    # ------------------------------------------------------------------
    def note_graph_submitted(self, is_complete, touched_slots: set[int]) -> None:
        """Record an in-flight submitted graph and the slots it may touch.

        Args:
            is_complete: a zero-arg callable returning True once the graph's device execution has
                actually completed (the fence). ``touched_slots`` must CONSERVATIVELY include every
                slot the graph may access.
        """
        self._inflight_graphs.append((is_complete, set(touched_slots)))

    def _slot_has_inflight(self, slot: int) -> bool:
        """Return whether an incomplete graph may still touch a slot.

        Args:
            slot: Stable request slot to inspect.

        Returns:
            ``True`` when an incomplete submitted graph includes the slot.
        """
        return any(
            slot in touched and not is_complete()
            for is_complete, touched in self._inflight_graphs
        )

    def release_or_quarantine_slot(self, slot: int) -> None:
        """Return ``slot`` to the free list, or quarantine it if an in-flight graph still touches it.

        Default-quarantine: a slot freed while a prior producer graph may still write it must NOT be
        reused (a recycle overwrite could land on the stale occupant's in-flight write). Reaped later
        by :meth:`reap_quarantined` once the touching graphs complete.
        """
        rs = self.request_state
        if self._slot_has_inflight(slot):
            if slot in rs.free_indices:
                rs.free_indices.remove(slot)
            self._quarantined_slots.add(slot)
        else:
            self._quarantined_slots.discard(slot)
            if slot not in rs.free_indices:
                rs.free_indices.append(slot)

    def reap_quarantined(self) -> None:
        """Drop completed in-flight graphs, then free any quarantined slot no graph still touches."""
        self._inflight_graphs = [
            (is_complete, touched)
            for is_complete, touched in self._inflight_graphs
            if not is_complete()
        ]
        rs = self.request_state
        # Iterate the set in a canonical order for reproducibility.
        # NOT load-bearing — reap timing is rank-local so freed-slot list order may still differ across
        # ranks; correctness needs only that each rank's quarantine covers its own in-flight graphs.
        for slot in sorted(self._quarantined_slots):
            if not self._slot_has_inflight(slot):
                self._quarantined_slots.discard(slot)
                if slot not in rs.free_indices:
                    rs.free_indices.append(slot)

    # ------------------------------------------------------------------
    # Response-only output formatting.
    # ------------------------------------------------------------------
    def get_output(
        self,
        req_ids: list[str],
        sampled_token_ids: list[list[int]],
        logprobs=None,
        kv_connector_output=None,
    ) -> ModelRunnerOutput:
        """Format this step's sampled tokens into a ``ModelRunnerOutput`` — response only.

        Advances NO device-authoritative state: the token/count/history/last-sampled advance is done
        in the compiled producer epilogue, returned as graph outputs,
        and threaded back via :meth:`apply_committed_state`. This method only packages the response.

        Association is by SUBMITTED row (``req_ids`` in the step's batch order), never the slot's
        current occupant: a recycle between submit and output must not misattribute a token to a
        different request (the cross-request leak). ``req_ids`` and ``sampled_token_ids`` are the rows
        the step ran, so the mapping is positional and independent of the live slot table.
        """
        return ModelRunnerOutput(
            req_ids=list(req_ids),
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=[list(toks) for toks in sampled_token_ids],
            logprobs=logprobs,
            kv_connector_output=kv_connector_output,
        )

    # ------------------------------------------------------------------
    # Per-step input preparation.
    # ------------------------------------------------------------------
    def _prepare_model_input(self, scheduler_output) -> NeuronModelInput:
        """Build fixed-shape operands for one scheduled step.

        Resolve active rows in scheduler order from :class:`NeuronRequestState`
        and derive positions, block rows, slot mappings, gather indices,
        sampling operands, and commit operands. Build all row mappings from one
        active request list. Read only host advisory progress and immutable
        prefill lengths so asynchronous device execution remains unsynchronized.

        Args:
            scheduler_output (SchedulerOutput): Step already applied to request
                state by ``update_states``.

        Returns:
            The flat device tensors and host metadata for the step, with the
            structured-output mask of the step when the scheduler attached a
            grammar bitmask.

        Raises:
            AssertionError: If the scheduled step is empty, inconsistent,
                heterogeneous, over capacity, or otherwise violates the
                supported prefill or decode shape.
        """
        rs = self.request_state

        # 1) Active rows in scheduler order (new first, then cached), one source for every operand.
        active_req_ids = [r.req_id for r in scheduler_output.scheduled_new_reqs] + list(
            scheduler_output.scheduled_cached_reqs.req_ids
        )
        num_active = len(active_req_ids)
        assert scheduler_output.total_num_scheduled_tokens > 0, (
            "V2 _prepare_model_input called with an empty step"
        )
        assert num_active > 0, "no active requests but total_num_scheduled_tokens > 0"
        assert num_active <= self.max_num_reqs, (
            f"num_active {num_active} > max_num_reqs {self.max_num_reqs}"
        )
        # The scheduled-token dict must name exactly the active set (no missing / stray / duplicate ids).
        assert len(set(active_req_ids)) == num_active, (
            f"duplicate id in active order {active_req_ids}"
        )
        assert set(active_req_ids) == set(scheduler_output.num_scheduled_tokens), (
            "num_scheduled_tokens keys do not match the active req ids"
        )

        idx_mapping_np = rs.build_idx_mapping(active_req_ids)
        slots = idx_mapping_np.astype(np.int64)

        # 2) Per-row host vectors in active order (advisory count = window start; no device read).
        num_computed = rs.scheduler_num_computed_tokens[slots].astype(np.int64)
        query_lens = np.array(
            [scheduler_output.num_scheduled_tokens[r] for r in active_req_ids],
            dtype=np.int64,
        )
        prefill_lens_active = rs.prefill_len[slots].astype(np.int64)

        # Classify each row by its padded query width: one token indicates
        # decode, while a larger width indicates prefill.
        req_id_to_padded_token_count = scheduler_output.num_scheduled_tokens_padded
        req_ids_missing_padded_token_count = [
            r for r in active_req_ids if r not in req_id_to_padded_token_count
        ]
        if req_ids_missing_padded_token_count:
            raise RuntimeError(
                "V2 runner requires scheduler_output.num_scheduled_tokens_padded "
                "with an entry for every scheduled request; missing "
                f"{req_ids_missing_padded_token_count!r}."
            )
        padded_token_counts = np.array(
            [req_id_to_padded_token_count[req_id] for req_id in active_req_ids],
            dtype=np.int64,
        )
        # The forced tokens of a jump-forward step (see v2/jump_forward.py).
        # The scheduler adds them to the scheduled and padded counts of their
        # decode rows.
        jf_decode_tokens = getattr(scheduler_output, "_jf_decode_tokens", None) or {}
        forced_tokens = [list(jf_decode_tokens.get(r, ())) for r in active_req_ids]
        num_forced = np.array([len(t) for t in forced_tokens], dtype=np.int64)
        local_jump_forward = bool(num_forced.any())
        if local_jump_forward and not self._jf_width:
            raise RuntimeError(
                "The scheduler attached jump-forward tokens, but this V2 runner "
                "builds no jump-forward graph: max_jump_forward_tokens is 0 or "
                "asynchronous scheduling is on."
            )
        # Standard prefill uses a multi-token bucket. In DI, the first decode
        # invocation processes the final prompt token, so a single-token input
        # is handled by the decode graph.
        spec_width = self._spec_width
        if not spec_width:
            is_prefill = bool((padded_token_counts - num_forced).max() > 1)
        else:
            # Verify rows carry up to K + 1 tokens, so the padded width cannot
            # separate prefill from decode. The host count is exact for prefill
            # rows and an upper bound for decode rows, so it can.
            #
            # A row at the last prompt position (num_computed ==
            # prefill_len - 1) is a bootstrap row: the DI decode bootstrap
            # after a remote KV pull, any other connector or cache hit that
            # leaves one token to compute, or a final one-token prefill chunk.
            # It runs as a verify row with its one token at j = 0. Next to
            # running decodes, vLLM pads it to K + 1 tokens with placeholder
            # drafts, so it carries query_len - 1 drafts. A prefill-only server
            # compiles no verify graph, so there it runs as a prefill row.
            bootstrap_rows = self._spec_bootstrap_rows(
                num_computed, query_lens, prefill_lens_active
            )
            prefill_rows = (num_computed < prefill_lens_active) & ~bootstrap_rows
            is_prefill = bool(prefill_rows.any())
            if is_prefill and not bool(prefill_rows.all()):
                raise RuntimeError(
                    "V2 spec-decode step mixes prefill rows with decode or "
                    "bootstrap rows; prefill must run alone: num_computed "
                    f"{num_computed.tolist()}, query_lens {query_lens.tolist()}, "
                    f"prefill_len {prefill_lens_active.tolist()}"
                )
        jf_width = 0
        if is_prefill:
            assert bool((num_computed < prefill_lens_active).all()), (
                "V2 prefill classified (padded>1) but a row has num_computed >= prefill_len: "
                f"num_computed {num_computed.tolist()}, prefill_len {prefill_lens_active.tolist()}"
            )
            if local_jump_forward:
                raise RuntimeError(
                    "V2 prefill step carries jump-forward tokens; the scheduler "
                    "attaches them to decode steps only."
                )
            if num_active != 1:
                raise RuntimeError(
                    "V2 prefill requires exactly one active request row per "
                    f"scheduler step; got {num_active}"
                )
            assert int(num_computed[0] + query_lens[0]) <= int(
                prefill_lens_active[0]
            ), (
                f"prefill overshoots prefill_len: num_computed {int(num_computed[0])} + query_len "
                f"{int(query_lens[0])} > prefill_len {int(prefill_lens_active[0])}"
            )
            # Sync the token-bucket INPUT across the DP group, then pick
            # locally (see _dp_sync_shape).
            group_tokens, _, _ = self._dp_sync_shape(
                int(scheduler_output.total_num_scheduled_tokens), 0
            )
            token_bucket = self._select_bucket(
                group_tokens,
                self.neuron_config.num_batched_tokens_buckets,
                "total_num_scheduled_tokens",
            )
            row_bucket = 1
            kv_segment_size = self.kv_segment_size
            # V2 adds a resumed request to scheduled_new_reqs. A new prefill row
            # thus starts at a prefix-cache or KV-connector hit.
            self._check_segmented_prefill_start(
                int(num_computed[0]),
                kv_segment_size,
            )
            decode_ctx_bucket = None
        else:
            assert bool((num_computed >= prefill_lens_active - 1).all()), (
                "V2 decode classified (padded==1) but a row is mid-prompt "
                "(num_computed < prefill_len - 1): "
                f"num_computed {num_computed.tolist()}, prefill_len {prefill_lens_active.tolist()}"
            )
            narrow = False
            if not spec_width:
                assert (query_lens == 1 + num_forced).all(), (
                    "V2 decode is 1 token/row plus its jump-forward tokens "
                    f"(non-spec); got query_lens {query_lens.tolist()}, "
                    f"jump-forward tokens {num_forced.tolist()}"
                )
            elif int(num_computed.max()) + spec_width > self._decode_window():
                # The decode attention places the tokens of a row at the end
                # of its window, after the cached prefix, so a verify row at
                # count n needs n + K + 1 window positions. A step with a row
                # closer to max_model_len runs one token per row and drops the
                # scheduled drafts. The host count is exact for synchronous
                # scheduling and an upper bound for asynchronous scheduling.
                narrow = True
            _, group_rows, group_narrow = self._dp_sync_shape(0, num_active, narrow)
            if group_narrow:
                # The row width is part of the verify graph's token
                # dimension, so a DP group runs one token per row when any
                # rank needs it.
                spec_width = 1
                query_lens = np.ones_like(query_lens)
            if local_jump_forward:
                # The platform refuses jump-forward decoding when the graphs
                # span DP ranks, so this rank picks the graph on its own.
                jf_width = self._jf_width
                # The decode attention puts the W tokens of a row at the end
                # of its window, after the cached prefix. The scheduler skips
                # forced tokens on a step with a row this close to
                # max_model_len.
                if int(num_computed.max()) + jf_width > self._decode_window():
                    raise RuntimeError(
                        "V2 jump-forward step has a row whose cached prefix "
                        f"({int(num_computed.max())} tokens) plus the row width "
                        f"({jf_width}) exceeds the decode window "
                        f"({self._decode_window()} tokens)."
                    )
            row_bucket = self._select_bucket(
                group_rows,
                self.num_seqs_buckets,
                "num_active",
            )
            row_width = spec_width or jf_width
            token_bucket = row_bucket * row_width if row_width else row_bucket
            kv_segment_size = 0
            # A row attends its cached prefix and its W tokens, so the context
            # bucket must hold the last of them.
            decode_ctx_bucket = self._select_decode_ctx_bucket(
                int(num_computed.max()) + max(jf_width - 1, 0)
            )
            if self._prompt_embeds is not None:
                # A decode row that consumes its last prompt position (a
                # bootstrap row) reads that token from the token history. The
                # decode graph has no embedding operand, so an embedding at
                # that position cannot be served. The scheduler sends a prompt
                # position to the decode graph only for a KV-transfer or a
                # speculative bootstrap row, and the V2 policy rejects prompt
                # embeddings with both. It pads every other prompt row to a
                # prefill bucket.
                for row in np.nonzero(num_computed < prefill_lens_active)[0]:
                    if self._prompt_embeds.needs_embedding(
                        int(slots[row]), int(num_computed[row])
                    ):
                        raise RuntimeError(
                            "V2 decode step would consume a prompt-embedding "
                            f"position of {active_req_ids[row]!r}; prompt "
                            "embeddings are served by prefill graphs only."
                        )

        model_input = self._assemble_model_input(
            idx_mapping_np=idx_mapping_np,
            num_computed=num_computed,
            query_lens=query_lens,
            prefill_lens_active=prefill_lens_active,
            is_prefill=is_prefill,
            token_bucket=token_bucket,
            row_bucket=row_bucket,
            kv_segment_size=kv_segment_size,
            decode_ctx_bucket=decode_ctx_bucket,
            spec_width=0 if is_prefill else spec_width,
            stage=True,
            prompt_embeds_slot=int(slots[0]) if is_prefill else None,
            active_req_ids=active_req_ids,
            jf_width=jf_width,
            forced_tokens=forced_tokens if jf_width else None,
            lora_row_slots=(
                self._activate_lora_adapters(active_req_ids)
                if self.lora_enabled
                else None
            ),
        )

        # The Neuron scheduler attaches the grammar bitmask only with synchronous
        # scheduling. Split sampling gets it from sample_tokens.
        packed_bitmask = getattr(scheduler_output, "_grammar_bitmask", None)
        if packed_bitmask is None:
            return model_input
        if (
            self._runs_stateless_decode(model_input)
            and self._stateless_exchanges_logit_mask()
        ):
            # The stateless decode graph exchanges the mask across the LM-head DP group
            # when the step dispatches, so keep each peer's shard on the host.
            def shard_mask(vocab_start: int, vocab_width: int) -> np.ndarray:
                return build_logit_mask(
                    packed_bitmask,
                    scheduler_output._structured_output_request_ids,
                    active_req_ids,
                    model_input.padded_sample_rows,
                    vocab_start,
                    vocab_width,
                )

            return dc_replace(
                model_input,
                logit_mask_send=self._stateless_mask_send_buffer(shard_mask),
            )
        vocab_start, vocab_width = self._logit_mask_vocab_shard()
        logit_mask = build_logit_mask(
            packed_bitmask,
            scheduler_output._structured_output_request_ids,
            active_req_ids,
            model_input.padded_sample_rows,
            vocab_start,
            vocab_width,
        )
        return dc_replace(
            model_input, logit_mask=torch.from_numpy(logit_mask).to(self.device)
        )

    def _select_decode_ctx_bucket(self, max_num_computed: int) -> int | None:
        """Pick the decode context-length bucket for one decode step.

        The longest row's first query token sits at position
        ``max_num_computed``. Without speculative decoding the graph attends
        ``max_num_computed + 1`` KV positions. With speculative decoding the
        verify tokens and the draft graph, which reads the same block table,
        use the positions that the speculator reports. Return the smallest
        configured bucket that holds them, or ``max_model_len`` when none does.

        Args:
            max_num_computed: Largest computed-token count among the step's rows.

        Returns:
            The bucket boundary in tokens, or None when bucketing is off.
        """
        buckets = self.neuron_config.decode_context_length_buckets
        if buckets is None:
            return None
        from vllm_neuron.utils.bucket_utils import get_bucket_for_count

        positions = (
            1
            if self._speculator is None
            else self._speculator.decode_window_positions()
        )
        return get_bucket_for_count(
            max_num_computed + positions, list(buckets) + [self.max_model_len]
        )

    def _decode_ctx_num_blocks(self, group: int, ctx_bucket: int | None) -> int | None:
        """Return the kernel block-table width for a full-attention decode group.

        The ``max_model_len`` fallback, and steps without a bucket, keep the
        full request-state table width, so the fallback graph has the same
        shape as a decode graph without bucketing.

        Args:
            group: KV-cache group index.
            ctx_bucket: The step's bucket from :meth:`_select_decode_ctx_bucket`.

        Returns:
            The trimmed width in blocks, or None for the full table width.
        """
        if ctx_bucket is None or ctx_bucket >= self.max_model_len:
            return None
        block_size = self.block_sizes[group]
        return -(-ctx_bucket // block_size)

    def _assemble_model_input(
        self,
        *,
        idx_mapping_np: np.ndarray,
        num_computed: np.ndarray,
        query_lens: np.ndarray,
        prefill_lens_active: np.ndarray,
        is_prefill: bool,
        token_bucket: int,
        row_bucket: int,
        kv_segment_size: int,
        decode_ctx_bucket: int | None = None,
        device: torch.device | None = None,
        spec_width: int = 0,
        stage: bool = False,
        prompt_embeds_slot: int | None = None,
        active_req_ids: list[str] | None = None,
        jf_width: int = 0,
        forced_tokens: Sequence[Sequence[int]] | None = None,
        lora_row_slots: np.ndarray | None = None,
    ) -> NeuronModelInput:
        """Pad host vectors and assemble a fixed-shape model input.

        Share this assembly and upload path between real execution and
        synthetic warmup. Keep slot-keyed operands at the request-state row
        count and size token- and row-oriented operands to the selected graph
        bucket.

        Args:
            idx_mapping_np: Stable slot for each active scheduler row.
            num_computed: Host advisory computed-token count per active row.
            query_lens: Scheduled token count per active row.
            prefill_lens_active: Prefill completion length per active row.
            is_prefill: Whether the graph flavor is prefill.
            token_bucket: Compiled token capacity.
            row_bucket: Compiled row capacity.
            kv_segment_size: Segmented-prefill KV length, or zero.
            decode_ctx_bucket: Decode context-length bucket that sizes the
                full-attention block tables, or None for the full width.
                Ignored for prefill.
            device: Optional tensor destination. Defaults to the runner device.
            spec_width: Tokens per row of a speculative verify step, ``K + 1``
                or ``1``, else zero.
            stage: Whether this input is submitted as a step: write the
                operands into the step's persistent buffers (see
                :meth:`_upload_operand`) instead of fresh tensors.
            prompt_embeds_slot: The slot whose prompt embeddings fill the
                prefill window. ``None`` gives pass-through operands, as a
                synthetic step needs.
            active_req_ids: Request ID of each active row for a real step.
                ``None`` marks a synthetic input: its multimodal operands read
                no request state.
            jf_width: Tokens per row of a jump-forward decode step,
                ``1 + max_jump_forward_tokens``, else zero. Row ``r`` has
                ``query_lens[r] - 1`` forced tokens.
            forced_tokens: The forced tokens of each active row of a real
                jump-forward step. ``None`` feeds the pad token, as a
                synthetic input needs.
            lora_row_slots: LoRA slot of each active row for a real step with
                LoRA enabled. ``None`` gives synthetic warmup slots, or base
                slots when no row is active (a DP dummy).

        Returns:
            The fixed-shape device operands and host metadata.

        Raises:
            AssertionError: If active rows, scored tokens, positions, or
                sampling rows exceed the selected capacities.
        """
        rs = self.request_state
        from vllm.v1.kv_cache_interface import MambaSpec

        from .neuron_recurrent_metadata import (
            resolve_recurrent_metadata,
            upload_recurrent_metadata,
        )

        device = self.device if device is None else device
        if stage:
            self._stage_step += 1
        state_capacity = rs.num_state_rows
        num_active = idx_mapping_np.shape[0]
        slots = idx_mapping_np.astype(np.int64)
        assert num_active <= row_bucket, (
            f"active rows {num_active} exceed selected row bucket {row_bucket}"
        )

        # Graph shapes for this flavor. R = sampled-row count (1 prefill / decode row bucket).
        padded_num_tokens = token_bucket
        padded_num_reqs = row_bucket
        num_sample_rows = row_bucket

        # Flat positions + per-token row index (scheduler order), covering fresh / prefix-cache /
        # chunked windows uniformly.
        positions_flat, req_indices = build_flat_positions(num_computed, query_lens)
        total_scored = positions_flat.shape[0]
        # Token capacity is the flavor's own width (P prefill / B decode) -- NOT P for decode, since a
        # valid config can have B > P (e.g. a small chunked-prefill max_num_batched_tokens with a large
        # max_num_seqs), and a full decode batch has total_scored == B.
        assert total_scored <= padded_num_tokens, (
            f"scored tokens {total_scored} > padded_num_tokens {padded_num_tokens}"
        )
        assert total_scored == 0 or positions_flat.max() < self.max_model_len, (
            f"position >= max_model_len ({self.max_model_len})"
        )

        # Block rows per KV group: raw (zero-padded) feeds the slot mapping; kernel (-1 sentinel) is
        # the attention block table. Both are padded to the flavor's row capacity. Sliding-window
        # groups get window-trimmed kernel rows plus a per-row KV position offset on decode; prefill
        # always uses the full table (KV writes span every scheduled slot and the prefill graph is
        # compiled for the full shape). Full-attention groups on decode are trimmed to the decode
        # context-length bucket when one is set. Slot mappings are per group: each group owns its
        # block table, so KV writes must resolve slots through their own group's (untrimmed) rows.
        block_tables = []
        recurrent_metadata: list[dict[str, torch.Tensor] | None] = []
        swa_kv_pos_offsets: list[torch.Tensor | None] = []
        slot_mappings_flat: list[np.ndarray] = []
        raw_block_rows: list[np.ndarray] = []
        host = torch.device("cpu")
        groups = getattr(self._kv_cache_config, "kv_cache_groups", ())
        speculative_config = getattr(self.vllm_config, "speculative_config", None)
        drop_eagle_block = bool(
            speculative_config is not None
            and getattr(speculative_config, "use_eagle_block_drop", lambda: False)()
        )
        for g in range(len(self.block_sizes)):
            spec = groups[g].kv_cache_spec if groups else None
            is_recurrent = isinstance(spec, MambaSpec)
            swa_widths = (
                self._swa_num_blocks_jf[g] if jf_width else self._swa_num_blocks[g]
            )
            if swa_widths is not None and not is_prefill:
                window_start = None
                if spec_width:
                    # A speculative step puts its tokens at the end of the
                    # trimmed window, and the device count can be up to K
                    # below this host count. Start the rows at the first
                    # position that the lowest device count still attends.
                    window_start = np.maximum(
                        num_computed
                        - self._num_spec_tokens
                        - self._group_sliding_windows[g]
                        + 1,
                        0,
                    )
                elif jf_width:
                    # A jump-forward step also puts W tokens at the end of the
                    # trimmed window. Its tables are sized like a verify step
                    # with W - 1 drafts, so start the rows the same way.
                    window_start = np.maximum(
                        num_computed
                        - (jf_width - 1)
                        - self._group_sliding_windows[g]
                        + 1,
                        0,
                    )
                rows_host, offsets_host = build_swa_kernel_block_rows(
                    rs,
                    g,
                    idx_mapping_np,
                    padded_num_reqs,
                    num_computed_np=num_computed,
                    num_swa_blocks=swa_widths[padded_num_reqs],
                    block_size=self.block_sizes[g],
                    output_device=host,
                    window_start_np=window_start,
                )
                offsets = self._upload_operand(
                    ("swa_kv_pos_offset", g), offsets_host.numpy(), device, stage
                )
            else:
                rows_host = build_kernel_block_rows(
                    rs,
                    g,
                    idx_mapping_np,
                    padded_num_reqs,
                    width=(
                        None
                        if is_prefill
                        else self._decode_ctx_num_blocks(g, decode_ctx_bucket)
                    ),
                    output_device=host,
                )
                offsets = None
            rows = self._upload_operand(
                ("block_table", g), rows_host.numpy(), device, stage
            )
            block_tables.append(rows)
            swa_kv_pos_offsets.append(offsets)
            raw_g = gather_block_rows_raw(rs, g, idx_mapping_np, padded_num_reqs)
            raw_block_rows.append(raw_g)
            if is_recurrent:
                computed_rows = np.zeros(padded_num_reqs, dtype=np.int64)
                scheduled_rows = np.zeros(padded_num_reqs, dtype=np.int64)
                computed_rows[:num_active] = num_computed
                scheduled_rows[:num_active] = query_lens
                hash_block_size = getattr(
                    self._kv_cache_config, "hash_block_size", None
                )
                cache_hit_alignment_tokens = getattr(
                    self._kv_cache_config,
                    "cache_hit_alignment_tokens",
                    None,
                )
                if spec.mamba_cache_mode == "align" and (
                    hash_block_size is None or cache_hit_alignment_tokens is None
                ):
                    raise RuntimeError(
                        "The aligned recurrent cache has no prefix-cache "
                        "geometry. Initialize both hash_block_size and "
                        "cache_hit_alignment_tokens."
                    )
                host_metadata = resolve_recurrent_metadata(
                    block_rows=raw_g,
                    spec=spec,
                    num_computed_tokens=computed_rows,
                    num_scheduled_tokens=scheduled_rows,
                    num_active=num_active,
                    is_prefill=is_prefill,
                    hash_block_size=hash_block_size or spec.block_size,
                    cache_hit_alignment_tokens=(
                        cache_hit_alignment_tokens or spec.block_size
                    ),
                    validate_pages=bool(rs.num_reqs),
                    num_running_checkpoints=spec_width or 1,
                    drop_eagle_block=drop_eagle_block,
                    speculative_width=spec_width,
                )
                recurrent_metadata.append(
                    upload_recurrent_metadata(
                        host_metadata,
                        lambda name, value: self._upload_operand(
                            (name, g), value, device, stage
                        ),
                    )
                )
                recurrent_metadata[-1]["raw_block_table_tensor"] = self._upload_operand(
                    ("recurrent_raw_block_table", g), raw_g, device, stage
                )
                slot_mappings_flat.append(np.zeros(total_scored, dtype=np.int64))
            else:
                recurrent_metadata.append(None)
                slot_mappings_flat.append(
                    build_slot_mapping(
                        raw_g,
                        positions_flat,
                        req_indices,
                        self.block_sizes[g],
                        cp_world_size=self._dcp_size,
                        cp_rank=self._cp_rank(),
                    )
                )

        # Pad positions + slot mapping to the fixed token width (pad positions 0, pad slot NULL_BLOCK_ID).
        positions = np.zeros(padded_num_tokens, dtype=np.int32)
        positions[:total_scored] = positions_flat
        slot_mappings: list[np.ndarray] = []
        for flat in slot_mappings_flat:
            padded = np.full(padded_num_tokens, NULL_BLOCK_ID, dtype=np.int64)
            padded[:total_scored] = flat
            slot_mappings.append(padded)
        slot_mapping = slot_mappings[self._primary_attention_group()]

        spec_num_draft_np = None
        spec_raw_rows = None
        num_extra_np = None
        row_width = spec_width or jf_width
        if row_width:
            # Verify layout: row r owns tokens r * W + j. A verify graph
            # computes the positions and slots from the device counts. These
            # host values come from the advisory counts. They are placeholders
            # of the same shape, and equal the device values under sync
            # scheduling. A jump-forward step runs under sync scheduling and
            # uses these host values as they are, with the forced tokens of
            # a row in place of the drafts. Recurrent groups have no KV slots.
            num_extra = row_width - 1
            num_extra_np = np.zeros(row_bucket, dtype=np.int32)
            num_extra_np[:num_active] = np.clip(query_lens - 1, 0, num_extra)
            primary_group = self._primary_attention_group()
            group_raw_rows = tuple(
                None
                if groups and isinstance(groups[group].kv_cache_spec, MambaSpec)
                else raw_block_rows[group]
                for group in range(len(self.block_sizes))
            )
            primary_raw_rows = group_raw_rows[primary_group]
            if primary_raw_rows is None:
                raise RuntimeError(
                    f"The primary attention group {primary_group} has no block rows."
                )
            counts_by_slot = np.zeros(state_capacity, dtype=np.int32)
            counts_by_slot[slots] = num_computed
            host_row_to_slot = np.zeros(row_bucket, dtype=np.int64)
            host_row_to_slot[:num_active] = slots
            host_valid = np.zeros(row_bucket, dtype=bool)
            host_valid[:num_active] = True
            host_positions, host_slots, host_token_valid = (
                verify_positions_and_slot_mapping(
                    num_computed_tokens=torch.from_numpy(counts_by_slot),
                    row_to_slot=torch.from_numpy(host_row_to_slot),
                    num_draft=torch.from_numpy(num_extra_np),
                    input_valid_mask=torch.from_numpy(host_valid),
                    block_rows=torch.from_numpy(primary_raw_rows),
                    block_size=self.block_sizes[primary_group],
                    num_spec_tokens=num_extra,
                )
            )
            positions = host_positions.numpy()
            if spec_width:
                slot_mappings[primary_group] = host_slots.numpy()
                for group, rows in enumerate(group_raw_rows):
                    if rows is None or group == primary_group:
                        continue
                    _, group_slots, _ = verify_positions_and_slot_mapping(
                        num_computed_tokens=torch.from_numpy(counts_by_slot),
                        row_to_slot=torch.from_numpy(host_row_to_slot),
                        num_draft=torch.from_numpy(num_extra_np),
                        input_valid_mask=torch.from_numpy(host_valid),
                        block_rows=torch.from_numpy(rows),
                        block_size=self.block_sizes[group],
                        num_spec_tokens=num_extra,
                    )
                    slot_mappings[group] = group_slots.numpy()
                spec_num_draft_np = num_extra_np
                spec_raw_rows = group_raw_rows
            else:
                # A jump-forward step writes the KV of its real tokens through
                # the slot mapping of plain decode, which also places the
                # tokens of a decode-context-parallel rank. Its pad tokens
                # write the null block.
                token_valid = host_token_valid.numpy()
                token_rows = np.repeat(
                    np.arange(row_bucket, dtype=np.int64), row_width
                )[token_valid]
                valid_positions = positions[token_valid].astype(np.int64)
                slot_mappings = []
                for g, raw_g in enumerate(group_raw_rows):
                    padded = np.full(padded_num_tokens, NULL_BLOCK_ID, dtype=np.int64)
                    if raw_g is not None:
                        padded[token_valid] = build_slot_mapping(
                            raw_g,
                            valid_positions,
                            token_rows,
                            self.block_sizes[g],
                            cp_world_size=self._dcp_size,
                            cp_rank=self._cp_rank(),
                        )
                    slot_mappings.append(padded)
            slot_mapping = slot_mappings[primary_group]

        jf_tokens_np = None
        if jf_width:
            # The forced tokens of each row, padded with the pad token. A
            # synthetic input feeds the pad token at every forced slot.
            jf_tokens_np = np.full(
                (row_bucket, jf_width - 1), PAD_TOKEN, dtype=np.int32
            )
            if forced_tokens is not None:
                assert len(forced_tokens) == num_active, (
                    f"{len(forced_tokens)} forced-token lists for {num_active} rows"
                )
                for row, tokens in enumerate(forced_tokens):
                    assert len(tokens) == int(num_extra_np[row]), (
                        f"row {row} has {len(tokens)} forced tokens but "
                        f"{int(query_lens[row])} scheduled tokens"
                    )
                    if tokens:
                        jf_tokens_np[row, : len(tokens)] = tokens

        # row_to_slot [R] (common): the sampling_params row-select on both flavors, the decode store
        # gather, and the in-graph state update. Pad rows carry the never-allocated sink slot, so the
        # graph's state writes for them land only in the sink row; input_valid_mask masks their inputs.
        row_to_slot = np.full(num_sample_rows, rs.sink_slot, dtype=np.int64)
        row_to_slot[:num_active] = slots[:num_active]

        # input_valid_mask marks real tokens (prefill, [P]) / real rows (decode, [B]).
        if is_prefill:
            linear_idx, input_valid_mask_np = build_prefill_linear_idx(
                idx_mapping_np,
                num_computed,
                query_lens,
                self.max_model_len,
                token_bucket,
            )
        else:
            linear_idx = None
            input_valid_mask_np = np.zeros(row_bucket, dtype=bool)
            input_valid_mask_np[:num_active] = True

        # sampling_positions [R] (row -> FLAT hidden-token row): decode is row-aligned arange(B);
        # prefill (R=1) is the single request's last scored token in the flat [P] layout.
        sampling_positions = np.zeros(num_sample_rows, dtype=np.int64)
        if is_prefill:
            sampling_positions[0] = max(total_scored - 1, 0)
        elif spec_width:
            # A verify step samples at every token of every row.
            sampling_positions = np.arange(padded_num_tokens, dtype=np.int64)
        elif jf_width:
            # A jump-forward step samples once per row, at its last real token.
            sampling_positions[:] = np.arange(row_bucket, dtype=np.int64) * jf_width
            sampling_positions += num_extra_np
        else:
            sampling_positions[:] = np.arange(row_bucket, dtype=np.int64)

        # A non-final chunked-prefill row advances its count but discards its
        # sampled token; decode padding rows do not produce output.
        if is_prefill:
            final_chunk = num_active == 1 and (
                int(num_computed[0] + query_lens[0]) >= int(prefill_lens_active[0])
            )
            valid_rows = (final_chunk,)
        else:
            valid_rows = (True,) * num_active + (False,) * (
                num_sample_rows - num_active
            )

        # Commit operands [num_state_rows] (slot-keyed, the INVERSE of row_to_slot): route each active slot to
        # its output row + carry its query length; idle slots and the sink are -1 / 0. prefill_len is the
        # whole-state host array uploaded as a fixed state-capacity operand (no device prefill_len state).
        slot_active_row = np.full(state_capacity, -1, dtype=np.int32)
        query_len_by_slot = np.zeros(state_capacity, dtype=np.int32)
        for row in range(num_active):
            slot = int(slots[row])
            slot_active_row[slot] = row
            query_len_by_slot[slot] = int(query_lens[row])
        prefill_len_operand = rs.prefill_len.astype(np.int32)  # [num_state_rows]

        sample_position_ids = tuple(
            int(positions[position]) for position in sampling_positions
        )

        # Segmented (chunked) prefill operands: the cached prefix length for the single active prefill row
        # + the resolved singleton segment size. Decode, non-segmented prefill, and zero-active-row DP
        # dummies pass 0.
        cached_seq_len = (
            int(num_computed[0])
            if (is_prefill and kv_segment_size and num_active)
            else 0
        )
        # The DCP prefill kernel reads cached_seq_len // dcp_size local prior
        # tokens on every rank, which is this rank's share only when the cached
        # prefix covers whole virtual blocks. The scheduler's DCP-aligned buckets
        # and the dcp * block_size prefix-cache granularity keep it aligned.
        if is_prefill and self._dcp_size > 1:
            ownership_stride = self._dcp_size * self.block_sizes[0]
            if cached_seq_len % ownership_stride != 0:
                raise ValueError(
                    "DCP prefill requires cached_seq_len to be divisible by "
                    "decode_context_parallel_size * block_size "
                    f"({self._dcp_size} * {self.block_sizes[0]} = "
                    f"{ownership_stride}); got {cached_seq_len}."
                )
        # APC-without-segmentation guard: a prefix-cache hit (num_computed>0) on SINGLE-SHOT prefill
        # (kv_segment_size==0) would run flash_attention, which cannot attend the cached prefix -> wrong
        # output. On Neuron, prefix caching requires segmented prefill. Fail loud rather than silently
        # dropping the prefix. (Decode reads num_computed>0 legitimately -- this guards prefill only.)
        if (
            is_prefill
            and not kv_segment_size
            and num_active
            and int(num_computed.max()) > 0
        ):
            raise RuntimeError(
                "V2 runner invariant violated: received prefill with "
                "num_computed>0 but no KV segment size. Startup validation "
                "requires segmented prefill when prefix caching is enabled, "
                "and the scheduler must not chunk single-shot prefill."
            )

        def _to_dev(arr, *key):
            return self._upload_operand(key, arr, device, stage)

        inputs_embeds = is_token_ids = None
        if self._prompt_embeds is not None and is_prefill:
            inputs_embeds, is_token_ids = self._prompt_embeds.prefill_operands(
                prompt_embeds_slot, positions_flat, token_bucket, device
            )
        rotary_position_ids = None
        encoder_operands: tuple = (None, None)
        if self._rope_state is not None or self._encoder_runner is not None:
            row_req_ids = (
                list(active_req_ids)
                if active_req_ids is not None
                else [None] * num_active
            )
            if self._rope_state is not None:
                rotary_position_ids = _to_dev(
                    self._rope_state.prepare_positions(
                        positions_flat, req_indices, row_req_ids, padded_num_tokens
                    ),
                    "rotary_position_ids",
                )
            if is_prefill and self._encoder_runner is not None:
                # One graph signature for every prefill bucket: a window
                # without multimodal tokens still passes the operands, with
                # every row at the sentinel.
                if num_active:
                    encoder_operands = self._encoder_runner.prefill_operands(
                        row_req_ids[0],
                        int(num_computed[0]),
                        int(query_lens[0]),
                        padded_num_tokens,
                        device,
                    )
                else:
                    encoder_operands = self._encoder_runner.synthetic_prefill_operands(
                        padded_num_tokens, device
                    )

        adapter_ids = None
        if self.lora_enabled:
            if lora_row_slots is None and num_active == 0:
                lora_row_slots = np.zeros(0, dtype=np.int64)
            adapter_ids = _to_dev(
                build_lora_adapter_ids(
                    lora_row_slots, req_indices, padded_num_tokens, is_prefill
                ),
                "adapter_ids",
            )

        return NeuronModelInput(
            positions=_to_dev(positions, "positions"),
            block_tables=block_tables,
            slot_mapping=_to_dev(slot_mapping, "slot_mapping"),
            sampling_positions=_to_dev(sampling_positions, "sampling_positions"),
            row_to_slot=_to_dev(row_to_slot, "row_to_slot"),
            input_valid_mask=_to_dev(input_valid_mask_np, "input_valid_mask"),
            slot_active_row=_to_dev(slot_active_row, "slot_active_row"),
            query_len_by_slot=_to_dev(query_len_by_slot, "query_len_by_slot"),
            prefill_len=_to_dev(prefill_len_operand, "prefill_len"),
            idx_mapping_np=idx_mapping_np,
            sample_position_ids=sample_position_ids,
            is_prefill=is_prefill,
            num_active=num_active,
            padded_num_tokens=padded_num_tokens,
            padded_num_reqs=padded_num_reqs,
            padded_sample_rows=num_sample_rows,
            valid_rows=valid_rows,
            cached_seq_len=cached_seq_len,
            kv_segment_size=kv_segment_size,
            linear_idx=(
                _to_dev(linear_idx, "linear_idx") if linear_idx is not None else None
            ),
            slot_mappings=tuple(
                _to_dev(m, "slot_mappings", i) for i, m in enumerate(slot_mappings)
            ),
            swa_kv_pos_offsets=tuple(swa_kv_pos_offsets),
            spec_num_draft=(
                _to_dev(spec_num_draft_np, "spec_num_draft")
                if spec_num_draft_np is not None
                else None
            ),
            spec_block_rows_raw=(
                tuple(
                    _to_dev(rows, "spec_block_rows_raw", group)
                    if rows is not None
                    else None
                    for group, rows in enumerate(spec_raw_rows)
                )
                if spec_raw_rows is not None
                else None
            ),
            spec_width=spec_width,
            jf_width=jf_width,
            jump_forward_tokens=(
                _to_dev(jf_tokens_np, "jump_forward_tokens")
                if jf_tokens_np is not None
                else None
            ),
            jump_forward_num_tokens=(
                _to_dev(num_extra_np, "jump_forward_num_tokens")
                if jf_tokens_np is not None
                else None
            ),
            jump_forward_widths=(
                tuple(int(n) for n in num_extra_np[:num_active])
                if jf_tokens_np is not None
                else ()
            ),
            logit_mask=(
                self._noop_logit_mask(num_sample_rows, device)
                if self._enable_structured_outputs and not self._split_sampling
                else None
            ),
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            rotary_position_ids=rotary_position_ids,
            encoder_embedding_buffer=encoder_operands[0],
            encoder_slot_mapping=encoder_operands[1],
            adapter_ids=adapter_ids,
            recurrent_metadata=(
                tuple(recurrent_metadata)
                if any(value is not None for value in recurrent_metadata)
                else None
            ),
        )

    def _activate_lora_adapters(self, active_req_ids: Sequence[str]) -> np.ndarray:
        """Make the adapters of one step resident and return the slot of each row.

        Load each adapter of the step into a slot on first use. The manager
        evicts the least recently used adapter when no slot is free. It never
        evicts an adapter of a live request, also when the request is not in
        this step (a decode that a prefill step does not schedule). Before it
        overwrites a slot, the manager waits for the device, so a graph in
        flight never reads a slot that changes.

        Args:
            active_req_ids: Request ID of each active row, in row order.

        Returns:
            A ``[num_active]`` int64 array with the LoRA slot of each row. A
            row without an adapter gets slot 0. Without a slot manager (CPU
            compilation) every row gets slot 0.
        """
        manager = self.lora_manager
        if manager is None:
            return np.zeros(len(active_req_ids), dtype=np.int64)
        step_requests = [self._lora_requests.get(r) for r in active_req_ids]
        protected_ids = {r.lora_int_id for r in self._lora_requests.values()}
        manager.set_active_adapters(
            [r for r in step_requests if r is not None],
            protected_ids=protected_ids,
        )
        return np.array(
            [
                manager.get_slot_for_id(r.lora_int_id) if r is not None else 0
                for r in step_requests
            ],
            dtype=np.int64,
        )

    def _upload_operand(
        self, key: tuple, host: np.ndarray, device: torch.device, stage: bool
    ) -> torch.Tensor:
        """Return a device tensor holding one step operand.

        The runtime caches the DMA rings of a graph's inputs and outputs by
        their device addresses and rebuilds them on the submit path when a
        call brings an address combination it has not cached. A fresh tensor
        per operand and step gives a new combination after every batch
        change. A staged operand is written into one of ``_stage_depth``
        persistent buffers per (name, dtype, shape), the same buffer index
        for every operand of a step, so each graph sees at most
        ``_stage_depth`` input address combinations.

        A buffer is written in place. That write is a synchronous host write,
        not ordered with the device queue, so a buffer is reused only
        ``_stage_depth`` steps after the step that last used it. The engine
        keeps at most ``max(VLLM_NEURON_BATCH_QUEUE_DEPTH, 2)`` steps
        outstanding and reads a step's output back before scheduling the
        step that many places later, and each TP graph waits on collectives
        that every rank joins, so by then every rank has finished the
        earlier graph. A buffer that already holds the value is not
        rewritten. The graph only reads these operands, so the host copy
        stays equal to the buffer. ``key`` names the operand (and KV group)
        so two operands never share one tensor, which torch.compile would see
        as aliased inputs.

        Args:
            key: Operand name, plus the KV group or index for per-group operands.
            host: Host value of the operand for this step.
            device: Destination device.
            stage: Stage the operand. Warmup and synthetic inputs upload a
                fresh tensor.

        Returns:
            A device tensor holding ``host``.
        """
        host = np.ascontiguousarray(host)
        if not stage or device != self.device:
            return torch.from_numpy(host).to(device)
        pool_key = (*key, host.dtype.str, host.shape)
        buffers = self._staged_operands.get(pool_key)
        if buffers is None:
            buffers = self._staged_operands[pool_key] = [None] * self._stage_depth
        index = self._stage_step % self._stage_depth
        entry = buffers[index]
        if entry is None:
            tensor = torch.from_numpy(host).to(device)
            buffers[index] = (host.copy(), tensor)
            return tensor
        last, tensor = entry
        if not np.array_equal(last, host):
            tensor.copy_(torch.from_numpy(host))
            last[...] = host
        return tensor

    # ------------------------------------------------------------------
    # Synthetic input builders used by warmup.
    # ------------------------------------------------------------------
    def _build_prefill_synthetic_inputs(
        self,
        bucket_size: int | None = None,
        kv_segment_size: int | None = None,
        device: torch.device | None = None,
    ) -> NeuronModelInput:
        """Build a synthetic input for one prefill graph shape.

        Fill the selected token bucket with one request in slot zero. Use the
        same assembly path as real execution so warmup matches serving shapes
        and dtypes.

        Args:
            bucket_size: Optional configured prefill token capacity.
            kv_segment_size: Optional configured KV segment size.
            device: Optional tensor destination. Defaults to the runner device.

        Returns:
            Synthetic fixed-shape prefill input.
        """
        if bucket_size is None:
            bucket_size = self.prefill_token_capacity
        if kv_segment_size is None:
            kv_segment_size = self.kv_segment_size
        idx_mapping_np = np.zeros(1, dtype=np.int32)
        num_computed = np.zeros(1, dtype=np.int64)
        query_lens = np.array([bucket_size], dtype=np.int64)
        # prefill_len long enough that the synthetic chunk is "final" (shape is what matters, not value).
        prefill_lens_active = np.array([bucket_size], dtype=np.int64)
        return self._assemble_model_input(
            idx_mapping_np=idx_mapping_np,
            num_computed=num_computed,
            query_lens=query_lens,
            prefill_lens_active=prefill_lens_active,
            is_prefill=True,
            token_bucket=bucket_size,
            row_bucket=1,
            kv_segment_size=kv_segment_size,
            device=device,
        )

    def _build_decode_synthetic_inputs(
        self,
        batch_size: int | None = None,
        ctx_bucket: int | None = None,
        device: torch.device | None = None,
        spec_width: int | None = None,
        jf_width: int = 0,
    ) -> NeuronModelInput:
        """Build a synthetic input for one configured decode graph shape.

        Warmup runs this through the compiled forward to fix the decode NEFF
        shape. Fill every selected bucket row over matching synthetic slots.

        Args:
            batch_size: Optional configured decode row capacity.
            ctx_bucket: Decode context-length bucket of the graph. Used only
                when decode context-length buckets are configured; the worker
                passes ``max_model_len`` otherwise.
            device: Optional tensor destination. Defaults to the runner device.
            spec_width: Tokens per verify row. Defaults to ``K + 1`` with
                speculative decoding.
            jf_width: Tokens per row of the jump-forward graph, or zero for
                the plain decode graph.

        Returns:
            Synthetic fixed-shape decode input.
        """
        if batch_size is None:
            batch_size = self.decode_row_capacity
        if spec_width is None:
            spec_width = self._spec_width
        if self.neuron_config.decode_context_length_buckets is None:
            ctx_bucket = None
        idx_mapping_np = np.arange(batch_size, dtype=np.int32)
        num_computed = np.zeros(batch_size, dtype=np.int64)
        # With speculative decoding the verify graph (K drafts per row)
        # replaces the plain decode graph of every decode row bucket.
        row_width = spec_width or jf_width
        query_lens = np.full(batch_size, max(row_width, 1), dtype=np.int64)
        # decode requires num_computed >= prefill_len; make prefill_len 0 so every row reads as decode.
        prefill_lens_active = np.zeros(batch_size, dtype=np.int64)
        # The synthetic slots hold no blocks. Without their own block rows,
        # every row resolves its KV writes to the null block and all rows
        # write the same cache slots in one step, which a real step never
        # does. Later draft passes then attend those slots.
        num_kv_blocks = (
            self._kv_cache_config.num_blocks
            if self._kv_cache_config is not None
            else None
        )
        with self.request_state.synthetic_block_rows(idx_mapping_np, num_kv_blocks):
            return self._assemble_model_input(
                idx_mapping_np=idx_mapping_np,
                num_computed=num_computed,
                query_lens=query_lens,
                prefill_lens_active=prefill_lens_active,
                is_prefill=False,
                token_bucket=batch_size * row_width if row_width else batch_size,
                row_bucket=batch_size,
                kv_segment_size=0,
                decode_ctx_bucket=ctx_bucket,
                device=device,
                spec_width=spec_width,
                jf_width=jf_width,
            )

    def _decode_graph_inputs(
        self,
        batch_size: int,
        ctx_bucket: int | None = None,
        device: torch.device | None = None,
    ) -> list[NeuronModelInput]:
        """Return a synthetic input for each decode graph of one row bucket.

        Speculative decoding has two decode graphs per row bucket: the verify
        graph with ``K + 1`` tokens per row, and a one-token graph for steps
        with a row near max_model_len (see :meth:`_prepare_model_input`).
        Jump-forward decoding adds the jump-forward graph to the plain decode
        graph.

        Args:
            batch_size: Configured decode row capacity.
            ctx_bucket: Decode context-length bucket of the graphs, or None.
            device: Optional tensor destination. Defaults to the runner device.

        Returns:
            One synthetic input per decode graph.
        """
        widths = (self._spec_width, 1) if self._spec_width else (0,)
        inputs = [
            self._build_decode_synthetic_inputs(
                batch_size, ctx_bucket=ctx_bucket, device=device, spec_width=width
            )
            for width in widths
        ]
        if self._jf_width:
            inputs.append(
                self._build_decode_synthetic_inputs(
                    batch_size,
                    ctx_bucket=ctx_bucket,
                    device=device,
                    spec_width=0,
                    jf_width=self._jf_width,
                )
            )
        return inputs

    # ------------------------------------------------------------------
    # scheduler-driven lifecycle (upstream _update_states semantics, no condense())
    # ------------------------------------------------------------------
    def update_states(self, scheduler_output) -> None:
        """Apply one scheduler step to the request state.

        Follow upstream order: free finished and preempted slots, add newly
        scheduled requests, then update running requests. Admission copies one
        state row. Other updates change host metadata and block tables. Model
        execution and output commit happen later.
        """
        rs = self.request_state

        if self._pooling_runner is not None:
            # Late-interaction pooling releases its per-request state here.
            self._pooling_runner.on_requests_finished(scheduler_output.finished_req_ids)

        # 1) Free finished slots through the quarantine ledger, withholding
        #    slots from reuse while a producer graph is in flight.
        #    Iterate SORTED (finished_req_ids is an unordered set[str]) purely for a canonical, reproducible
        #    processing order. This is NOT load-bearing for rank correctness: deterministic slot SELECTION
        #    (min() in add_request) makes allocation depend only on the free-set MEMBERSHIP, not on
        #    free_indices list order — and rank-local reap timing can legitimately leave different list
        #    orders across ranks. The free SET can differ too: a decode-graph admission does not join, and
        #    each rank reaps on its own completion fences (the output rank's async thread sets them early),
        #    so ranks can pick different slots for one request. That is safe: slot-keyed state is private
        #    to the rank and every graph reaches it through row_to_slot, so every rank computes the same rows.
        for req_id in sorted(scheduler_output.finished_req_ids):
            self._remove_and_quarantine(req_id)
            if self._mm_cache is not None:
                self._mm_cache.remove_request(req_id)
            if self._rope_state is not None:
                self._rope_state.remove_request(req_id)

        # 2) Free preempted slots (the set may be None when nothing was preempted) -- same routing, sorted.
        #    A preempted request keeps its multimodal state: it comes back as a new request.
        for req_id in sorted(scheduler_output.preempted_req_ids or ()):
            self._remove_and_quarantine(req_id)

        # Free the encoder cache entries that the scheduler evicted. An
        # in-flight graph that still reads a freed block is ordered before any
        # later encoder write to that block on the device queue.
        if self._mm_cache is not None:
            self._mm_cache.free_encoder_cache(
                getattr(scheduler_output, "free_encoder_mm_hashes", None)
            )

        # Add newly scheduled requests with their token counts after padding.
        req_id_to_padded_token_count = getattr(
            scheduler_output, "num_scheduled_tokens_padded", None
        )
        for new_req in scheduler_output.scheduled_new_reqs:
            if (
                not isinstance(req_id_to_padded_token_count, dict)
                or new_req.req_id not in req_id_to_padded_token_count
            ):
                raise RuntimeError(
                    "V2 runner requires scheduler_output.num_scheduled_tokens_padded with an entry "
                    f"for every scheduled new request; missing {new_req.req_id!r}"
                )
            self._add_new_request(new_req)

        # 4) Update running requests (advisory count + appended blocks). Under the V2 scheduler,
        #    resumed requests are folded into scheduled_new_reqs with full history and the cached
        #    resumed set is cleared, so a nonempty cached resumed_req_ids is a contract violation.
        #    CachedRequestData's fields are always lists (required dataclass fields), so read them
        #    directly — a `getattr(..., []) or []` would mask a malformed None as an empty step.
        cached = scheduler_output.scheduled_cached_reqs
        assert not cached.resumed_req_ids, (
            f"V2 runner expects cached resumed_req_ids empty (resumed reqs are re-added as new); "
            f"got {cached.resumed_req_ids}"
        )
        req_ids = cached.req_ids
        num_computed = cached.num_computed_tokens
        new_block_ids = cached.new_block_ids
        # The scheduler emits one entry per cached req; mismatched lengths mean a malformed step.
        assert len(num_computed) == len(req_ids), (
            f"cached num_computed_tokens length {len(num_computed)} != req_ids {len(req_ids)}"
        )
        assert len(new_block_ids) == len(req_ids), (
            f"cached new_block_ids length {len(new_block_ids)} != req_ids {len(req_ids)}"
        )
        for i, req_id in enumerate(req_ids):
            rs.update_cached_request(
                req_id,
                scheduler_num_computed_tokens=num_computed[i],
                new_block_ids=new_block_ids[i],
            )

    def _apply_and_capture_parked_producers(self, scheduler_output) -> None:
        """Free the slots of producers the scheduler parked LAST step, then capture this step's.

        The send-lane parks a fully-dispatched producer without emitting it in
        ``finished_req_ids``, so a slot-stable table needs this signal to free the row.
        The release is deferred one step because schedule(N) both dispatches the
        producer's final prefill chunk and parks it: the row must survive step N's own
        input assembly. Routing through ``_remove_and_quarantine`` keeps it safe while
        that graph is in flight; the later real finish is a tolerated no-op removal.
        """
        for req_id in sorted(self._pending_parked_producer_req_ids):
            self._remove_and_quarantine(req_id)
        parked = getattr(scheduler_output, "parked_producer_req_ids", None)
        self._pending_parked_producer_req_ids = list(parked) if parked else []

    def _kv_cache_page_copy_bucket_sizes(self) -> tuple[int, ...]:
        """Return power-of-two cache mutation buckets for this allocation."""
        num_blocks = self._kv_cache_config.num_blocks
        largest = min(max(1, num_blocks - 1), _KV_CACHE_COPY_MAX_BUCKET)
        buckets = []
        size = 1
        while size < largest:
            buckets.append(size)
            size *= 2
        buckets.append(size)
        return tuple(buckets)

    def needs_kv_cache_page_copy(self) -> bool:
        """Return whether the scheduler can request a cache page mutation.

        A cache needs page mutations to zero a carrier that two dtypes share,
        to copy aligned recurrent state, or for a partial prefix hit. The
        stacked layout does not apply page copies.

        Returns:
            True when warmup must compile the page-copy graphs.

        Example:
            >>> runner.needs_kv_cache_page_copy()
            False
        """
        from vllm.v1.kv_cache_interface import MambaSpec, iter_layer_specs

        config = self._kv_cache_config
        if config is None or getattr(
            getattr(self, "model", None), "use_stacked_kv_cache", False
        ):
            return False
        specs = tuple(
            spec
            for group in config.kv_cache_groups
            for spec in iter_layer_specs(group.kv_cache_spec)
        )
        if getattr(config, "needs_kv_cache_zeroing", False) and (
            self._kv_cache_zero_storages
        ):
            return True
        if any(
            isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align"
            for spec in specs
        ):
            return True
        alignment = getattr(config, "cache_hit_alignment_tokens", None)
        if alignment is None:
            return False
        return any(
            getattr(spec, "prefix_cacheable", False)
            and getattr(spec, "block_size", alignment) > alignment
            for spec in specs
        )

    def _cached_kv_cache_page_copy_layouts(
        self,
    ) -> list[tuple[torch.Tensor, int, tuple[tuple[int, int], ...]]]:
        """Return the page-copy carriers of the published cache.

        The carriers do not change after initialize_kv_cache(), so build and
        check them once, not at every step that mutates the cache.
        """
        layouts = getattr(self, "_kv_cache_page_copy_layout_cache", None)
        if layouts is None:
            layouts = self._kv_cache_page_copy_layouts()
            self._kv_cache_page_copy_layout_cache = layouts
        return layouts

    def _kv_cache_page_copy_layouts(
        self,
    ) -> list[tuple[torch.Tensor, int, tuple[tuple[int, int], ...]]]:
        """Return each cache carrier and its disjoint layer byte spans."""
        from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

        from vllm_neuron.model.kv_cache import (
            mamba_state_carrier_dtype,
            prepare_mamba_state_cache,
        )

        from .neuron_cache_page_copy import (
            attention_cache_carrier,
            cache_storage_key,
        )

        if self._kv_cache_config is None:
            raise RuntimeError(
                "The cache is not initialized. Call initialize_kv_cache() first."
            )
        num_blocks = self._kv_cache_config.num_blocks
        carriers: dict[
            tuple[torch.device, int, int, int],
            tuple[torch.Tensor, int, set[tuple[int, int]]],
        ] = {}
        raw_by_layer = self._kv_cache_raw_tensors
        for group in self._kv_cache_config.kv_cache_groups:
            group_spec = group.kv_cache_spec
            for name in group.layer_names:
                spec = (
                    group_spec.kv_cache_specs[name]
                    if isinstance(group_spec, UniformTypeKVCacheSpecs)
                    else group_spec
                )
                entry = self.kv_caches[name]
                raw = raw_by_layer.get(name)
                if raw is not None and isinstance(spec, MambaSpec):
                    # prepare_mamba_state_cache gives the model the first
                    # state dtype with the smallest element. Copy through
                    # the same dtype, so that the copy moves the same values.
                    carrier_dtype = mamba_state_carrier_dtype(spec.dtypes)
                    carrier_size = torch.empty((), dtype=carrier_dtype).element_size()
                    if (
                        not raw.is_contiguous()
                        or raw.numel() % carrier_size
                        or raw.storage_offset() % carrier_size
                    ):
                        raise ValueError(
                            "The cache page carrier must contain aligned bytes."
                        )
                    carrier, block_axis = raw.view(carrier_dtype), 0
                elif isinstance(spec, MambaSpec):
                    bases, _layout = prepare_mamba_state_cache(entry)
                    if len(bases) != 1:
                        raise ValueError(
                            "A recurrent cache page copy requires one storage carrier."
                        )
                    carrier, block_axis = bases[0], 0
                else:
                    # A K/V carrier has the shape (2, num_blocks, ...). A
                    # key-only carrier has one cache, so its blocks are first.
                    carrier = attention_cache_carrier(entry[0])
                    block_axis = 1 if len(entry) == 2 else 0
                storage_key = cache_storage_key(carrier)
                carrier_offset = carrier.storage_offset() * carrier.element_size()
                carrier_length = carrier.numel() * carrier.element_size()
                if raw is not None:
                    if not raw.is_contiguous() or cache_storage_key(raw) != storage_key:
                        raise ValueError(
                            "The cache layer span must share its storage carrier."
                        )
                    offset = raw.storage_offset() * raw.element_size()
                    length = raw.numel() * raw.element_size()
                elif isinstance(spec, MambaSpec):
                    offset = min(
                        state.storage_offset() * state.element_size() for state in entry
                    )
                    length = num_blocks * spec.page_size_bytes
                else:
                    offset = min(
                        state.storage_offset() * state.element_size() for state in entry
                    )
                    length = sum(
                        state.numel() * state.element_size() for state in entry
                    )
                copy_element_size = max(2, carrier.element_size())
                page_count = num_blocks * (2 if block_axis == 1 else 1)
                if (
                    offset < carrier_offset
                    or length <= 0
                    or offset + length > carrier_offset + carrier_length
                    or offset % copy_element_size
                    or length % (page_count * copy_element_size)
                ):
                    raise ValueError(
                        "The cache layer span must contain complete aligned pages."
                    )
                span = (offset - carrier_offset, length)
                key = (
                    carrier.device,
                    storage_key,
                    carrier_offset,
                    carrier_length,
                )
                previous = carriers.get(key)
                if previous is not None:
                    if previous[1] != block_axis or previous[0].dtype != carrier.dtype:
                        raise ValueError(
                            "One cache allocation cannot use two page layouts."
                        )
                    for old_offset, old_length in previous[2]:
                        if (
                            span != (old_offset, old_length)
                            and span[0] < old_offset + old_length
                            and old_offset < span[0] + length
                        ):
                            raise ValueError(
                                "Cache layer spans must be disjoint or identical."
                            )
                    previous[2].add(span)
                    continue
                carriers[key] = (carrier, block_axis, {span})
        return [
            (carrier, block_axis, tuple(sorted(spans)))
            for carrier, block_axis, spans in carriers.values()
        ]

    def _kv_cache_page_copy_kernel(
        self,
        carrier: torch.Tensor,
        block_axis: int,
        byte_spans: tuple[tuple[int, int], ...],
        *,
        allow_compile: bool,
    ):
        """Return one page-copy graph for a cache carrier layout."""
        from .neuron_cache_page_copy import (
            NeuronCachePageCopy,
            page_copy_rows_problem,
        )

        key = (
            block_axis,
            carrier.dtype,
            tuple(carrier.shape),
            byte_spans,
        )
        copy = self._kv_cache_page_copy_kernels.get(key)
        native = not self._is_cpu_mode()
        if copy is None:
            if native and not allow_compile:
                raise RuntimeError(
                    "The cache page-copy graph is not compiled. Run model warmup "
                    "before serving."
                )
            row_input = (
                self._kv_cache_page_copy_input(carrier, block_axis, byte_spans)
                is not carrier
            )
            if native and not row_input:
                problem = page_copy_rows_problem(
                    carrier,
                    self._kv_cache_config.num_blocks,
                    block_axis,
                    byte_spans,
                )
                logger.warning_once(
                    "The page-copy graph copies a full cache carrier at each "
                    "call, because %s. A step with a cache page copy is slower.",
                    problem,
                )
            copy = NeuronCachePageCopy(
                self._kv_cache_config.num_blocks,
                block_axis,
                byte_spans,
                integer_copy=not native,
                row_input=row_input,
            )
            if native:
                copy = torch.compile(
                    copy,
                    backend=envs.get_compile_backend_name(),
                    fullgraph=True,
                    options=self.compile_options,
                )
            self._kv_cache_page_copy_kernels[key] = copy
        return copy

    def _kv_cache_page_copy_input(
        self,
        carrier: torch.Tensor,
        block_axis: int,
        byte_spans: tuple[tuple[int, int], ...],
    ) -> torch.Tensor:
        """Return the input of a page-copy graph for one cache carrier.

        The input is the ``[rows, page]`` view of the carrier when its spans
        have one page size. A flat carrier input makes the compiled copy
        reshape a mutable input. The compiler then copies the full carrier at
        each call and holds a scratch buffer of the carrier size.
        """
        from .neuron_cache_page_copy import page_copy_rows

        rows = page_copy_rows(
            carrier, self._kv_cache_config.num_blocks, block_axis, byte_spans
        )
        return carrier if rows is None else rows

    def build_kv_cache_page_copy_trace_jobs(self) -> list[tuple]:
        """Build native precompile jobs for all cache mutation buckets.

        Returns:
            Trace jobs for each required cache layout and mutation bucket.

        Example:
            >>> jobs = runner.build_kv_cache_page_copy_trace_jobs()
        """
        if (
            self._is_cpu_mode()
            or self._kv_cache_config is None
            or not self.needs_kv_cache_page_copy()
        ):
            return []
        jobs = []
        seen = set()
        layouts = self._cached_kv_cache_page_copy_layouts()
        for carrier, block_axis, byte_spans in layouts:
            copy = self._kv_cache_page_copy_kernel(
                carrier,
                block_axis,
                byte_spans,
                allow_compile=True,
            )
            for bucket in reversed(self._kv_cache_page_copy_bucket_sizes()):
                job_key = (id(copy), bucket)
                if job_key in seen:
                    continue
                seen.add(job_key)
                # Use one tensor for each ID argument, as a serving step does.
                # torch.compile guards on aliased inputs, so a shared tensor
                # compiles a graph that a serving step cannot reuse.
                source_ids, destination_ids, zero_ids = (
                    torch.zeros((bucket,), dtype=torch.int64, device=carrier.device)
                    for _ in range(3)
                )
                jobs.append(
                    (
                        copy,
                        {
                            "carrier": self._kv_cache_page_copy_input(
                                carrier, block_axis, byte_spans
                            ),
                            "source_ids": source_ids,
                            "destination_ids": destination_ids,
                            "zero_ids": zero_ids,
                        },
                    )
                )
        return jobs

    def warmup_kv_cache_page_copy(self) -> None:
        """Load each required cache page-copy graph before the first request.

        Returns:
            None.

        Example:
            >>> runner.warmup_kv_cache_page_copy()
        """
        if not self.needs_kv_cache_page_copy():
            return
        for copy, kwargs in self.build_kv_cache_page_copy_trace_jobs():
            output = copy(**kwargs)
            if not (torch.is_tensor(output) and output.device.type == "meta"):
                output.reshape(-1)[:1].cpu()
            self._kv_cache_page_copy_ready_buckets.setdefault(id(copy), set()).add(
                kwargs["source_ids"].shape[0]
            )

    def _apply_kv_cache_block_copies(self, scheduler_output) -> None:
        """Apply cache zeroing and prefix copies before the target graph.

        Bound native submissions and complete mutations before model or connector work.
        Use the same storage carriers as the model.
        Copy every layer span through its existing typed carrier.
        """
        from .neuron_cache_page_copy import cache_storage_key

        pending_copies = list(
            getattr(scheduler_output, "kv_cache_block_copies", None) or ()
        )
        # vLLM can list the null block for zeroing: the block list of a
        # sliding-window or recurrent group pads skipped tokens with it. The
        # null block holds no data, so drop it.
        pending_zero_ids = sorted(
            set(getattr(scheduler_output, "new_block_ids_to_zero", None) or ()) - {0}
        )
        # Without a carrier to zero (see below), a zero-only step does nothing.
        if not pending_copies and (
            not pending_zero_ids or not self._kv_cache_zero_storages
        ):
            return
        if self._kv_cache_config is None:
            raise RuntimeError(
                "The cache is not initialized. Call initialize_kv_cache() before "
                "applying cache page copies."
            )
        num_blocks = self._kv_cache_config.num_blocks
        source_ids = np.asarray(
            [copy.src_block_id for copy in pending_copies], dtype=np.int64
        )
        destination_ids = np.asarray(
            [copy.dst_block_id for copy in pending_copies], dtype=np.int64
        )
        zero_ids = np.asarray(pending_zero_ids, dtype=np.int64)
        for name, ids in (
            ("source", source_ids),
            ("destination", destination_ids),
            ("zero", zero_ids),
        ):
            if np.any(ids <= 0) or np.any(ids >= num_blocks):
                raise ValueError(
                    f"The cache {name} block IDs must be between 1 and "
                    f"{num_blocks - 1}."
                )
        if len(set(destination_ids.tolist())) != len(destination_ids):
            raise ValueError(
                "Cache page copies require distinct destination block IDs."
            )
        if getattr(getattr(self, "model", None), "use_stacked_kv_cache", False):
            # The stacked layout keeps K and V of a layer in separate slabs,
            # which the page-copy spans cannot describe.
            logger.warning_once(
                "The stacked KV layout does not support cache page copies. "
                "Skip the scheduler's page copies and zeroing."
            )
            return
        # A zero-only step mutates only the carriers whose new pages can hold
        # another cache's bytes. A step with copies mutates every carrier.
        zero_storages = self._kv_cache_zero_storages if not len(source_ids) else None
        layouts = [
            layout
            for layout in self._cached_kv_cache_page_copy_layouts()
            if zero_storages is None or cache_storage_key(layout[0]) in zero_storages
        ]
        if not layouts:
            return
        # The output thread may wait on the previous step's graph. Read it
        # back first, so this thread never waits on the same execution.
        self._drain_async_output_before_kv_copy()
        native = not self._is_cpu_mode()
        queued_outputs = []

        def complete_copy(output) -> None:
            if torch.is_tensor(output) and output.device.type == "meta":
                return
            output.reshape(-1)[:1].cpu()

        for (
            pass_sources,
            pass_destinations,
            pass_zeros,
        ) in self._kv_cache_mutation_passes(source_ids, destination_ids, zero_ids):
            mutation_bucket = len(pass_sources)
            pass_ids: dict[torch.device, tuple[torch.Tensor, ...]] = {}
            for carrier, block_axis, byte_spans in layouts:
                key = (
                    block_axis,
                    carrier.dtype,
                    tuple(carrier.shape),
                    byte_spans,
                )
                copy = self._kv_cache_page_copy_kernels.get(key)
                if copy is None:
                    copy = self._kv_cache_page_copy_kernel(
                        carrier,
                        block_axis,
                        byte_spans,
                        allow_compile=not native,
                    )
                if (
                    native
                    and mutation_bucket
                    not in self._kv_cache_page_copy_ready_buckets.get(id(copy), set())
                ):
                    raise RuntimeError(
                        "The cache page-copy graph is not warmed up for mutation "
                        f"bucket {mutation_bucket}."
                    )
                ids = pass_ids.get(carrier.device)
                if ids is None:
                    ids = tuple(
                        torch.from_numpy(values).to(carrier.device)
                        for values in (pass_sources, pass_destinations, pass_zeros)
                    )
                    pass_ids[carrier.device] = ids
                output = copy(
                    self._kv_cache_page_copy_input(carrier, block_axis, byte_spans),
                    *ids,
                )
                if native:
                    queued_outputs.append(output)
                    if len(queued_outputs) == _KV_CACHE_COPY_DRAIN_INTERVAL:
                        # Native carrier copies can use independent executors.
                        # Waiting on one output does not guarantee that the other
                        # submissions in this batch have left the device queue.
                        for queued_output in queued_outputs:
                            complete_copy(queued_output)
                        queued_outputs.clear()
        if queued_outputs:
            # Each recurrent layer reads its state in its own child graph, and
            # the first readers submit before the model drains. Leave no
            # mutation backlog for them or for NIXL receives, which write
            # outside the model queue on both empty and mixed steps.
            for queued_output in queued_outputs:
                complete_copy(queued_output)

    def _kv_cache_mutation_passes(
        self,
        source_ids: np.ndarray,
        destination_ids: np.ndarray,
        zero_ids: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Split cache mutations into padded passes of at most the largest bucket.

        One pass zeroes and then copies. A step that needs several passes
        zeroes in the first passes and copies in the later ones, so every page
        is zeroed before any copy writes it.

        Args:
            source_ids: Source block IDs of the copies.
            destination_ids: Destination block IDs of the copies.
            zero_ids: Block IDs to zero.

        Returns:
            ``(source_ids, destination_ids, zero_ids)`` for each pass, padded
            with 0 to a power-of-two bucket.

        Raises:
            ValueError: If a split copy would read a page that an earlier pass
                writes.

        Example:
            >>> runner._kv_cache_mutation_passes(src, dst, zero)  # doctest: +SKIP
        """
        from vllm_neuron.utils.bucket_utils import next_power_of_2

        empty = np.zeros(0, dtype=np.int64)

        def padded(values: np.ndarray, size: int) -> np.ndarray:
            ids = np.zeros(size, dtype=np.int64)
            ids[: len(values)] = values
            return ids

        largest = max(1, max(len(source_ids), len(zero_ids)))
        if largest <= _KV_CACHE_COPY_MAX_BUCKET:
            bucket = next_power_of_2(largest)
            return [
                (
                    padded(source_ids, bucket),
                    padded(destination_ids, bucket),
                    padded(zero_ids, bucket),
                )
            ]
        if set(source_ids.tolist()) & set(destination_ids.tolist()):
            raise ValueError(
                f"A step with more than {_KV_CACHE_COPY_MAX_BUCKET} cache page "
                "copies cannot copy from a page that it also writes."
            )
        passes = []
        for chunk in range(0, len(zero_ids), _KV_CACHE_COPY_MAX_BUCKET):
            zeros = zero_ids[chunk : chunk + _KV_CACHE_COPY_MAX_BUCKET]
            bucket = next_power_of_2(len(zeros))
            passes.append(
                (padded(empty, bucket), padded(empty, bucket), padded(zeros, bucket))
            )
        for chunk in range(0, len(source_ids), _KV_CACHE_COPY_MAX_BUCKET):
            sources = source_ids[chunk : chunk + _KV_CACHE_COPY_MAX_BUCKET]
            destinations = destination_ids[chunk : chunk + _KV_CACHE_COPY_MAX_BUCKET]
            bucket = next_power_of_2(len(sources))
            passes.append(
                (
                    padded(sources, bucket),
                    padded(destinations, bucket),
                    padded(empty, bucket),
                )
            )
        return passes

    def _remove_and_quarantine(self, req_id: str) -> None:
        """Free ``req_id``'s slot through the quarantine ledger (no-op if it holds no slot).

        ``remove_request`` returns the slot to ``free_indices``; ``release_or_quarantine_slot`` then
        WITHDRAWS it again if a submitted producer graph may still touch it (default-on quarantine),
        else leaves it free. Routing every removal here is what makes the async recycle safe -- a bare
        ``remove_request`` would immediately re-expose an in-flight slot.
        """
        slot = self.request_state.remove_request(req_id)
        if self.lora_enabled:
            self._lora_requests.pop(req_id, None)
        if getattr(self, "_stateless_state", None) is not None:
            self._stateless_state.remove(req_id, slot)
        if slot is not None:
            if self._prompt_embeds is not None:
                self._prompt_embeds.remove_request(slot)
            if self._pooling_runner is not None:
                self._pooling_runner.remove_request(slot)
            self.release_or_quarantine_slot(slot)

    def _release_resident_for_readmission(self, req_id: str) -> None:
        """Release a validated same-ID resident without exposing an in-flight slot.

        Raise before mutation when the resident slot needs quarantine and no
        other slot is free, preserving the live request on failed readmission.
        """
        rs = self.request_state
        slot = rs.req_id_to_index[req_id]
        if not rs.free_indices and self._slot_has_inflight(slot):
            raise RuntimeError(
                f"cannot readmit {req_id!r}: its slot is in flight and no other slot is free"
            )
        self._remove_and_quarantine(req_id)

    def _add_new_request(self, new_req) -> None:
        """Resolve and admit one new scheduler request.

        Route a still-resident request through slot quarantine before
        readmission. Let :meth:`NeuronRequestState.add_request` validate the
        replacement before mutating state so malformed input cannot destroy a
        live request.

        Args:
            new_req (NewRequestData): Scheduler data for admission or resume.

        Raises:
            AssertionError: If required prompt or prefill token IDs are absent.
        """
        req_id = new_req.req_id
        rs = self.request_state

        if req_id not in rs.req_id_to_index and not rs.free_indices:
            # A request that finished in step N-1 is still in in-flight step N's batch, so its slot
            # stays quarantined: under a backlog every admission drains here, as the old join did.
            if self._last_async_output is not None:
                self._admission_drain_steps += 1
            self._force_drain_async_output()
            self.reap_quarantined()

        # An embeddings-only prompt has no prompt token IDs. Its prefill_token_ids hold the in-vocab
        # placeholder 0 at every embedding position.
        prompt_token_ids = new_req.prompt_token_ids
        prompt_embeds = getattr(new_req, "prompt_embeds", None)
        assert prompt_token_ids is not None or prompt_embeds is not None, (
            f"V2 runner requires prompt_token_ids or prompt_embeds on {req_id!r}"
        )
        prompt_len = (
            len(prompt_token_ids)
            if prompt_token_ids is not None
            else int(prompt_embeds.shape[0])
        )
        # The V2 scheduler ALWAYS supplies prefill_token_ids (req._all_token_ids) for new AND resumed
        # requests. A missing value is a scheduler/config contract violation, not a case to paper
        # over with a prompt fallback — fail loud so the wrong history never reaches the device.
        prefill_token_ids = new_req.prefill_token_ids
        assert prefill_token_ids is not None, (
            f"V2 runner requires prefill_token_ids on every new request; {req_id!r} had None "
            "(is use_v2_model_runner set on the scheduler?)"
        )

        sampling_params = new_req.sampling_params
        max_tokens = getattr(sampling_params, "max_tokens", None) or 0

        num_computed_tokens = new_req.num_computed_tokens

        prefill_token_list = list(prefill_token_ids)
        recurrent_seeds = {}
        for group, pages in enumerate(self._recurrent_read_pages_by_group):
            if pages is None:
                continue
            # The fixed cache mode keeps the committed state in column 0. The
            # aligned mode keeps it in the block of the last computed token,
            # which is also where a prefix hit or a resume finds it.
            group_spec = self._kv_cache_config.kv_cache_groups[group].kv_cache_spec
            column = (
                (num_computed_tokens - 1) // group_spec.block_size
                if group_spec.mamba_cache_mode == "align"
                else 0
            )
            group_blocks = new_req.block_ids[group]
            page = (
                int(group_blocks[column])
                if num_computed_tokens and column < len(group_blocks)
                else 0
            )
            if num_computed_tokens and page <= 0:
                raise RuntimeError(
                    f"Request {req_id!r} has no recurrent checkpoint in group "
                    f"{group}. Supply a valid state page for resume."
                )
            recurrent_seeds[group] = page
        slot = rs.add_request(
            req_id=req_id,
            prompt_len=prompt_len,
            prefill_token_ids=prefill_token_list,
            num_computed_tokens=num_computed_tokens,
            max_tokens=max_tokens,
            block_ids=new_req.block_ids,
            sampling_params=sampling_params,
            release_resident=self._release_resident_for_readmission,
        )
        lora_request = getattr(new_req, "lora_request", None)
        if lora_request is not None and self.lora_enabled:
            self._lora_requests[req_id] = lora_request
        if getattr(self, "_stateless_state", None) is not None:
            self._stateless_state.admit(
                slot,
                req_id,
                prefill_token_list,
                _sampling_row(sampling_params, torch.device("cpu")).numpy(),
            )
        if self._prompt_embeds is not None:
            self._prompt_embeds.add_request(slot, new_req)
        if self._pooling_runner is not None:
            self._pooling_runner.add_request(
                req_id, slot, new_req.pooling_params, prompt_token_ids
            )
        mm_features = getattr(new_req, "mm_features", None)
        if self.mm_language_model_only:
            reinstate_is_embed(
                self.vllm_config.model_config.hf_config,
                prompt_token_ids,
                mm_features,
            )
        if self._mm_cache is not None:
            self._mm_cache.add_request(req_id, mm_features)
        if self._rope_state is not None:
            self._rope_state.add_request(req_id, prompt_token_ids, mm_features)
        for group, page in recurrent_seeds.items():
            self._recurrent_read_pages_by_group[group][slot : slot + 1].copy_(
                torch.tensor([page], dtype=torch.int32).to(self.device)
            )
        if self._draft_by_slot is not None:
            # The stored drafts of the slot belong to its previous occupant.
            # Clear them, so the first verify step of this request proposes
            # nothing (-1 is never accepted). Like the token-row write in
            # add_request, this needs no join: the slot is free, and the draft
            # graphs still in flight write only the slots their rows name.
            self._draft_by_slot[slot : slot + 1].copy_(
                torch.full(
                    (1, self._draft_by_slot.shape[1]),
                    NO_DRAFT_TOKEN,
                    dtype=self._draft_by_slot.dtype,
                ).to(self.device)
            )

    # ------------------------------------------------------------------
    # LoRA API (the worker forwards these calls).
    # ------------------------------------------------------------------
    def add_lora(self, lora_request: LoRARequest) -> bool:
        """Load a LoRA adapter into an adapter slot.

        Args:
            lora_request: The adapter to load. Its ``lora_path`` is the adapter
                directory or a Hugging Face Hub repo ID.

        The manager marks the adapters of live requests as most recently used
        first, so the load evicts one of them only when they fill every slot.
        This is the same order that a step uses.

        Returns:
            True if the manager loaded the adapter, False if it was already
            resident. With ``load_inplace=True``, the manager loads a resident
            adapter again into its slot, and the result is True.

        Raises:
            RuntimeError: If LoRA is not enabled for this model.
            ValueError: If the ``lora_int_id`` belongs to another adapter (see
                ``NeuronLoRAManager.add_adapter``). Also if vLLM cannot resolve
                the ``lora_path``, if the resolved directory has no
                ``adapter_config.json``, or if the loader rejects the adapter.

        Example:
            >>> runner.add_lora(LoRARequest("sql", 1, "/adapters/sql"))  # doctest: +SKIP
            True
        """
        manager = self.lora_manager
        if manager is None:
            raise RuntimeError("LoRA is not enabled. Start vLLM with --enable-lora.")
        manager.set_active_adapters(
            [], protected_ids={r.lora_int_id for r in self._lora_requests.values()}
        )
        return manager.add_adapter(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        """Remove a LoRA adapter from its slot.

        Args:
            lora_id: The ``lora_int_id`` of the adapter.

        Returns:
            True if the manager knew the adapter, also an evicted adapter.
            False if it did not know the id, or if LoRA is not enabled.

        Example:
            >>> runner.remove_lora(1)  # doctest: +SKIP
            True
        """
        if self.lora_manager is None:
            return False
        return self.lora_manager.remove_adapter(lora_id)

    def list_loras(self) -> set[int]:
        """Return the ``lora_int_id`` of each resident adapter.

        Example:
            >>> runner.list_loras()  # doctest: +SKIP
            {1, 2}
        """
        if self.lora_manager is None:
            return set()
        return self.lora_manager.list_adapters()
