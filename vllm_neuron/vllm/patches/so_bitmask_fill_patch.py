# SPDX-License-Identifier: Apache-2.0
"""Fill the structured-output grammar bitmask on a thread pool at every batch size.

Upstream ``StructuredOutputManager.grammar_bitmask`` fills one bitmask row per
structured-output request. It spreads the rows over a thread pool only above
``fill_bitmask_parallel_threshold`` (128) rows and fills them one by one below
that. The engine core builds the bitmask on its own thread. With synchronous
scheduling it builds it in ``schedule()``, so the whole fill adds to the step
time. With async scheduling it builds it before ``sample_tokens``, while the
forward graph runs, and a step with a token in flight waits for it. xgrammar
releases the GIL while it fills a row, so the rows scale across threads.

The patch lowers the threshold to one row, creates the pool upstream skips when
``max_num_seqs`` is at most the threshold, and splits each step's rows into one
chunk per worker. Upstream keeps the serial path for speculative decoding,
which the parallel path does not handle, and the patch leaves that check alone.
"""

import logging
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


def apply_parallel_bitmask_fill_patch(structured_output_manager) -> None:
    """Make ``grammar_bitmask`` fill rows on a thread pool from two rows up.

    Args:
        structured_output_manager: The manager owned by the NeuronScheduler.
    """
    mgr = structured_output_manager
    if mgr is None or getattr(mgr, "_parallel_fill_patched", False):
        return
    if not hasattr(mgr, "fill_bitmask_parallel_threshold"):
        logger.warning(
            "StructuredOutputManager has no fill_bitmask_parallel_threshold; "
            "leaving the grammar bitmask fill serial."
        )
        return

    # Same worker count upstream uses for its pool.
    num_workers = max(1, min(multiprocessing.cpu_count() // 2, 8))
    if num_workers == 1:
        return
    if getattr(mgr, "executor_for_fillmask", None) is None:
        mgr.executor_for_fillmask = ThreadPoolExecutor(
            max_workers=num_workers, thread_name_prefix="so-bitmask-fill"
        )
    mgr.fill_bitmask_parallel_threshold = 1

    orig_grammar_bitmask = mgr.grammar_bitmask

    def grammar_bitmask(
        requests, structured_output_request_ids, scheduled_spec_decode_tokens
    ):
        # One chunk per worker. Upstream's fixed chunk of 16 rows would put a
        # 32-row step on two workers.
        num_rows = len(structured_output_request_ids)
        mgr.fill_bitmask_parallel_batch_size = max(1, -(-num_rows // num_workers))
        return orig_grammar_bitmask(
            requests, structured_output_request_ids, scheduled_spec_decode_tokens
        )

    mgr.grammar_bitmask = grammar_bitmask
    mgr._parallel_fill_patched = True
    logger.info(
        "Structured outputs: filling the grammar bitmask on %d threads from two rows up.",
        num_workers,
    )
