# SPDX-License-Identifier: Apache-2.0
"""Run the pooler of a pooling model on the hidden states of one step.

Reuse the request bookkeeping of the upstream Model Runner V2
``PoolingRunner``: the task check, the pooler updates of each request's
pooling parameters, the per-request pooling state that chunked prefill
accumulates, and the late-interaction post-processing. Build the pooling
metadata from host values, because the Neuron runner has no GPU input batch.
"""

from __future__ import annotations

import numpy as np
import torch
from vllm.v1.pool.metadata import PoolingMetadata
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner


class NeuronPoolingRunner(PoolingRunner):
    """Keep per-slot pooling state and pool the hidden states of one step.

    Requests are keyed by their request-state slot, as in the upstream
    runner.
    """

    @staticmethod
    def get_supported_tasks(model) -> list:
        """Return the tasks of the model's pooler, as Model Runner V1 does.

        The upstream check also requires a vLLM model class (a ``vllm_config``
        constructor and ``embed_input_ids``), which Neuron models are not.
        """
        if not getattr(model, "is_pooling_model", False):
            return []
        return sorted(model.pooler.get_supported_tasks())

    def pool_step(
        self,
        hidden_states: torch.Tensor,
        req_ids: list[str],
        slots: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        prompt_lens: np.ndarray,
    ) -> list[torch.Tensor | None]:
        """Pool the rows of one step and return one output per request.

        The V2 runner runs one request per prefill step, so a step carries one
        request.

        Args:
            hidden_states: ``[T, H]`` hidden states on the host. The tokens of
                the requests are packed in ``req_ids`` order from row zero.
                Rows past the scheduled tokens are padding.
            req_ids: The requests of the step in output order.
            slots: The request-state slot of each request.
            num_scheduled_tokens: The tokens scheduled for each request.
            num_computed_tokens: The tokens computed before this step for
                each request.
            prompt_lens: The prompt length of each request.

        Returns:
            The pooler output of each request, or ``None`` for a request whose
            prompt is not complete after this step.
        """
        slot_list = [int(slot) for slot in slots]
        pooling_params = [self.pooling_params[slot] for slot in slot_list]
        prompt_lens_cpu = torch.from_numpy(np.asarray(prompt_lens, dtype=np.int64))

        prompt_token_ids_cpu = None
        if any(params.requires_token_ids for params in pooling_params):
            prompt_token_ids_cpu = torch.zeros(
                (len(slot_list), int(prompt_lens_cpu.max())), dtype=torch.int64
            )
            for row, (slot, params) in enumerate(zip(slot_list, pooling_params)):
                if params.requires_token_ids:
                    token_ids = self.prompt_token_ids[slot]
                    prompt_token_ids_cpu[row, : token_ids.numel()] = token_ids

        metadata = PoolingMetadata(
            prompt_lens=prompt_lens_cpu,
            prompt_token_ids=None,
            prompt_token_ids_cpu=prompt_token_ids_cpu,
            pooling_params=pooling_params,
            pooling_states=[self.pooling_states[slot] for slot in slot_list],
        )
        num_scheduled = np.asarray(num_scheduled_tokens, dtype=np.int64)
        seq_lens_cpu = torch.from_numpy(
            np.asarray(num_computed_tokens, dtype=np.int64) + num_scheduled
        )
        metadata.build_pooling_cursor(
            num_scheduled, seq_lens_cpu, device=hidden_states.device
        )
        raw_output = self.model.pooler(hidden_states, metadata)
        finished_mask = metadata.get_pooling_cursor().get_finished_mask()
        raw_output = self.late_interaction_runner.postprocess_pooler_output(
            raw_pooler_output=raw_output,
            pooling_params=pooling_params,
            req_ids=req_ids,
            finished_mask=finished_mask,
        )
        if raw_output is None:
            return [None] * len(req_ids)
        rows = list(raw_output.unbind(0)) if torch.is_tensor(raw_output) else raw_output
        return [
            row if finished and row is not None else None
            for row, finished in zip(rows, finished_mask, strict=True)
        ]
