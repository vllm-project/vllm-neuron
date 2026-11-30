# SPDX-License-Identifier: Apache-2.0
"""Split sampling of structured outputs.

Split sampling runs each step as two graphs. The forward graph ends at the logits.
The sampler graph applies the grammar bitmask, which the engine sends after the
previous token, and samples with the ``Sampler`` of the model.

- lm_head TP without lm_head DP: each rank keeps its vocab shard and samples it
  with the TP sampler of the forward graph. Every rank of the lm_head TP group
  must run each sampler graph.
- lm_head DP, or one lm_head rank: each rank gets the full-vocab logits of its
  own rows and samples them with no collective.

To support split sampling, a model inherits ``SplitSamplingMixin``. When
``self._split_sampling`` is True, its forward returns ``_split_sampling_output(...)``
after the lm_head, and it gets ``sampling_params=None`` and ``logit_mask=None``.
The model sets the attributes that the mixin declares.
A model without lm_head DP can leave out the lm_head attributes: the mixin then
uses a column-parallel lm_head on the TP group.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm_neuron.nn.sampler import Sampler

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


class SplitSamplingMixin:
    """Split sampling for a causal LM. See the module docstring.

    Example:
        >>> class Model(SplitSamplingMixin, torch.nn.Module):  # doctest: +SKIP
        ...     pass
    """

    # Set by the model.
    config: Any
    on_device_sampling_config: Any
    sampler: Sampler
    tp_group: "GroupCoordinator"
    # Set by a model with another lm_head layout. Without them, the lm_head is
    # column-parallel on the TP group with no lm_head DP (see enable_split_sampling).
    lm_head_tp_group: "GroupCoordinator"
    lm_head_tp_rank: int
    lm_head_dp_size: int
    lm_head_dp_group: "GroupCoordinator | None"
    # True when the forward also gives the full-vocab logits (for logprobs).
    _gather_logits: bool

    _split_sampling: bool = False
    # The lm_head TP group when each rank samples its own vocab shard, else None.
    _split_vocab_group: "GroupCoordinator | None" = None
    # Set by enable_split_sampling.
    split_sampler: Sampler

    def enable_split_sampling(self) -> None:
        """End the forward at the logits, and select the sampler of the sampler graph.

        Call this before the runner compiles the model.

        Raises:
            ValueError: On-device sampling is off, the lm_head TP group is not
                ordered by lm_head DP rank, or a vocab shard spans more than the
                TP group.

        Example:
            >>> model.enable_split_sampling()  # doctest: +SKIP
        """
        if self.on_device_sampling_config is None:
            raise ValueError("Split sampling needs on_device_sampling_config.")
        if not hasattr(self, "lm_head_tp_group"):
            self.lm_head_tp_group = self.tp_group
            self.lm_head_tp_rank = self.tp_group.rank_in_group
            self.lm_head_dp_size = 1
            self.lm_head_dp_group = None
        if self.lm_head_dp_size > 1:
            # _split_sampling_logits orders the gathered vocab shards this way.
            tp_size = self.tp_group.world_size
            dp_major_rank = (
                self.lm_head_dp_group.rank_in_group * tp_size
                + self.tp_group.rank_in_group
            )
            group_size = self.lm_head_dp_size * tp_size
            if (
                self.lm_head_tp_group.world_size != group_size
                or self.lm_head_tp_rank != dp_major_rank
            ):
                raise ValueError(
                    f"Split sampling needs an lm_head TP group of {group_size} ranks "
                    f"and lm_head TP rank {dp_major_rank} (lm_head DP rank * TP size + "
                    f"TP rank), got {self.lm_head_tp_group.world_size} ranks and rank "
                    f"{self.lm_head_tp_rank}."
                )
        shard_vocab = self.lm_head_dp_size == 1 and self.lm_head_tp_group.world_size > 1
        if shard_vocab and self.lm_head_tp_group.world_size != self.tp_group.world_size:
            # An idle DP rank runs no sampler graph. With an lm_head TP group over
            # more than one replica, the all-gather of the sampler graph then hangs.
            raise ValueError(
                f"Split sampling needs a vocab shard over the TP group "
                f"({self.tp_group.world_size} ranks), got an lm_head TP group of "
                f"{self.lm_head_tp_group.world_size} ranks."
            )
        self._split_vocab_group = self.lm_head_tp_group if shard_vocab else None
        self.split_sampler = (
            self.sampler if shard_vocab else Sampler(self.on_device_sampling_config)
        )
        self._split_sampling = True

    @property
    def split_sampling_vocab_shard(self) -> tuple[int, int]:
        """Return the tokens of the logits that the forward gives on this rank.

        Returns:
            (first token, number of tokens). The full vocab is (0, vocab_size).

        Example:
            >>> model.split_sampling_vocab_shard  # doctest: +SKIP
            (16032, 16032)
        """
        vocab_size = self.config.vocab_size
        group = self._split_vocab_group
        if group is None:
            return 0, vocab_size
        size = vocab_size // group.world_size
        return group.rank_in_group * size, size

    def split_sample(
        self,
        logits: torch.Tensor,
        sampling_params: torch.Tensor,
        token_bitmask: torch.Tensor,
    ) -> torch.Tensor:
        """Sample the logits of this rank with the grammar bitmask (the sampler graph).

        Args:
            logits: ``[R, W]`` logits of this rank (``_split_sampling_output``).
            sampling_params: ``[R, 3]`` [top_k, top_p, temperature] of each row.
            token_bitmask: ``[R, ceil(W / 8)]`` uint8 packed grammar bitmask of the
                ``W`` tokens.

        Returns:
            The ``[R]`` sampled tokens.

        Example:
            >>> tokens = model.split_sample(logits, params, token_bitmask)  # doctest: +SKIP
        """
        group = self._split_vocab_group
        return self.split_sampler(
            logits,
            sampling_params,
            token_bitmask=token_bitmask,
            # The distributed top-k takes the rank as a tensor, so all ranks compile
            # one graph.
            tp_rank=None if group is None else group.rank_in_group_tensor,
            draw=self._split_sampling_draw(logits),
            chunked_local_topk=group is None,
        )

    def _split_sampling_draw(self, logits: torch.Tensor) -> torch.Tensor | None:
        """Return the random values of the rows of this rank, or None.

        All ranks start with the same generator state. With lm_head DP, a draw of
        only the local rows would give the rows of each lm_head DP rank the same
        values. The forward without split sampling samples the rows of all lm_head
        DP ranks with one draw, so each rank keeps the values of its rows from such
        a draw. An idle rank runs no sampler graph, so its generator falls behind.
        After that, the rows of two ranks can get the same values.

        Returns:
            float32 ``[R]`` values, or None to let the sampler draw them.
        """
        sampler = self.split_sampler
        if self.lm_head_dp_size == 1 or sampler.all_greedy or sampler.deterministic:
            return None
        dp_size = self.lm_head_dp_size
        draw = torch.rand(
            dp_size, logits.shape[0], device=logits.device, dtype=torch.float32
        )
        dp_rank = self.lm_head_dp_group.rank_in_group_tensor.to(torch.int64)
        other = torch.arange(dp_size, device=logits.device).unsqueeze(1) != dp_rank
        # A masked sum, not an index_select. An index_select here hung Trn3 next to
        # the GpSIMD top-k, and the sum costs nothing.
        return draw.masked_fill(other, 0.0).sum(dim=0)

    def _split_sampling_output(
        self, logits: torch.Tensor, num_local_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the output of a forward that ends at the logits.

        Args:
            logits: The lm_head output of this rank.
            num_local_rows: The number of sampling rows of this rank.

        Returns:
            The logits of the local rows for the sampler graph, and the full-vocab
            logits of the rows for logprobs (None without ``_gather_logits``). A
            vocab shard gets them with the all-gather of the forward without split
            sampling, so the logprobs do not change.
        """
        split_logits = self._split_sampling_logits(logits, num_local_rows)
        if not self._gather_logits:
            return split_logits, None
        if self._split_vocab_group is None:
            return split_logits, split_logits
        return split_logits, self.lm_head_tp_group.all_gather(logits, dim=1)

    def _split_sampling_logits(
        self, logits: torch.Tensor, num_local_rows: int
    ) -> torch.Tensor:
        """Give each rank the logits of its own rows for the sampler graph.

        Without lm_head DP the lm_head output is already those logits (a vocab
        shard, or the full vocab on one lm_head rank). With lm_head DP, a rank gets
        the full vocab of its rows from its lm_head DP and TP peers.

        Args:
            logits: The lm_head output of this rank,
                [lm_head_dp_size * num_local_rows, vocab shard].
            num_local_rows: The number of sampling rows of this rank.

        Returns:
            [num_local_rows, width] logits for the sampler graph.

        Raises:
            ValueError: The logits do not have the sampling rows of all lm_head DP
                ranks.
        """
        dp_size = self.lm_head_dp_size
        if logits.shape[0] != dp_size * num_local_rows:
            raise ValueError(
                f"The lm_head output has {logits.shape[0]} rows, but split sampling "
                f"needs lm_head_dp_size * num_local_rows = {dp_size * num_local_rows}."
            )
        if dp_size == 1:
            return logits
        shard = logits.shape[-1]
        # [dp_src * dp * rows, shard]: keep the rows of this rank from each peer. The
        # rank tensor gives the offset, so all ranks run one graph. An all-to-all
        # moves 1/dp of this data, but it gave NaN rows on GPT-OSS DP8. Try the
        # all-to-all again after an update of the Neuron runtime.
        gathered = self.lm_head_dp_group.all_gather(logits, dim=0)
        dp_rank = self.lm_head_dp_group.rank_in_group_tensor.to(torch.int64)
        peer_offset = (
            torch.arange(dp_size, device=logits.device, dtype=torch.int64)
            * (dp_size * num_local_rows)
        ).unsqueeze(1)
        row = dp_rank * num_local_rows + torch.arange(
            num_local_rows, device=logits.device, dtype=torch.int64
        ).unsqueeze(0)
        local = gathered.index_select(0, (peer_offset + row).reshape(-1))
        # [tp * dp_src * rows, shard], shard index = dp_src * tp_size + tp_src.
        full = self.tp_group.all_gather(local, dim=0)
        tp_size = self.tp_group.world_size
        return (
            full.reshape(tp_size, dp_size, num_local_rows, shard)
            .permute(2, 1, 0, 3)
            .reshape(num_local_rows, dp_size * tp_size * shard)
        )
