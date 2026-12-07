# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Column-parallel LM head that keeps a pre-sharded bias at load time.

Adapted from ``ColumnParallelLinear._load_from_state_dict`` in
``vllm_neuron/nn/cpl.py``. That method decides whether the bias is already
sharded by comparing the shape of the *weight* in the state dict with the
shape of the bias parameter. The two shapes never match, so it slices the
bias again. For the ``[vocab / TP]`` bias that the weight loaders already
sharded, rank 0 keeps the right values and every other rank gets an empty
slice. This copy compares the bias with the bias. The weight logic is the
same as in the plugin.
"""

from torch import nn

from vllm_neuron.nn.cpl import ColumnParallelLinear


class BiasShardedColumnParallelLinear(ColumnParallelLinear):
    """``ColumnParallelLinear`` with the bias pre-shard check fixed.

    Example::

        >>> head = BiasShardedColumnParallelLinear(8, 16, bias=True)
        >>> head.bias.shape
        torch.Size([16])
    """

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        weight_key = prefix + "weight"
        bias_key = prefix + "bias"
        start_idx = self.tp_rank * self.out_features_per_rank
        end_idx = start_idx + self.out_features_per_rank

        # Shard only a tensor that is not pre-sharded.
        if weight_key in state_dict:
            full_weight = state_dict[weight_key]
            if full_weight.shape != self.weight.data.shape:
                if self.weight_layout == "out_in":
                    state_dict[weight_key] = full_weight[start_idx:end_idx]
                else:
                    state_dict[weight_key] = full_weight[:, start_idx:end_idx]

        if bias_key in state_dict and self.bias is not None:
            full_bias = state_dict[bias_key]
            if full_bias.shape != self.bias.data.shape:
                state_dict[bias_key] = full_bias[start_idx:end_idx]

        # Skip ColumnParallelLinear._load_from_state_dict, which would slice
        # the bias again.
        nn.Module._load_from_state_dict(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
