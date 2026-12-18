# SPDX-License-Identifier: Apache-2.0
"""Register Neuron weight transfer engines without importing NIXL."""


def register_weight_transfer_engines() -> None:
    from vllm.distributed.weight_transfer.factory import (
        WeightTransferEngineFactory,
        WeightTransferTrainerFactory,
    )

    module = "vllm_neuron.vllm.weight_transfer.nixl"
    if "nixl" not in WeightTransferEngineFactory._registry:
        WeightTransferEngineFactory.register_engine(
            "nixl", module, "NixlWeightTransferEngine"
        )
    if "nixl" not in WeightTransferTrainerFactory._registry:
        WeightTransferTrainerFactory.register_engine(
            "nixl", module, "NixlTrainerWeightTransferEngine"
        )
