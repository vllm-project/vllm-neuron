# SPDX-License-Identifier: Apache-2.0
"""Neuron KV connectors."""

#: The module of each Neuron KV connector class.
NEURON_CONNECTOR_MODULES = {
    "NeuronNixlConnector": "vllm_neuron.vllm.kv_connector.neuron_nixl_connector",
    "NeuronMooncakeConnector": (
        "vllm_neuron.vllm.kv_connector.neuron_mooncake_connector"
    ),
    "NeuronDecodeBenchConnector": (
        "vllm_neuron.vllm.kv_connector.neuron_decode_bench_connector"
    ),
    "NeuronOffloadingConnector": (
        "vllm_neuron.vllm.kv_connector.neuron_offloading_connector"
    ),
}


def register_neuron_connectors() -> None:
    """Register each Neuron KV connector with vLLM's connector factory by class name.

    A configuration finds the class through its module path, but vLLM's MultiConnector
    rebuilds its children's transfer stats in the API server from the class name alone, and
    raises for a name that is not registered. The loaders are lazy, so this imports nothing.

    Example:
        >>> register_neuron_connectors()  # idempotent
        >>> from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
        >>> "NeuronOffloadingConnector" in KVConnectorFactory._registry
        True
    """
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    for name, module in NEURON_CONNECTOR_MODULES.items():
        if name not in KVConnectorFactory._registry:
            KVConnectorFactory.register_connector(name, module, name)
