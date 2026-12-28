# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``JinaEmbeddingsV5Model`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

vLLM ships its own ``JinaEmbeddingsV5Model``. This registration replaces it in
every process where the plugin is installed.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "JinaEmbeddingsV5Model",
        "jina_embeddings_v5_neuron.factory:JinaEmbeddingsV5Model",
    )
