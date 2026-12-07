# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``GPTNeoXForCausalLM`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. A registration made only
in a user script reaches the engine core and the workers only when they are
forked from that script, and it never reaches ``vllm serve``.

vLLM 0.32 maps ``GPTNeoXForCausalLM`` to its Transformers modeling backend.
Registering the same architecture string here replaces that entry, so vLLM
builds this Neuron implementation instead.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GPTNeoXForCausalLM", "gpt_neox_neuron.factory:GPTNeoXForCausalLM"
    )
