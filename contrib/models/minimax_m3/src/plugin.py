# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron MiniMax-M3 text model with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

The architecture string is the one in the checkpoint's ``config.json``.
vLLM 0.32 ships its own multimodal ``MiniMaxM3SparseForConditionalGeneration``;
this registration replaces that entry with the Neuron text model, which
accepts text prompts only.

The implementation is given as a ``"module:Class"`` string, so registration
stays cheap and is safe to call more than once: vLLM imports the class only
when it builds the model.
"""

ARCHITECTURE = "MiniMaxM3SparseForConditionalGeneration"
IMPLEMENTATION = "minimax_m3_neuron.factory:MiniMaxM3ForCausalLM"


def register() -> None:
    """Register the Neuron implementation of the MiniMax-M3 architecture."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, IMPLEMENTATION)
