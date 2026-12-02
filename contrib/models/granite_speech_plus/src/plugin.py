# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``GraniteSpeechPlusForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. A registration made only
in a user script reaches the engine core and the workers only when they are
forked from that script, and it never reaches ``vllm serve``.

vLLM ships its own class for ``GraniteSpeechPlusForConditionalGeneration``
(audio and text input). This registration replaces it with the text decoder of
this folder, which takes text input only.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "GraniteSpeechPlusForConditionalGeneration"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: builds the model, so ``register()`` stays cheap.
FACTORY = "granite_speech_plus_neuron.factory:GraniteSpeechPlusForConditionalGeneration"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
