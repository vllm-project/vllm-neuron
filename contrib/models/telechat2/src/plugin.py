# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron TeleChat2 implementation with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and workers are separate
processes.

The TeleChat2-35B checkpoint declares ``TeleChatForCausalLM`` in
``config.json``. vLLM 0.32 has no class for that name and lists it as an
architecture it no longer supports, so without this registration it refuses
the checkpoint. vLLM loads general plugins before it validates the model
config, so the registration is in place for that check.
"""

ARCHITECTURE = "TeleChatForCausalLM"


def register() -> None:
    """Register the model with vLLM. Safe to call more than once.

    The string form keeps the call cheap: vLLM imports the factory only when
    it builds the model.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        ARCHITECTURE, "telechat2_neuron.factory:TeleChatForCausalLM"
    )
