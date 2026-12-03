# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``SkyworkR1VChatModel`` and its tokenizer with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

vLLM ships its own class for ``SkyworkR1VChatModel``. This registration
replaces it with the factory of this folder.

It also adds the tokenizer mode :data:`TOKENIZER_MODE`
(``--tokenizer-mode skywork_r1v``), which loads the checkpoint's
``tokenizer.json`` with its byte-level pre-tokenizer and decoder and its token
ids (``tokenizer.py``), and maps that mode to vLLM's HF renderer. vLLM's
default tokenizer mode loads the tokenizer of the checkpoint without them.

Every registration names its class by module path, so this function imports
nothing from the folder: the model and tokenizer modules load when vLLM first
uses them.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "SkyworkR1VChatModel"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: inspects or builds the model, so ``register()`` stays cheap.
FACTORY = "skywork_r1v_neuron.factory:SkyworkR1VChatModel"

#: The vLLM tokenizer mode of ``tokenizer.SkyworkR1VTokenizer``.
TOKENIZER_MODE = "skywork_r1v"

# vLLM picks the renderer by the tokenizer mode; this mode uses the HF one.
_RENDERER = ("vllm.renderers.hf", "HfRenderer")


def register_tokenizer_mode(module: str = "skywork_r1v_neuron.tokenizer") -> None:
    """Register :data:`TOKENIZER_MODE` with vLLM's tokenizer and renderer registries.

    Safe to call more than once.

    Args:
        module: The import path of ``tokenizer.py``. The installed package is
            ``skywork_r1v_neuron``; a test that loads ``src/`` by file location
            passes its own module name.
    """
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers import TokenizerRegistry

    tokenizer = (module, "SkyworkR1VTokenizer")
    if TokenizerRegistry.tokenizers.get(TOKENIZER_MODE) != tokenizer:
        TokenizerRegistry.register(TOKENIZER_MODE, *tokenizer)
    if RENDERER_REGISTRY.renderers.get(TOKENIZER_MODE) != _RENDERER:
        RENDERER_REGISTRY.register(TOKENIZER_MODE, *_RENDERER)


def register() -> None:
    """Register the model and the tokenizer mode with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
    register_tokenizer_mode()
