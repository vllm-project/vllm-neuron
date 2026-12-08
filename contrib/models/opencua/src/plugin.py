# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``OpenCUAForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

vLLM ships its own class for ``OpenCUAForConditionalGeneration``. This
registration replaces it with the text decoder of this folder. It also adds
the tokenizer mode ``opencua`` (``tokenizer.py``), which loads the
checkpoint's tokenizer on transformers 5.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "OpenCUAForConditionalGeneration"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: builds the model, so ``register()`` stays cheap.
FACTORY = "opencua_neuron.factory:OpenCUAForConditionalGeneration"

#: The vLLM tokenizer mode, and the module and class that implement it. The
#: string is the same as ``tokenizer.TOKENIZER_MODE``; this module does not
#: import ``tokenizer.py``, so ``register()`` stays cheap.
TOKENIZER_MODE = "opencua"
TOKENIZER_MODULE = "opencua_neuron.tokenizer"
TOKENIZER_CLASS = "OpenCUATokenizer"
#: The renderer of the tokenizer mode: vLLM's HF renderer (chat template).
RENDERER = ("vllm.renderers.hf", "HfRenderer")


def register_tokenizer_mode(module: str = TOKENIZER_MODULE) -> None:
    """Register the tokenizer mode ``opencua`` and its renderer with vLLM.

    Both registries keep the module and the class by name and import them
    when a tokenizer of the mode is first loaded. A second call with the same
    names changes nothing.

    Args:
        module: The module of ``OpenCUATokenizer``. The tests pass the name
            under which they load ``src/tokenizer.py``.
    """
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    entry = (module, TOKENIZER_CLASS)
    if TokenizerRegistry.tokenizers.get(TOKENIZER_MODE) != entry:
        TokenizerRegistry.register(TOKENIZER_MODE, *entry)
    if RENDERER_REGISTRY.renderers.get(TOKENIZER_MODE) != RENDERER:
        RENDERER_REGISTRY.register(TOKENIZER_MODE, *RENDERER)


def register() -> None:
    """Register the model and the tokenizer mode with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
    register_tokenizer_mode()
