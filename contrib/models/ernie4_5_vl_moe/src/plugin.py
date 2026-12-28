# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Register the Neuron ``Ernie4_5_VLMoeForConditionalGeneration`` with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the
folder above), so vLLM runs it in every process it starts: the front end, the
engine core, each Neuron worker, and ``vllm serve``. Registering only from a
user script is not enough, because the engine core and the workers are
separate processes.

``register()`` does three things:

- It registers the factory for the checkpoint architecture. vLLM ships its
  own multimodal class for ``Ernie4_5_VLMoeForConditionalGeneration``; this
  registration replaces it with the text decoder of this folder.
- It registers the tokenizer mode ``ernie4_5_vl`` (``--tokenizer-mode
  ernie4_5_vl``), which loads the SentencePiece tokenizer of ``tokenizer.py``.
- It registers the same mode with vLLM's renderer registry. vLLM builds the
  renderer (prompt and chat rendering, tokenization) of an engine from the
  tokenizer mode, and has no renderer for a mode it does not ship. The mode
  uses vLLM's ``HfRenderer``, the renderer of the ``hf`` mode, because
  ``Ernie4_5_VLTokenizer`` is a transformers ``PreTrainedTokenizer``.
"""

#: The architecture string in the checkpoint's ``config.json``.
ARCHITECTURE = "Ernie4_5_VLMoeForConditionalGeneration"
#: The factory class, as ``"<module>:<class>"``. vLLM imports it only when it
#: builds the model, so ``register()`` stays cheap.
FACTORY = "ernie4_5_vl_moe_neuron.factory:Ernie4_5_VLMoeForConditionalGeneration"
#: The tokenizer mode, and the module and class that vLLM loads for it.
TOKENIZER_MODE = "ernie4_5_vl"
TOKENIZER_MODULE = "ernie4_5_vl_moe_neuron.tokenizer"
TOKENIZER_CLASS = "Ernie4_5_VLTokenizerLoader"
#: The renderer of the tokenizer mode: vLLM's own HF renderer.
RENDERER_MODULE = "vllm.renderers.hf"
RENDERER_CLASS = "HfRenderer"


def register_renderer() -> None:
    """Register the renderer of the ``ernie4_5_vl`` tokenizer mode.

    Safe to call more than once.
    """
    from vllm.renderers.registry import RENDERER_REGISTRY

    if RENDERER_REGISTRY.renderers.get(TOKENIZER_MODE) != (
        RENDERER_MODULE,
        RENDERER_CLASS,
    ):
        RENDERER_REGISTRY.register(TOKENIZER_MODE, RENDERER_MODULE, RENDERER_CLASS)


def register() -> None:
    """Register the model, the tokenizer mode and its renderer with vLLM.

    Safe to call more than once.
    """
    from vllm import ModelRegistry
    from vllm.tokenizers import TokenizerRegistry

    ModelRegistry.register_model(ARCHITECTURE, FACTORY)
    if TokenizerRegistry.tokenizers.get(TOKENIZER_MODE) != (
        TOKENIZER_MODULE,
        TOKENIZER_CLASS,
    ):
        TokenizerRegistry.register(TOKENIZER_MODE, TOKENIZER_MODULE, TOKENIZER_CLASS)
    register_renderer()
