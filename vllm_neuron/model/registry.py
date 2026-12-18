# SPDX-License-Identifier: Apache-2.0
import logging
import os

from .llama3 import LlamaForCausalLM
from .gpt_oss import GptOssForCausalLM
from .llama3 import Eagle3LlamaForCausalLM, PEagleLlamaForCausalLM
from .qwen3 import DFlashQwen3ForCausalLM, Qwen3ForCausalLM
from .qwen3_vl import Qwen3VLForConditionalGeneration
from .qwen3_asr import Qwen3ASRForConditionalGeneration

logger = logging.getLogger(__name__)

TRANSFORMERS_BACKEND = "vllm_neuron.model.transformers:TransformersForCausalLM"


def get_models() -> list[tuple[str, type | str]]:
    """Return a list of available model classes.

    Returns:
        list[tuple[str, type | str]]: A list of tuples containing model names and their corresponding classes.
            Each tuple contains (model_name, model_class) where:
            - model_name (str): The string identifier for the model, compatible with Hugging Face transformers architecture
            - model_class (type | str): The actual model class implementation, or its
              ``"module:Class"`` path for a class that vLLM imports when it is used
    """
    models = [
        ("LlamaForCausalLM", LlamaForCausalLM),
        ("GptOssForCausalLM", GptOssForCausalLM),
        ("Eagle3LlamaForCausalLM", Eagle3LlamaForCausalLM),
        ("PEagleLlamaForCausalLM", PEagleLlamaForCausalLM),
        ("DFlashDraftModel", DFlashQwen3ForCausalLM),
        ("Qwen3ForCausalLM", Qwen3ForCausalLM),
        ("Qwen3VLForConditionalGeneration", Qwen3VLForConditionalGeneration),
        ("Qwen3ASRForConditionalGeneration", Qwen3ASRForConditionalGeneration),
        # Transformers modeling backend: what vLLM resolves to with
        # --model-impl transformers, for dense and mixture-of-experts models
        # alike (and on its own for some architectures; see resolve_model_cls).
        # Registered by path: importing it changes global registries of
        # transformers, which only the processes that use it need.
        ("TransformersForCausalLM", TRANSFORMERS_BACKEND),
        ("TransformersMoEForCausalLM", TRANSFORMERS_BACKEND),
    ]

    # SyntheticNeuronModel is a testing-only model that replaces real neural
    # network computation with deterministic KV cache fill/verify. Useful for
    # validating infrastructure (KV transfer, sharding, block management)
    # without requiring model weights or compilation.
    # Not for production inference — gated to avoid exposing to customers.
    if os.environ.get("VLLM_NEURON_SYNTHETIC_MODEL") == "1":
        from .synthetic import SyntheticNeuronModel
        from .synthetic.hybrid import (
            SyntheticHybridMTPNeuronModel,
            SyntheticHybridNeuronModel,
        )
        from .synthetic.synthetic_stacked import SyntheticStackedNeuronModel

        models.append(("SyntheticNeuronModel", SyntheticNeuronModel))
        # SyntheticStackedNeuronModel — synthetic subclass with the GK stacked-KV
        # layout, for the non-GK-prefill -> GK-decode KV-cache adaptor DI test.
        models.append(("SyntheticStackedNeuronModel", SyntheticStackedNeuronModel))
        # SyntheticHybridNeuronModel is a Kimi-like hybrid (recurrent + attention)
        # test model. Its output is an exact function of the request history, so
        # the tests of the recurrent cache compare each token with a CPU reference.
        # SyntheticHybridMTPNeuronModel is its MTP draft.
        models.append(("SyntheticHybridNeuronModel", SyntheticHybridNeuronModel))
        models.append(("SyntheticHybridMTPNeuronModel", SyntheticHybridMTPNeuronModel))

    return models


def resolve_model_cls(model_config) -> type:
    """Resolve the class that runs ``model_config`` on Neuron.

    The Transformers modeling backend is opt-in: it serves a decoder model only
    with ``--model-impl transformers``, whichever class vLLM resolves the
    architecture to then (vLLM Neuron's, or a GPU one such as vLLM's multimodal
    Transformers class). Without the option, an architecture that vLLM Neuron
    has no implementation of is refused, with a pointer to the option: vLLM
    resolves it to its own (GPU) model class, which the Neuron runners cannot
    run, or for some architectures to its Transformers modeling backend.
    """
    from vllm import ModelRegistry

    model_cls, arch = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    if model_config.runner_type != "generate":
        return model_cls
    if model_config.model_impl == "transformers":
        from .transformers import TransformersForCausalLM

        logger.info(
            "Serving %s with the Transformers modeling backend",
            model_config.architecture,
        )
        return TransformersForCausalLM
    if hasattr(model_cls, "from_configs") and not arch.startswith("Transformers"):
        return model_cls
    raise ValueError(
        f"vLLM Neuron has no implementation of {model_config.architecture}. The "
        "experimental Transformers modeling backend may serve it: pass "
        "--model-impl transformers."
    )
