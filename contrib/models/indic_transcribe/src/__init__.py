# SPDX-License-Identifier: Apache-2.0
"""IndicCanary (Canary-style encoder-decoder speech recognition) for vLLM Neuron.

``register()`` is the ``vllm.general_plugins`` entry point in
``pyproject.toml``: after ``pip install -e contrib/models/indic_transcribe``, vLLM
calls it in every process. See contrib/README.md, "Option 3".

The package exports the factory class ``IndicCanaryForConditionalGeneration``.
It is imported on first access, so importing the package (and ``register()``)
stays cheap.
"""

# The architecture string in the checkpoint's config.json, and the factory class
# as "<package>.<module>:<class>". vLLM imports the class only when it builds
# the model.
ARCH = "IndicCanaryForConditionalGeneration"
IMPL = "indic_transcribe_neuron.factory:IndicCanaryForConditionalGeneration"


def register() -> None:
    """Register the HF config class and the model with vLLM. Safe to call more than once."""
    from vllm import ModelRegistry

    from .hf_config import register_hf_configs

    register_hf_configs()
    ModelRegistry.register_model(ARCH, IMPL)


def __getattr__(name):
    if name == "IndicCanaryForConditionalGeneration":
        from .factory import IndicCanaryForConditionalGeneration

        return IndicCanaryForConditionalGeneration
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["ARCH", "IMPL", "IndicCanaryForConditionalGeneration", "register"]
