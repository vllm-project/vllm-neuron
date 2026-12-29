# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini (text, and images with an ``encoder_neuron_config``) for vLLM Neuron (contrib model).

``register()`` makes the model available without changing the plugin: it registers the factory with vLLM's
``ModelRegistry`` for ``Inkling2LoopForConditionalGeneration`` (overriding vLLM's GPU class, as vLLM Neuron does for its
own models) and adds it to vLLM Neuron's model list. ``pip install -e contrib/models/inkling2`` adds a
``vllm.general_plugins`` entry point, so vLLM calls ``register()`` in every process. It also adds the architecture to
Model Runner V2's multimodal list and serves text only when no ``encoder_neuron_config`` is given.
"""

import logging

ARCHS = ("Inkling2LoopForConditionalGeneration",)
IMPL = "inkling2_neuron.factory:Inkling2ForConditionalGeneration"
#: ``state_mode="swa_state"`` (hybrid KV + recurrent conv state), selected with
#: ``--hf-overrides '{"architectures": ["Inkling2SwaStateForCausalLM"]}'``
SWA_ARCHS = ("Inkling2SwaStateForCausalLM",)
SWA_IMPL = "inkling2_neuron.factory:Inkling2SwaStateForCausalLM"


class _DropOverwriteWarning(logging.Filter):
    def filter(self, record):
        return not any(arch in record.getMessage() for arch in ARCHS)


def _extend_neuron_model_list() -> None:
    from vllm_neuron.model import registry

    if getattr(registry.get_models, "_inkling2", False):
        return
    original = registry.get_models

    def get_models():
        from .factory import Inkling2ForConditionalGeneration

        from .factory import Inkling2SwaStateForCausalLM

        models = [m for m in original() if m[0] not in ARCHS + SWA_ARCHS]
        return (models + [(arch, Inkling2ForConditionalGeneration) for arch in ARCHS]
                + [(arch, Inkling2SwaStateForCausalLM) for arch in SWA_ARCHS])

    get_models._inkling2 = True  # type: ignore[attr-defined]
    registry.get_models = get_models


def _allow_v2_multimodal() -> None:
    """Let Neuron Model Runner V2 serve this multimodal architecture (it refuses one not in its list). The policy
    reads the module-level set at call time. The MoE default (V1 unless ``VLLM_USE_V2_MODEL_RUNNER=1``) is kept."""
    from vllm_neuron.vllm import model_runner_v2_policy as policy

    if not set(ARCHS + SWA_ARCHS) <= policy.V2_MULTIMODAL_ARCHITECTURES:
        policy.V2_MULTIMODAL_ARCHITECTURES = policy.V2_MULTIMODAL_ARCHITECTURES | frozenset(ARCHS + SWA_ARCHS)


def _text_only_without_encoder_config() -> None:
    """Serve text only unless ``additional_config`` has an ``encoder_neuron_config``.

    The checkpoint has a ``vision_config``, so vLLM treats the model as multimodal and the platform would generate an
    encoder config by itself. Without the user's ``encoder_neuron_config`` the engine is set language-model-only
    instead (as ``--language-model-only``): no vision tower, encoder graph or encoder cache, the text path unchanged.
    """
    from vllm_neuron.vllm.platform import NeuronPlatform

    original = NeuronPlatform.check_and_update_config.__func__
    if getattr(original, "_inkling2", False):
        return

    def check_and_update_config(cls, vllm_config):
        model_config = getattr(vllm_config, "model_config", None)
        mm = getattr(model_config, "multimodal_config", None)
        archs = getattr(getattr(model_config, "hf_config", None), "architectures", None) or []
        additional = vllm_config.additional_config if isinstance(vllm_config.additional_config, dict) else {}
        if (mm is not None and set(ARCHS + SWA_ARCHS).intersection(archs) and not mm.language_model_only
                and not additional.get("encoder_neuron_config") and not additional.get("vision_neuron_config")):
            logging.getLogger(__name__).info(
                "Inkling 2: no encoder_neuron_config in additional_config, serving text only (no vision tower).")
            mm.language_model_only = True
        return original(cls, vllm_config)

    check_and_update_config._inkling2 = True  # type: ignore[attr-defined]
    NeuronPlatform.check_and_update_config = classmethod(check_and_update_config)


def register() -> None:
    """Make Inkling 2 available to vLLM Neuron. Safe to call more than once."""
    from vllm import ModelRegistry

    from .config import register_hf_configs

    # the image's transformers predates inkling2_loop: register the config classes vLLM needs to read config.json
    register_hf_configs()

    log = logging.getLogger("vllm.model_executor.models.registry")
    quiet = _DropOverwriteWarning()
    log.addFilter(quiet)
    try:
        for arch in ARCHS:
            ModelRegistry.register_model(arch, IMPL)
        for arch in SWA_ARCHS:
            ModelRegistry.register_model(arch, SWA_IMPL)
    finally:
        log.removeFilter(quiet)
    _extend_neuron_model_list()
    _allow_v2_multimodal()
    _text_only_without_encoder_config()


__all__ = ["ARCHS", "SWA_ARCHS", "register"]
