# SPDX-License-Identifier: Apache-2.0
"""Register Ministral 3 with vLLM Neuron.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the folder above), so vLLM calls
:func:`register` in every process it starts: the API server, the engine core and each Neuron worker. It:

1. Adds ``Mistral3ForConditionalGeneration`` and ``Ministral3ForCausalLM`` to vLLM Neuron's model list
   (``vllm_neuron.model.registry.get_models``). The worker registers every listed model with vLLM at startup, and the
   platform and runner size the on-device encoder cache from the listed class.
2. Resolves ``--config-format auto`` to ``hf`` for these repositories. They ship both an HF ``config.json`` and a
   Mistral-native ``params.json``; for a ``mistralai/...`` id vLLM's ``auto`` picks ``params.json``, which maps the
   repo to ``PixtralForConditionalGeneration`` instead of the architecture registered here. An explicit
   ``--config-format`` is left alone.
3. EAGLE-3 with this multimodal target: the plugin's drafter reads ``hf_config.num_hidden_layers``, which the
   ``mistral3`` wrapper config keeps under ``text_config``. The drafter load sees the text config's value.
4. Installs the Ministral 3 image processor (:mod:`.processing`, ``--tokenizer-mode mistral`` support) on the model
   class the multimodal registry looks up, in every process.

Kept import-light: vLLM imports this module in every process at startup.
"""

ARCHITECTURES = ("Mistral3ForConditionalGeneration", "Ministral3ForCausalLM")


def _extend_neuron_model_list() -> None:
    from vllm_neuron.model import registry

    if getattr(registry.get_models, "_ministral3", False):
        return
    original = registry.get_models

    def get_models():
        from .factory import Ministral3ForCausalLM

        models = [m for m in original() if m[0] not in ARCHITECTURES]
        return models + [(arch, Ministral3ForCausalLM) for arch in ARCHITECTURES]

    get_models._ministral3 = True  # type: ignore[attr-defined]
    registry.get_models = get_models


def _hf_config_architectures(model: str, revision) -> list[str]:
    """``architectures`` of the repo's ``config.json`` (local dir, HF cache or hub), [] if unavailable."""
    import json
    import os

    try:
        if os.path.isdir(model):
            path = os.path.join(model, "config.json")
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(model, "config.json", revision=revision)
        with open(path) as f:
            return list(json.load(f).get("architectures") or [])
    except Exception:  # noqa: BLE001 - no config.json / offline: keep vLLM's choice
        return []


def _patch_auto_config_format() -> None:
    from vllm.config import ModelConfig

    original = ModelConfig.__post_init__
    if getattr(original, "_ministral3_cfg_fmt", False):
        return

    def __post_init__(self, *args, **kwargs):
        if str(getattr(self, "config_format", "auto")) in ("auto", "ConfigFormat.AUTO"):
            model = self.hf_config_path or self.model
            archs = _hf_config_architectures(str(model), getattr(self, "revision", None))
            if set(ARCHITECTURES).intersection(archs):
                self.config_format = "hf"
        return original(self, *args, **kwargs)

    __post_init__._ministral3_cfg_fmt = True  # type: ignore[attr-defined]
    ModelConfig.__post_init__ = __post_init__


def _patch_eagle_target_layers() -> None:
    try:
        from vllm_neuron.vllm.spec_decode.eagle import EagleProposer
    except Exception:  # noqa: BLE001 - spec decode not importable in this process
        return
    original = EagleProposer.load_model
    if getattr(original, "_ministral3", False):
        return

    def load_model(self, *args, **kwargs):
        hf = self.vllm_config.model_config.hf_config
        text = getattr(hf, "text_config", None)
        if getattr(hf, "model_type", None) == "mistral3" and text is not None and not hasattr(hf, "num_hidden_layers"):
            hf.num_hidden_layers = text.num_hidden_layers
        draft_rp = getattr(getattr(self, "draft_model_config", None), "hf_config", None)
        draft_rp = getattr(draft_rp, "rope_parameters", None) or {}
        if draft_rp.get("rope_type") == "yarn" or draft_rp.get("type") == "yarn":
            # The drafter of a Ministral 3 target uses the target's YaRN table. The Llama 3 rotary of the EAGLE-3
            # model rejects YaRN, so build the drafter with the Ministral 3 rotary.
            from .model import eagle3_yarn_scope

            with eagle3_yarn_scope():
                return original(self, *args, **kwargs)
        return original(self, *args, **kwargs)

    load_model._ministral3 = True  # type: ignore[attr-defined]
    EagleProposer.load_model = load_model


def _patch_processor() -> None:
    """Use the Ministral 3 processor (``--tokenizer-mode mistral`` support) for these architectures.

    The API server and the engine core resolve vLLM's own model class, the worker resolves ours. Install the
    processor on whichever class the multimodal registry looks up (as the plugin does for Qwen3-VL).
    """
    from vllm.multimodal.registry import MultiModalRegistry

    original = MultiModalRegistry._get_model_cls
    if getattr(original, "_ministral3", False):
        return

    def _get_model_cls(self, model_config):
        model_cls = original(self, model_config)
        archs = getattr(model_config, "architectures", None) or []
        if set(ARCHITECTURES).intersection(archs) and not getattr(model_cls, "_ministral3_processor", False):
            from .processing import install_processor

            install_processor(model_cls)
            model_cls._ministral3_processor = True
        return model_cls

    _get_model_cls._ministral3 = True  # type: ignore[attr-defined]
    MultiModalRegistry._get_model_cls = _get_model_cls


def register() -> None:
    """Make Ministral 3 available to vLLM Neuron. Safe to call more than once."""
    _extend_neuron_model_list()
    _patch_auto_config_format()
    _patch_eagle_target_layers()
    _patch_processor()
