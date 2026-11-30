# SPDX-License-Identifier: Apache-2.0
"""Use the Neuron Qwen3-VL processor in every process.

The plugin registers its model classes only in the worker
(``NeuronWorker.__init__``). The API server, the EPD Router and the engine core
resolve the upstream ``Qwen3VLForConditionalGeneration`` class, so they would
use the upstream processor. This patch wraps the multimodal registry's model
class lookup. When the lookup returns a Qwen3-VL class, the patch installs the
Neuron processor and processing info on it (see
``vllm_neuron.model.qwen3_vl.processing``). All processes then shard long
videos the same way and report the same per-item token limit, which the
encoder cache size depends on.

The patch is lazy: it imports the Neuron processor only when a Qwen3-VL model
is looked up.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_QWEN3_VL_CLASS_NAME = "Qwen3VLForConditionalGeneration"


def apply_qwen3_vl_processor_patch() -> None:
    """Wrap ``MultiModalRegistry._get_model_cls`` one time.

    Example:
        >>> apply_qwen3_vl_processor_patch()
    """
    from vllm.multimodal.registry import MultiModalRegistry

    original = MultiModalRegistry._get_model_cls
    if getattr(original, "_neuron_qwen3_vl_patch", False):
        return

    def _get_model_cls(self, model_config):
        model_cls = original(self, model_config)
        if model_cls.__name__ == _QWEN3_VL_CLASS_NAME:
            from vllm_neuron.model.qwen3_vl.processing import (
                install_neuron_processor,
            )

            install_neuron_processor(model_cls)
        return model_cls

    _get_model_cls._neuron_qwen3_vl_patch = True  # type: ignore[attr-defined]
    MultiModalRegistry._get_model_cls = _get_model_cls  # type: ignore[method-assign]
    logger.debug("Patched MultiModalRegistry._get_model_cls for Qwen3-VL")
