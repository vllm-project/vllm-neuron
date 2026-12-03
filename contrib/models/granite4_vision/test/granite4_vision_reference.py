# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HuggingFace reference model loader for the Granite 4 Vision logit goldens.

``get_cached_reference_goldens`` decodes the reference with its own loop
(``generate_reference_logits`` and ``generate_teacher_forced_logits`` in
``vllm_neuron/accuracy/goldens/reference_logits.py``): a prefill with
``use_cache=True`` and no cache, then one step per token that passes the
``past_key_values`` of the previous step back in.

``Granite4VisionTextModel.forward`` of transformers 5.17 does not create a
cache when it gets ``use_cache=True`` and no ``past_key_values``; HF
``generate()`` creates one before the first step. In the golden loop the
prefill therefore returns ``past_key_values=None``, and every decode step sees
only its own token, not the prompt. ``load_reference_model`` loads the same
HF model through the plugin's ``init_hf_model`` and gives the prefill a
``DynamicCache``, as ``generate()`` does. The model, its weights and its
arithmetic are unchanged.
"""

import torch

from vllm_neuron.accuracy.goldens.reference_model import init_hf_model


class CachedDecodeReference(torch.nn.Module):
    """Wrap an HF Granite 4 Vision model so that a prefill starts a KV cache.

    Args:
        model: The HF ``Granite4VisionForConditionalGeneration``.

    Example:
        >>> ref = CachedDecodeReference(hf_model)  # doctest: +SKIP
        >>> out = ref(input_ids, use_cache=True)  # doctest: +SKIP
        >>> out.past_key_values.get_seq_length()  # doctest: +SKIP
        6
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.config = model.config

    def forward(self, input_ids, past_key_values=None, use_cache=None, **kwargs):
        if use_cache and past_key_values is None:
            from transformers import DynamicCache

            past_key_values = DynamicCache(config=self.config)
        return self.model(
            input_ids, past_key_values=past_key_values, use_cache=use_cache, **kwargs
        )


def load_reference_model(model_checkpoint: str, dtype: torch.dtype, config=None):
    """The ``model_loader`` of ``get_cached_reference_goldens`` for this model.

    Args:
        model_checkpoint: A local checkpoint directory or a Hub id.
        dtype: The dtype of the reference pass (FP32 or BF16).
        config: Optional config override, forwarded to ``init_hf_model``.

    Returns:
        The HF model in eval mode, wrapped in ``CachedDecodeReference``.
    """
    model = init_hf_model(model_checkpoint, dtype, config=config)
    return CachedDecodeReference(model).eval()
