# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HF config class of the tiny BailingMoeV3 checkpoint of the CPU tests.

transformers has no ``bailing_hybrid`` config, and the checkpoint config is
remote code. ``bailing_moe_v3_test_utils`` copies this file into the tiny
checkpoint directory, and the ``auto_map`` of its ``config.json`` points at
it, so the tests load the tiny checkpoint with ``trust_remote_code=True`` and
no download, as vLLM loads the real one. The class keeps every field of
``config.json`` as an attribute.
"""

from transformers import PretrainedConfig


class BailingMoeV3Config(PretrainedConfig):
    model_type = "bailing_hybrid"

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
