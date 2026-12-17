# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HF config class of the tiny ZDTaichu5.0 checkpoint of the CPU tests.

transformers has no ``zdtaichu5_0`` config, and the checkpoint config is
remote code. ``zdtaichu_test_utils`` copies this file into the tiny checkpoint
directory, and the ``auto_map`` of its ``config.json`` points at it, so the
tests load the tiny checkpoint with ``trust_remote_code=True`` and no
download, as vLLM loads the real one. The class keeps what vLLM and the model
read from the wrapper config: the text decoder config in ``llm_config``
(a transformers ``Qwen3_5TextConfig``), which ``get_text_config`` returns.
"""

from transformers import PretrainedConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig


class ZDTaichu5_0_Config(PretrainedConfig):
    model_type = "zdtaichu5_0"
    sub_configs = {"llm_config": Qwen3_5TextConfig}

    def __init__(self, llm_config=None, **kwargs) -> None:
        if isinstance(llm_config, dict):
            llm_config = Qwen3_5TextConfig(**llm_config)
        self.llm_config = llm_config if llm_config is not None else Qwen3_5TextConfig()
        kwargs.setdefault("tie_word_embeddings", self.llm_config.tie_word_embeddings)
        super().__init__(**kwargs)

    def get_text_config(self, decoder=False, encoder=False):
        return self.llm_config
