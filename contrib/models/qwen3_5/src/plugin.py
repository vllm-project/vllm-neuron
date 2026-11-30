# SPDX-License-Identifier: Apache-2.0
"""Register the dense Qwen3.5 architecture with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml``), so
vLLM runs it in every process it starts, also under ``vllm serve``.
"""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Qwen3_5ForConditionalGeneration",
        "qwen3_5.factory:Qwen3_5ForConditionalGeneration",
    )
