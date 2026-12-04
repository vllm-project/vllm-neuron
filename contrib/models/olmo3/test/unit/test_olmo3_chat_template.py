# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tests of the folder's ``chat_template.jinja`` (CPU, no download).

At startup, ``vllm serve`` (vLLM 0.32.0) renders the chat template once for
its ``/v1/messages`` endpoint, with a [system, user, system, user]
conversation and no ``tools`` variable
(``AnthropicServingMessages._detect_merge_inline_system``). It catches only
``jinja2.TemplateError``. The checkpoint's template calls ``tools | tojson``
on the undefined value, which raises a ``TypeError``, and the server exits.
``chat_template.jinja`` is the checkpoint's template with the two ``tools``
checks extended to an undefined ``tools``; the serve commands pass it with
``--chat-template``.

1. ``test_template_is_checkpoint_template_with_two_edits``: removing the
   header comment and undoing the two edits gives the checkpoint's
   ``chat_template.jinja`` at the pinned revision (SHA-256).
2. ``test_template_renders_like_checkpoint_template``: both templates give
   the same text for 5 conversations (including a tool call and a tool
   result), with ``tools=None`` and with a tool list, with and without the
   generation prompt: 20 renders.
3. ``test_template_passes_vllm_startup_render``: vLLM's startup render raises
   ``TypeError`` on the checkpoint's template and accepts this one.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        contrib/models/olmo3/test/unit/test_olmo3_chat_template.py -v
"""

import hashlib
from pathlib import Path

import pytest

TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "chat_template.jinja"

# SHA-256 of chat_template.jinja in allenai/Olmo-3-7B-Instruct at revision
# 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc.
CHECKPOINT_TEMPLATE_SHA256 = (
    "f5186d42d99c8a0445d37fd8a6c7ccf07fe3e24a29ce622d8bd245da9507b12b"
)

# (checkpoint text, text in this folder's template)
EDITS = (
    (
        "{%- if tools is none -%}",
        "{%- if tools is not defined or tools is none -%}",
    ),
    (
        "{%- if tools is not none -%}",
        "{%- if tools is defined and tools is not none -%}",
    ),
)

# The tokenizer's bos_token and eos_token.
SPECIAL_TOKENS = {"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]

CONVERSATIONS = {
    "user": [{"role": "user", "content": "Hi"}],
    "system_user": [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Hi"},
    ],
    "multi_turn": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": "How are you?"},
    ],
    "inline_system": [
        {"role": "system", "content": "t"},
        {"role": "user", "content": "t"},
        {"role": "system", "content": "t"},
        {"role": "user", "content": "t"},
    ],
    "tool_call": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    },
                }
            ],
        },
        {"role": "tool", "content": "Sunny, 21 C."},
    ],
}


def _folder_template() -> str:
    return TEMPLATE_PATH.read_text()


def _checkpoint_template() -> str:
    """Rebuild the checkpoint's template from the folder's template."""
    text = _folder_template()
    assert text.startswith("{#-"), "The template must start with its header comment."
    body = text[text.index("-#}\n") + len("-#}\n") :].removesuffix("\n")
    for original, edited in EDITS:
        assert body.count(edited) == 1, f"{edited!r} must occur exactly once."
        body = body.replace(edited, original)
    return body


def test_template_is_checkpoint_template_with_two_edits():
    digest = hashlib.sha256(_checkpoint_template().encode()).hexdigest()
    assert digest == CHECKPOINT_TEMPLATE_SHA256


@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
def test_template_renders_like_checkpoint_template(name):
    from transformers.utils.chat_template_utils import render_jinja_template

    def render(template, tools, add_generation_prompt):
        rendered, _ = render_jinja_template(
            conversations=[CONVERSATIONS[name]],
            tools=tools,
            chat_template=template,
            add_generation_prompt=add_generation_prompt,
            **SPECIAL_TOKENS,
        )
        return rendered[0]

    checkpoint, folder = _checkpoint_template(), _folder_template()
    for tools in (None, TOOLS):
        for add_generation_prompt in (False, True):
            expected = render(checkpoint, tools, add_generation_prompt)
            assert render(folder, tools, add_generation_prompt) == expected, (
                f"{name}, tools={tools is not None}, "
                f"add_generation_prompt={add_generation_prompt}"
            )


def test_template_passes_vllm_startup_render():
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
    from vllm.renderers.chat_utils import load_chat_template

    detect = AnthropicServingMessages._detect_merge_inline_system
    with pytest.raises(TypeError, match="Undefined is not JSON serializable"):
        detect(_checkpoint_template())
    # False: the template accepts system messages after the first turn.
    assert detect(load_chat_template(str(TEMPLATE_PATH))) is False
