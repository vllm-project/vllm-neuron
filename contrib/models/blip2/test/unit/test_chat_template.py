# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of ``chat_template.jinja``, the chat template of the README's
``vllm serve`` command.

The checkpoint has no chat template. ``chat_template.jinja`` renders a user
turn as ``Question: <text> Answer:``, the BLIP-2 question-answer prompt, after
the BOS token: a chat request adds no special tokens to the rendered prompt
unless it sets ``add_special_tokens``.

These tests check:

1. The text that the template renders for one turn and for several turns.
2. vLLM's server chat path (``OnlineRenderer.render_chat`` of a
   ``ChatCompletionRequest``, the preprocessing of ``/v1/chat/completions``)
   gives, with this template, the prompt tokens of the same question as a
   text prompt of the offline API: the image tokens, one BOS, then the text.
   vLLM's own fallback template for ``blip-2`` renders the same text without
   the BOS.

The tiny checkpoint of ``test/blip2_reference.py`` gives the tokenizer, the
processor and the config, so the tests download nothing.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/blip2/test/unit/test_chat_template.py -v
"""

import asyncio
import base64
import importlib.util
import io
import pathlib
import sys

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_blip2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("blip2_reference")

FOLDER = pathlib.Path(__file__).resolve().parents[2]
TEMPLATE = FOLDER / "chat_template.jinja"
#: Words of the tiny vocabulary. "Question:" and "Answer:" are unknown words
#: there, which is enough to compare the token layouts.
QUESTION = "w5 w6 w7"


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return _reference.save_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_blip2_chat"))
    )


@pytest.fixture
def restore_registry():
    """Restore vLLM's registry entry of the architecture after the test."""
    from vllm import ModelRegistry

    arch = _reference.ARCHITECTURE
    saved = ModelRegistry.models.get(arch)
    yield arch
    if saved is None:
        ModelRegistry.models.pop(arch, None)
    else:
        ModelRegistry.models[arch] = saved


def test_template_renders_question_answer_turns(tiny_checkpoint):
    """One user turn gives "Question: <text> Answer:" after the BOS token."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_checkpoint)
    template = TEMPLATE.read_text()

    def render(messages):
        return tokenizer.apply_chat_template(
            messages,
            chat_template=template,
            tokenize=False,
            add_generation_prompt=True,
        )

    assert tokenizer.bos_token == "</s>"
    assert render([{"role": "user", "content": "What is this?"}]) == (
        "</s>Question: What is this? Answer:"
    )
    assert render(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is this?"},
            {"role": "assistant", "content": "a cat"},
            {"role": "user", "content": "What color is it?"},
        ]
    ) == (
        "</s>Question: What is this? Answer: a cat Question: What color is it? Answer:"
    )


def _png_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _render_chat_requests(model_dir: str, chat_template: str | None):
    """Prompt tokens of a text and an image chat request, as the server renders them."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.renderers import renderer_from_config
    from vllm.renderers.online_renderer import OnlineRenderer

    vllm_config = EngineArgs(
        model=model_dir,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 1},
    ).create_engine_config()
    online = OnlineRenderer(
        vllm_config.model_config,
        renderer_from_config(vllm_config),
        request_logger=None,
        chat_template=chat_template,
        chat_template_content_format="auto",
    )
    image_url = _png_data_url(_reference.make_image())
    requests = [
        [{"role": "user", "content": QUESTION}],
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": QUESTION},
                ],
            }
        ],
    ]
    ids = []
    for messages in requests:
        request = ChatCompletionRequest(
            model=model_dir, messages=messages, max_tokens=8, temperature=0.0
        )
        assert request.add_special_tokens is False
        result = asyncio.run(online.render_chat(request))
        assert isinstance(result, tuple), result
        _, (engine_input,) = result
        ids.append(list(engine_input["prompt_token_ids"]))
    return ids


def test_server_chat_prompt_matches_the_offline_prompt(
    tiny_checkpoint, restore_registry
):
    """With the template, a chat request gets the offline prompt tokens."""
    from transformers import AutoTokenizer
    from vllm import ModelRegistry
    from vllm.renderers.chat_utils import load_chat_template

    ModelRegistry.register_model(
        restore_registry, _local_src.load().Blip2ForConditionalGeneration
    )
    tokenizer = AutoTokenizer.from_pretrained(tiny_checkpoint)
    # A text prompt of the offline API: the tokenizer adds the BOS token.
    text_ids = tokenizer(f"Question: {QUESTION} Answer:")["input_ids"]
    assert text_ids[0] == _reference.BOS_TOKEN_ID
    assert text_ids.count(_reference.BOS_TOKEN_ID) == 1
    image_ids = _reference.expand_prompt(
        text_ids,
        num_query_tokens=_reference.TINY_NUM_QUERY_TOKENS,
        image_token_id=_reference.TINY_IMAGE_TOKEN_ID,
    )

    served = _render_chat_requests(tiny_checkpoint, load_chat_template(str(TEMPLATE)))
    assert served == [text_ids, image_ids]

    # vLLM's fallback template for blip-2 renders the same text without BOS.
    fallback = _render_chat_requests(tiny_checkpoint, None)
    n_query = _reference.TINY_NUM_QUERY_TOKENS
    assert fallback == [text_ids[1:], image_ids[:n_query] + image_ids[n_query + 1 :]]
