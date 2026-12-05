# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Tokenizer of the ERNIE 4.5 VL MoE contrib model. CPU only.

``src/tokenizer.py`` holds a tokenizer adapted from the class
``Ernie4_5_VLTokenizer`` of the checkpoint file ``processing_ernie4_5_vl.py``,
because that file imports ``decord`` and does not load without it. These
tests check:

1. The tokenizer of ``src/`` gives the same token ids, decoded text,
   vocabulary and special tokens as the checkpoint's own class, which the test
   takes unchanged from the checkpoint file.
2. Every id of the LM head decodes: the SentencePiece pieces, the added
   tokens after them, and the padding rows past both, which decode to ``""``.
   The text of each id is the one that the ``tokenizers`` backend of
   transformers gives for the same files. vLLM's logprobs and incremental
   detokenizer paths decode these ids.
3. vLLM's ``get_tokenizer`` with ``tokenizer_mode="ernie4_5_vl"`` loads that
   tokenizer through ``Ernie4_5_VLTokenizerLoader``.

The tests read the tokenizer files of the pinned revision from
``ERNIE4_5_VL_CHECKPOINT_DIR``, or download them (no weights) from the
HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ernie4_5_vl_moe/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_ernie4_5_vl_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ernie4_5_vl_reference")

TEXTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
    "The capital of France is",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):\n    if n < 2:\n        return n",
    "  Leading spaces,\ttabs and\n\nnew lines.  ",
    "今天的天气很好，我们去公园散步吧。",
    "Ünïcödé — “quotes” and emoji 🙂",
    "<|begin_of_sentence|>User: hi<|end_of_sentence|>",
    "An image <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|> in text.",
    "<mask:1> <mask:7> </s> <s>",
]


@pytest.fixture(scope="module")
def tokenizers():
    """The checkpoint's own tokenizer class and the one of ``src/``."""
    config_dir = _reference.config_dir()
    checkpoint_cls = _reference.checkpoint_tokenizer_class(config_dir)
    ours_cls = _local_src.load("tokenizer").Ernie4_5_VLTokenizer
    return (
        checkpoint_cls.from_pretrained(config_dir),
        ours_cls.from_pretrained(config_dir),
    )


def test_tokenizer_matches_checkpoint_class(tokenizers):
    """Same ids, text, vocabulary and special tokens as the checkpoint class."""
    theirs, ours = tokenizers
    assert len(ours) == len(theirs)
    assert ours.vocab_size == theirs.vocab_size
    assert ours.get_vocab() == theirs.get_vocab()
    assert ours.all_special_tokens == theirs.all_special_tokens
    assert ours.all_special_ids == theirs.all_special_ids
    for name in ("bos", "eos", "pad", "unk", "cls", "sep", "mask"):
        assert getattr(ours, f"{name}_token_id") == getattr(
            theirs, f"{name}_token_id"
        ), name

    for text in TEXTS:
        ids = ours(text).input_ids
        assert ids == theirs(text).input_ids, text
        assert ours.encode(text) == theirs.encode(text), text
        assert ours.encode(text, add_special_tokens=False) == theirs.encode(
            text, add_special_tokens=False
        ), text
        for skip in (False, True):
            assert ours.decode(ids, skip_special_tokens=skip) == theirs.decode(
                ids, skip_special_tokens=skip
            ), text
        # The call that computes the input ids of the golden reference.
        golden = {"return_tensors": "pt", "padding": True, "truncation": True}
        assert (
            ours([text], **golden)["input_ids"].tolist()
            == theirs([text], **golden)["input_ids"].tolist()
        ), text

    # No BOS or EOS is added, and the image patch token is one id.
    ids = ours("An image <|IMAGE_PLACEHOLDER|>").input_ids
    assert ours.bos_token_id not in ids and ours.eos_token_id not in ids
    assert _reference.read_config_json()["im_patch_id"] in ids


def _lm_head_ids(tokenizer) -> tuple[int, int, int]:
    """Return the number of pieces, of all tokens, and of LM head rows."""
    num_pieces = tokenizer.sp_model.get_piece_size()
    num_tokens = len(tokenizer)
    lm_head_size = _reference.read_config_json()["vocab_size"]
    # The added tokens follow the pieces, and padding rows follow both.
    assert tokenizer.vocab_size == num_pieces < num_tokens < lm_head_size
    assert set(range(num_pieces, num_tokens)) <= set(tokenizer.added_tokens_decoder)
    return num_pieces, num_tokens, lm_head_size


def test_every_lm_head_id_decodes(tokenizers):
    """Ids at and past the SentencePiece vocabulary decode as in transformers."""
    from transformers import TokenizersBackend

    theirs, ours = tokenizers
    num_pieces, num_tokens, lm_head_size = _lm_head_ids(ours)
    padding = [num_tokens, num_tokens + 1, lm_head_size - 1]

    # Ids below len(): the pieces and the added tokens of the checkpoint class.
    for i in (0, 1, num_pieces - 1, num_pieces, num_pieces + 1, num_tokens - 1):
        assert ours.convert_ids_to_tokens(i) == theirs.convert_ids_to_tokens(i), i
        assert ours.decode([i]) == theirs.decode([i]), i
    # Padding rows are empty pieces with no text.
    assert ours.convert_ids_to_tokens(padding) == [""] * len(padding)
    for skip in (False, True):
        assert [ours.decode([i], skip_special_tokens=skip) for i in padding] == [
            ""
        ] * len(padding)

    # Each id of the LM head decodes to the text that the ``tokenizers``
    # backend of transformers gives for the same tokenizer files.
    backend = TokenizersBackend.from_pretrained(_reference.config_dir())
    mismatches = [
        i for i in range(lm_head_size) if ours.decode([i]) != backend.decode([i])
    ]
    assert not mismatches, mismatches[:10]

    # Padding ids inside a sequence add no text.
    ids = ours("The color of the sky is").input_ids
    assert ours.decode(ids[:2] + padding + ids[2:]) == theirs.decode(ids)


def test_vllm_decodes_every_lm_head_id():
    """vLLM's logprobs and detokenizer paths decode all LM head ids.

    With ``max_logprobs=-1`` and ``logprobs=config.vocab_size``, as in the
    integration test, vLLM's ``LogprobsProcessor`` decodes each id of the LM
    head at each step. A sampled id goes through the incremental detokenizer.
    """
    import numpy as np
    from vllm.logprobs import create_sample_logprobs
    from vllm.tokenizers.detokenizer_utils import (
        convert_prompt_ids_to_tokens,
        detokenize_incrementally,
    )
    from vllm.v1.engine import EngineCoreOutput
    from vllm.v1.engine.logprobs import LogprobsProcessor
    from vllm.v1.outputs import LogprobsLists

    tokenizer_module = _local_src.load("tokenizer")
    # The tokenizer object that the ``ernie4_5_vl`` tokenizer mode gives vLLM.
    tokenizer = tokenizer_module.Ernie4_5_VLTokenizerLoader.from_pretrained(
        _reference.config_dir()
    )
    _, num_tokens, lm_head_size = _lm_head_ids(tokenizer)

    # One decode step that returns the logprob of every id. The sampler puts
    # the sampled id first; here it is a padding id.
    sampled = num_tokens
    token_ids = np.array([[sampled, *range(lm_head_size)]], dtype=np.int64)
    processor = LogprobsProcessor(
        tokenizer=tokenizer,
        logprobs=create_sample_logprobs(False),
        prompt_logprobs=None,
        cumulative_logprob=0.0,
        num_logprobs=lm_head_size,
        num_prompt_logprobs=None,
    )
    processor.update_from_output(
        EngineCoreOutput(
            request_id="0",
            new_token_ids=[sampled],
            new_logprobs=LogprobsLists(
                token_ids,
                np.zeros(token_ids.shape, dtype=np.float32),
                np.array([1], dtype=np.int64),
            ),
        )
    )
    (step,) = processor.logprobs
    assert sorted(step) == list(range(lm_head_size))
    assert all(step[i].decoded_token == "" for i in range(num_tokens, lm_head_size))
    for i in (*tokenizer.encode("The color"), num_tokens - 1):
        assert step[i].decoded_token == tokenizer.decode([i]), i

    # Generated padding ids add no text to the streamed output.
    prompt = tokenizer.encode("The color of the sky is")

    def stream(generated: list[int]) -> str:
        tokens, prefix_offset, read_offset = convert_prompt_ids_to_tokens(
            tokenizer, prompt
        )
        all_ids = list(prompt)
        text = ""
        for token_id in generated:
            all_ids.append(token_id)
            new_tokens, new_text, prefix_offset, read_offset = detokenize_incrementally(
                tokenizer, all_ids, tokens, prefix_offset, read_offset
            )
            tokens.extend(new_tokens)
            text += new_text
        return text

    generated = tokenizer.encode(" blue, and the grass is green.")
    with_padding = [generated[0], sampled, *generated[1:3], lm_head_size - 1]
    with_padding += generated[3:]
    assert stream(generated) == " blue, and the grass is green."
    assert stream(with_padding) == stream(generated)


def test_vllm_tokenizer_mode(tokenizers):
    """vLLM loads the tokenizer of ``src/`` for ``tokenizer_mode="ernie4_5_vl"``."""
    from vllm.tokenizers import TokenizerRegistry, get_tokenizer

    tokenizer_module = _local_src.load("tokenizer")
    mode = tokenizer_module.TOKENIZER_MODE
    saved = TokenizerRegistry.tokenizers.get(mode)
    # The registered module is the one that _local_src loaded, because the
    # folder is not installed as a package in the unit tests.
    TokenizerRegistry.register(
        mode, tokenizer_module.__name__, "Ernie4_5_VLTokenizerLoader"
    )
    try:
        tokenizer = get_tokenizer(
            _reference.config_dir(),
            tokenizer_mode=mode,
            trust_remote_code=True,
        )
    finally:
        if saved is None:
            TokenizerRegistry.tokenizers.pop(mode, None)
        else:
            TokenizerRegistry.tokenizers[mode] = saved

    theirs, _ = tokenizers
    assert isinstance(tokenizer, tokenizer_module.Ernie4_5_VLTokenizer)
    assert tokenizer.truncation_side == "left"
    for text in TEXTS:
        ids = tokenizer.encode(text)
        assert ids == theirs.encode(text), text
        assert tokenizer.decode(ids) == theirs.decode(ids), text
