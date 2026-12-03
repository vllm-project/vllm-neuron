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
2. vLLM's ``get_tokenizer`` with ``tokenizer_mode="ernie4_5_vl"`` loads that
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

    # No BOS or EOS is added, and the image patch token is one id.
    ids = ours("An image <|IMAGE_PLACEHOLDER|>").input_ids
    assert ours.bos_token_id not in ids and ours.eos_token_id not in ids
    assert _reference.read_config_json()["im_patch_id"] in ids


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
