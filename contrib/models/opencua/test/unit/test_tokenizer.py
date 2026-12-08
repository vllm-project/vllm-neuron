# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The tokenizer mode ``opencua`` on the pinned checkpoint's tokenizer. CPU only.

These tests check:

1. ``load_hf_tokenizer`` loads the checkpoint's remote ``TikTokenV3``
   tokenizer, every entry of ``added_tokens_decoder`` in its
   ``tokenizer_config.json`` gets the id that the file gives, the tokenizer
   has the model's 152,064 ids, and the integration-test prompts round-trip
   without a BOS token.
2. vLLM's ``get_tokenizer`` with ``tokenizer_mode="opencua"`` returns
   ``OpenCUATokenizer`` with the same ids.

The tests read the tokenizer files of the pinned revision from
``OPENCUA_CHECKPOINT_DIR``, or download them from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/opencua/test/unit -v
"""

import importlib.util
import json
import pathlib
import sys

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_opencua_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("opencua_reference")

VOCAB = 152064
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]


@pytest.fixture(scope="module")
def tokenizer_dir() -> str:
    """A directory with the pinned config, remote code and tokenizer files."""
    for name in ("config.json", *_reference.METADATA_FILES):
        path = _reference.checkpoint_file(name)
    return str(pathlib.Path(path).parent)


def _check_ids(tok, tokenizer_dir: str) -> None:
    with open(pathlib.Path(tokenizer_dir) / "tokenizer_config.json") as f:
        added = json.load(f)["added_tokens_decoder"]
    assert len(added) == 24
    for token_id, entry in added.items():
        assert tok.convert_tokens_to_ids(entry["content"]) == int(token_id), entry
    assert (tok.bos_token, tok.bos_token_id) == ("[BOS]", 151643)
    assert (tok.eos_token, tok.eos_token_id) == ("[EOS]", 151644)
    assert (tok.pad_token, tok.pad_token_id) == ("[PAD]", 152063)
    assert (tok.unk_token, tok.unk_token_id) == ("[UNK]", 152062)
    assert len(tok) == VOCAB


def test_hf_tokenizer_ids(tokenizer_dir):
    """The checkpoint tokenizer loads with the checkpoint's special-token ids."""
    tok = _local_src.load("tokenizer").load_hf_tokenizer(tokenizer_dir)
    assert type(tok).__name__ == "TikTokenV3"
    _check_ids(tok, tokenizer_dir)
    with open(pathlib.Path(tokenizer_dir) / "config.json") as f:
        assert json.load(f)["text_config"]["vocab_size"] == VOCAB
    for prompt in PROMPTS:
        ids = tok(prompt)["input_ids"]
        assert tok.bos_token_id not in ids
        assert tok.decode(ids) == prompt


def test_vllm_tokenizer_mode(tokenizer_dir):
    """vLLM's get_tokenizer loads OpenCUATokenizer for tokenizer_mode="opencua"."""
    from vllm.tokenizers.registry import TokenizerRegistry, get_tokenizer

    plugin = _local_src.load("plugin")
    tokenizer = _local_src.load("tokenizer")
    saved = TokenizerRegistry.tokenizers.get(plugin.TOKENIZER_MODE)
    plugin.register_tokenizer_mode(tokenizer.__name__)
    try:
        assert TokenizerRegistry.load_tokenizer_cls("opencua") is (
            tokenizer.OpenCUATokenizer
        )
        tok = get_tokenizer(
            tokenizer_dir, tokenizer_mode="opencua", trust_remote_code=True
        )
    finally:
        if saved is None:
            TokenizerRegistry.tokenizers.pop(plugin.TOKENIZER_MODE, None)
        else:
            TokenizerRegistry.tokenizers[plugin.TOKENIZER_MODE] = saved
    _check_ids(tok, tokenizer_dir)
    reference = tokenizer.load_hf_tokenizer(tokenizer_dir)
    for prompt in PROMPTS:
        assert tok(prompt)["input_ids"] == reference(prompt)["input_ids"]
