# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Skywork-R1V tokenizer tests (CPU, no checkpoint download).

The tests build a tiny tokenizer in the layout of the Skywork-R1V-38B
tokenizer files: a byte-level BPE ``tokenizer.json`` (the NFC normalizer, the
split regex and the byte-level pre-tokenizer and decoder of the checkpoint,
with the checkpoint's EOS, ``<｜User｜>``, ``<｜Assistant｜>`` and BOS as added
tokens), an ``added_tokens.json`` and a ``special_tokens_map.json`` with the
image tokens, which ``tokenizer.json`` does not hold, and a
``tokenizer_config.json`` that names ``LlamaTokenizerFast`` and sets
``add_bos_token``. They check:

1. ``load_tokenizer`` of ``src/tokenizer.py`` encodes like ``tokenizer.json``
   alone, with BOS in front, and decodes back to the text (no ``Ġ`` or ``Ċ``).
2. BOS and EOS keep their ids of ``tokenizer.json``, and the image tokens get
   the ids after the ids of ``tokenizer.json``, in the order of
   ``added_tokens.json``.
3. BOS follows ``add_bos_token`` of ``tokenizer_config.json``.
4. The ``skywork_r1v`` tokenizer mode, as vLLM loads it, gives the same ids
   and text and uses vLLM's HF renderer, and vLLM's InternVL-family processor
   with it expands the image placeholder to the ids of the reference prompt
   (``skywork_r1v_reference.image_prompt_ids``).
5. ``plugin.register()`` registers the mode by module path, and a second call
   is safe.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/skywork_r1v/test/unit/test_tokenizer.py -v
"""

import contextlib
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
    name = "contrib_skywork_r1v_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("skywork_r1v_reference")

TOKENIZER_MODE = "skywork_r1v"

# The special tokens of the checkpoint's tokenizer files.
EOS = "<｜end▁of▁sentence｜>"
BOS = "<｜begin▁of▁sentence｜>"
PAD = "<|endoftext|>"
# The added tokens of the checkpoint's tokenizer.json, in id order.
FILE_ADDED_TOKENS = [EOS, "<｜User｜>", "<｜Assistant｜>", BOS]
# The tokens of the checkpoint's added_tokens.json, in the order of the ids
# that the file lists. A fast tokenizer appends them in this order.
IMAGE_TOKENS = [
    "<img>",
    "</img>",
    "<IMG_CONTEXT>",
    "<quad>",
    "</quad>",
    "<ref>",
    "</ref>",
    "<box>",
    "</box>",
]
# The split regex of the checkpoint's tokenizer.json.
SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

IMAGE_PROMPT = "<image>\nThe picture shows"
# Text for the tiny BPE merges, and the prompts that the tests encode: words
# after spaces, digits, punctuation, a newline and indentation.
CORPUS = [
    "The color of the sky is blue.",
    "A short summary of the history of the printing press:",
    "The capital of France is Paris.",
    "1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
    "def fibonacci(n):\n    if n <= 1:\n        return n",
    IMAGE_PROMPT,
]
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):\n    return n",
    IMAGE_PROMPT,
]


def _tokenizer_config(add_bos_token: bool) -> dict:
    """The fields of the checkpoint's tokenizer_config.json."""
    special = {
        "__type": "AddedToken",
        "lstrip": False,
        "normalized": True,
        "rstrip": False,
        "single_word": False,
    }
    return {
        "add_bos_token": add_bos_token,
        "add_eos_token": False,
        "bos_token": {**special, "content": BOS},
        "clean_up_tokenization_spaces": False,
        "eos_token": {**special, "content": EOS},
        "legacy": True,
        "model_max_length": 16384,
        "pad_token": {**special, "content": EOS},
        "sp_model_kwargs": {},
        "unk_token": None,
        "tokenizer_class": "LlamaTokenizerFast",
    }


def _special_tokens_map() -> dict:
    """The fields of the checkpoint's special_tokens_map.json."""
    special = {"lstrip": False, "normalized": False, "rstrip": False}
    return {
        "additional_special_tokens": IMAGE_TOKENS + [BOS, EOS],
        "bos_token": {**special, "content": BOS, "single_word": False},
        "eos_token": {**special, "content": EOS, "single_word": False},
        "pad_token": {**special, "content": PAD, "single_word": False},
    }


def _write_tiny_tokenizer(path: pathlib.Path, add_bos_token: bool = True) -> None:
    """Write a tiny byte-level BPE tokenizer in the checkpoint's file layout."""
    from tokenizers import (
        Regex,
        Tokenizer,
        decoders,
        models,
        normalizers,
        pre_tokenizers,
        processors,
        trainers,
    )

    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT_REGEX), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(CORPUS, trainer)
    tokenizer.add_special_tokens(FILE_ADDED_TOKENS)
    path.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path / "tokenizer.json"))
    # As in the checkpoint, added_tokens.json lists ids that tokenizer.json
    # gives to other tokens; a fast tokenizer does not use them.
    (path / "added_tokens.json").write_text(
        json.dumps({token: 100 + i for i, token in enumerate(IMAGE_TOKENS)})
    )
    (path / "special_tokens_map.json").write_text(
        json.dumps(_special_tokens_map(), ensure_ascii=False)
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps(_tokenizer_config(add_bos_token), ensure_ascii=False)
    )


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory) -> pathlib.Path:
    path = tmp_path_factory.mktemp("skywork_r1v_tokenizer")
    _write_tiny_tokenizer(path)
    return path


def _file_tokenizer(tokenizer_dir: pathlib.Path):
    """Return ``tokenizer.json`` alone (the tokenizers library)."""
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))


def _file_ids(tokenizer_dir: pathlib.Path, text: str) -> list[int]:
    """Encode ``text`` with ``tokenizer.json`` alone."""
    return _file_tokenizer(tokenizer_dir).encode(text).ids


@contextlib.contextmanager
def _restore_registries():
    """Restore vLLM's model, tokenizer and renderer registries after a test."""
    from vllm import ModelRegistry
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers import TokenizerRegistry

    arch = _reference.ARCHITECTURE
    model = ModelRegistry.models.get(arch)
    tokenizers = dict(TokenizerRegistry.tokenizers)
    renderers = dict(RENDERER_REGISTRY.renderers)
    try:
        yield
    finally:
        if model is None:
            ModelRegistry.models.pop(arch, None)
        else:
            ModelRegistry.models[arch] = model
        TokenizerRegistry.tokenizers.clear()
        TokenizerRegistry.tokenizers.update(tokenizers)
        RENDERER_REGISTRY.renderers.clear()
        RENDERER_REGISTRY.renderers.update(renderers)


class TestLoadTokenizer:
    def test_encodes_like_tokenizer_json_with_bos(self, tokenizer_dir):
        """The ids are those of tokenizer.json, after BOS, and decode to the text."""
        tokenizer = _local_src.load("tokenizer").load_tokenizer(tokenizer_dir)
        assert type(tokenizer).__name__ == "TokenizersBackend"
        assert tokenizer.bos_token == BOS
        for prompt in PROMPTS:
            ids = tokenizer(prompt)["input_ids"]
            assert ids == [tokenizer.bos_token_id] + _file_ids(tokenizer_dir, prompt)
            assert tokenizer.decode(ids, skip_special_tokens=True) == prompt

    def test_spaces_stay_in_the_tokens(self, tokenizer_dir):
        """A word after a space keeps the space in its token (Ġ), as in the checkpoint."""
        tokenizer = _local_src.load("tokenizer").load_tokenizer(tokenizer_dir)
        tokens = tokenizer.convert_ids_to_tokens(
            tokenizer("The color of the sky is")["input_ids"]
        )
        assert tokens[0] == BOS
        assert "".join(tokens[1:]) == "TheĠcolorĠofĠtheĠskyĠis"

    def test_special_and_image_token_ids(self, tokenizer_dir):
        """BOS and EOS keep the ids of tokenizer.json; the image tokens follow them."""
        tokenizer = _local_src.load("tokenizer").load_tokenizer(tokenizer_dir)
        file_tokenizer = _file_tokenizer(tokenizer_dir)
        assert tokenizer.bos_token_id == file_tokenizer.token_to_id(BOS)
        assert tokenizer.eos_token_id == file_tokenizer.token_to_id(EOS)
        first_id = file_tokenizer.get_vocab_size(with_added_tokens=True)
        for i, token in enumerate(IMAGE_TOKENS):
            assert file_tokenizer.token_to_id(token) is None
            assert tokenizer.convert_tokens_to_ids(token) == first_id + i
            assert tokenizer.convert_ids_to_tokens(first_id + i) == token
        # An image token in a text encodes as its one id.
        ids = tokenizer.encode("<img>A</img>", add_special_tokens=False)
        assert ids == [first_id] + _file_ids(tokenizer_dir, "A") + [first_id + 1]

    def test_bos_follows_tokenizer_config(self, tmp_path):
        """With add_bos_token false in tokenizer_config.json, no BOS is added."""
        _write_tiny_tokenizer(tmp_path, add_bos_token=False)
        tokenizer = _local_src.load("tokenizer").load_tokenizer(tmp_path)
        for prompt in PROMPTS:
            assert tokenizer(prompt)["input_ids"] == _file_ids(tmp_path, prompt)


class TestVllmTokenizerMode:
    def test_tokenizer_mode_loads_the_same_tokenizer(self, tokenizer_dir):
        """vLLM's tokenizer of the mode matches load_tokenizer and uses the HF renderer."""
        from vllm.renderers.hf import HfRenderer
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.registry import get_tokenizer

        plugin = _local_src.load("plugin")
        assert plugin.TOKENIZER_MODE == TOKENIZER_MODE
        reference = _local_src.load("tokenizer").load_tokenizer(tokenizer_dir)
        with _restore_registries():
            plugin.register_tokenizer_mode(f"{_local_src.SRC_PACKAGE}.tokenizer")
            engine_tokenizer = get_tokenizer(
                str(tokenizer_dir), tokenizer_mode=TOKENIZER_MODE
            )
            assert RENDERER_REGISTRY.load_renderer_cls(TOKENIZER_MODE) is HfRenderer
        assert engine_tokenizer.max_token_id == len(reference) - 1
        for prompt in PROMPTS:
            ids = engine_tokenizer.encode(prompt)
            assert ids == reference(prompt)["input_ids"]
            assert engine_tokenizer.decode(ids, skip_special_tokens=True) == prompt
        for token in [BOS, EOS] + IMAGE_TOKENS:
            assert engine_tokenizer.convert_tokens_to_ids(
                token
            ) == reference.convert_tokens_to_ids(token)

    def test_image_expansion_matches_the_reference_prompt(self, tokenizer_dir):
        """vLLM's processor expands <image> to the ids of the reference prompt."""
        from vllm.tokenizers.registry import get_tokenizer
        from vllm.transformers_utils.processors.internvl import (
            InternVLImageProcessor,
            InternVLProcessor,
        )

        reference = _local_src.load("tokenizer").load_tokenizer(tokenizer_dir)
        with _restore_registries():
            _local_src.load("plugin").register_tokenizer_mode(
                f"{_local_src.SRC_PACKAGE}.tokenizer"
            )
            engine_tokenizer = get_tokenizer(
                str(tokenizer_dir), tokenizer_mode=TOKENIZER_MODE
            )
        # The processor of the tested setup: one 448 x 448 tile per image.
        processor = InternVLProcessor(
            image_processor=InternVLImageProcessor(
                image_size=_reference.IMAGE_SIZE,
                min_dynamic_patch=1,
                max_dynamic_patch=1,
                dynamic_image_size=True,
                use_thumbnail=True,
            ),
            tokenizer=engine_tokenizer,
            image_seq_length=_reference.TOKENS_PER_TILE,
        )
        start, end, ctx = reference.convert_tokens_to_ids(
            [_reference.IMG_START, _reference.IMG_END, _reference.IMG_CONTEXT]
        )
        assert (
            processor.start_image_token_id,
            processor.end_image_token_id,
            processor.ctx_image_token_id,
        ) == (start, end, ctx)
        replacement = processor.get_image_repl(num_patches=1).full
        assert replacement == [start] + [ctx] * _reference.TOKENS_PER_TILE + [end]

        collapsed, expanded = _reference.image_prompt_ids(reference, IMAGE_PROMPT)
        placeholder = reference.encode(
            _reference.IMAGE_PLACEHOLDER, add_special_tokens=False
        )
        # The collapsed ids are BOS, the placeholder ids and the ids of the
        # text after it; the expansion puts the replacement in place of the
        # placeholder.
        bos = [reference.bos_token_id]
        suffix = collapsed[len(bos) + len(placeholder) :]
        assert collapsed == bos + placeholder + suffix
        assert expanded == bos + replacement + suffix
        assert reference.decode(collapsed, skip_special_tokens=True) == IMAGE_PROMPT

    def test_plugin_registers_the_mode_lazily(self):
        """register() names the tokenizer and the renderer by module path; twice is safe."""
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers import TokenizerRegistry

        register = _local_src.load("plugin").register
        with _restore_registries():
            register()
            register()
            assert TokenizerRegistry.tokenizers[TOKENIZER_MODE] == (
                "skywork_r1v_neuron.tokenizer",
                "SkyworkR1VTokenizer",
            )
            assert RENDERER_REGISTRY.renderers[TOKENIZER_MODE] == (
                "vllm.renderers.hf",
                "HfRenderer",
            )
        # skywork_r1v_neuron is src/ once installed (pyproject.toml).
        assert hasattr(_local_src.load("tokenizer"), "SkyworkR1VTokenizer")
