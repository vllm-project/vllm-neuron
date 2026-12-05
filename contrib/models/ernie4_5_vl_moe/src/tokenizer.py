# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""SentencePiece tokenizer of ERNIE 4.5 VL, and its vLLM tokenizer mode.

The checkpoint maps ``AutoTokenizer`` to ``Ernie4_5_VLTokenizer`` in its
remote file ``processing_ernie4_5_vl.py``. That file also holds the image and
video processors and imports ``decord`` at module level, so the tokenizer
does not load in an environment without ``decord``. The text decoder of this
folder needs only the tokenizer.

``Ernie4_5_VLTokenizer`` below is adapted from the class of the same name in
``processing_ernie4_5_vl.py`` of ``baidu/ERNIE-4.5-VL-28B-A3B-Thinking``
(Apache-2.0). It keeps the tokenization, the vocabulary and the decode
behaviour of that class, and drops its image and video code. It reads the
same files: ``tokenizer.model``, ``tokenizer_config.json``,
``special_tokens_map.json`` and ``added_tokens.json``. One change: an id of
the LM head past the pieces and the added tokens decodes to ``""``, where
that class raises ``IndexError``.

``Ernie4_5_VLTokenizerLoader`` is the class that vLLM's ``TokenizerRegistry``
loads for ``--tokenizer-mode ernie4_5_vl``. ``plugin.register()`` registers
the mode.
"""

import os
from shutil import copyfile

import sentencepiece as spm
from transformers import PreTrainedTokenizer

#: The ``--tokenizer-mode`` value that selects this tokenizer in vLLM.
TOKENIZER_MODE = "ernie4_5_vl"


class Ernie4_5_VLTokenizer(PreTrainedTokenizer):
    """SentencePiece tokenizer of the ERNIE 4.5 VL checkpoints.

    It adds no BOS or EOS token to an encoded text, as the checkpoint class
    does.

    Example:
        >>> tok = Ernie4_5_VLTokenizer.from_pretrained(
        ...     "baidu/ERNIE-4.5-VL-28B-A3B-Thinking"
        ... )  # doctest: +SKIP
        >>> tok("The color of the sky is").input_ids  # doctest: +SKIP
    """

    vocab_files_names = {"vocab_file": "tokenizer.model"}
    model_input_names = ["input_ids", "attention_mask"]
    padding_side = "right"

    def __init__(
        self,
        vocab_file,
        bos_token="<s>",
        cls_token="<cls>",
        eos_token="</s>",
        mask_token="<mask:0>",
        pad_token="<pad>",
        sep_token="<sep>",
        unk_token="<unk>",
        additional_special_tokens=None,
        **kwargs,
    ):
        self.vocab_file = vocab_file
        self.sp_model = spm.SentencePieceProcessor()
        self.sp_model.Load(vocab_file)
        if additional_special_tokens is None:
            additional_special_tokens = ["<mask:1>", "<mask:7>"]
        super().__init__(
            bos_token=bos_token,
            cls_token=cls_token,
            eos_token=eos_token,
            mask_token=mask_token,
            pad_token=pad_token,
            sep_token=sep_token,
            unk_token=unk_token,
            additional_special_tokens=additional_special_tokens,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        """Number of SentencePiece pieces. Added tokens come on top."""
        return self.sp_model.vocab_size()

    def get_vocab(self) -> dict[str, int]:
        vocab = {self.convert_ids_to_tokens(i): i for i in range(self.vocab_size)}
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _tokenize(self, text):
        return self.sp_model.encode_as_pieces(text)

    def _convert_token_to_id(self, token):
        return self.sp_model.piece_to_id(token)

    def _convert_id_to_token(self, index):
        """Return the piece of an id that is not an added token.

        The base class looks up the added tokens before it calls this method.
        The LM head (``config.vocab_size`` rows) is larger than the
        SentencePiece pieces and the added tokens together, and vLLM decodes
        every id that it returns a logprob for. An id past both is a padding
        row: it maps to an empty piece and decodes to ``""``, as in the
        ``tokenizers`` backend of transformers.
        """
        if 0 <= index < self.sp_model.get_piece_size():
            return self.sp_model.id_to_piece(index)
        return ""

    def convert_tokens_to_string(self, tokens):
        """Decode pieces. A special token is kept as its text."""
        current_sub_tokens = []
        out_string = ""
        for token in tokens:
            if token in self.all_special_tokens:
                out_string += self.sp_model.decode(current_sub_tokens) + token
                current_sub_tokens = []
            else:
                current_sub_tokens.append(token)
        out_string += self.sp_model.decode(current_sub_tokens)
        return out_string

    def prepare_for_model(self, *args, **kwargs):
        # The checkpoint class ignores add_special_tokens: it never adds BOS.
        kwargs.pop("add_special_tokens", None)
        return super().prepare_for_model(*args, **kwargs)

    def _decode(self, *args, **kwargs):
        kwargs.pop("clean_up_tokenization_spaces", None)
        kwargs.pop("spaces_between_special_tokens", None)
        return super()._decode(
            *args,
            **kwargs,
            clean_up_tokenization_spaces=False,
            spaces_between_special_tokens=False,
        )

    def save_vocabulary(self, save_directory, filename_prefix=None):
        if not os.path.isdir(save_directory):
            raise ValueError(f"{save_directory} is not a directory.")
        out_vocab_file = os.path.join(
            save_directory,
            (filename_prefix + "-" if filename_prefix else "")
            + self.vocab_files_names["vocab_file"],
        )
        if os.path.abspath(self.vocab_file) != os.path.abspath(
            out_vocab_file
        ) and os.path.isfile(self.vocab_file):
            copyfile(self.vocab_file, out_vocab_file)
        elif not os.path.isfile(self.vocab_file):
            with open(out_vocab_file, "wb") as f:
                f.write(self.sp_model.serialized_model_proto())
        return (out_vocab_file,)


class Ernie4_5_VLTokenizerLoader:
    """vLLM tokenizer class for ``--tokenizer-mode ernie4_5_vl``.

    vLLM's ``TokenizerRegistry`` calls ``from_pretrained`` with the tokenizer
    path (``--tokenizer``, or the model path) and the keyword arguments of
    ``get_tokenizer``. The loader builds ``Ernie4_5_VLTokenizer`` and wraps it
    in vLLM's cached HF tokenizer, as vLLM's own ``hf`` mode does. It runs no
    code from the checkpoint repository.
    """

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id,
        *args,
        trust_remote_code: bool = False,
        revision: str | None = None,
        download_dir: str | None = None,
        **kwargs,
    ):
        from vllm.tokenizers.hf import get_cached_tokenizer

        tokenizer = Ernie4_5_VLTokenizer.from_pretrained(
            path_or_repo_id,
            *args,
            revision=revision,
            cache_dir=download_dir,
            **kwargs,
        )
        return get_cached_tokenizer(tokenizer)
