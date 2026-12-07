# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The Skywork-R1V tokenizer, loaded as the checkpoint's ``tokenizer.json``.

The ``tokenizer.json`` of ``Skywork/Skywork-R1V-38B`` is a byte-level BPE: an
NFC normalizer, a regex split and a byte-level pre-tokenizer, and a
byte-level decoder. It holds the 151,643 BPE ids and 22 added tokens (ids
151643 to 151664, among them ``<｜end▁of▁sentence｜>`` 151643 and
``<｜begin▁of▁sentence｜>`` 151646). The image tokens ``<img>``, ``</img>``,
``<IMG_CONTEXT>`` and six more come from ``added_tokens.json`` and
``special_tokens_map.json``; a fast tokenizer appends them after the ids of
``tokenizer.json``, in the order of ``added_tokens.json``, so ``<img>`` is
151665, ``</img>`` 151666 and ``<IMG_CONTEXT>`` 151667. The
``tokenizer_config.json`` names the class ``LlamaTokenizerFast`` and sets
``add_bos_token: true``.

transformers 5.17.0, the version in the vLLM Neuron 0.32.0.1.3.0 image, maps
that class name to its ``LlamaTokenizer``. It keeps the BPE vocabulary and the
merges of ``tokenizer.json`` but builds a Metaspace pre-tokenizer and decoder
in place of the byte-level ones, numbers the added tokens again from 151643
(``<img>`` 151643, ``</img>`` 151644, ``<IMG_CONTEXT>`` 151645, BOS 151655, EOS
151652: ids that ``tokenizer.json`` gives to other tokens), and adds no BOS.
``AutoTokenizer`` and vLLM's default tokenizer mode load the tokenizer that
way. The encoding then loses the spaces between words
(``"The color of the sky is"`` becomes ``The``, ``color``, ``of``, ``thes``,
``ky``, ``is``), and the decoded text keeps the byte-level symbols ``Ġ``
(space) and ``Ċ`` (newline).

:func:`load_tokenizer` loads ``tokenizer.json`` as it is, with the generic
fast tokenizer of transformers (``TokenizersBackend``), which also appends the
tokens of ``added_tokens.json`` and ``special_tokens_map.json`` as above, and
applies the ``add_bos_token`` and ``add_eos_token`` settings of
``tokenizer_config.json``. :class:`SkyworkR1VTokenizer` hands the same
tokenizer to vLLM. ``plugin.py`` registers it as the vLLM tokenizer mode
``skywork_r1v``, so that ``vllm serve --tokenizer-mode skywork_r1v`` and
``LLM(tokenizer_mode="skywork_r1v")`` use it.
"""

from pathlib import Path

from vllm.tokenizers import TokenizerLike

# Keyword arguments of ``from_pretrained`` that locate the files on the Hub;
# ``get_tokenizer_config`` takes them too.
_HUB_KWARGS = ("token", "local_files_only", "subfolder", "force_download", "proxies")


def load_tokenizer(
    path_or_repo_id: str | Path,
    *args,
    revision: str | None = None,
    cache_dir: str | None = None,
    **kwargs,
):
    """Load the checkpoint's ``tokenizer.json`` with its byte-level pipeline.

    Args:
        path_or_repo_id: A local checkpoint directory or a Hugging Face Hub id.
        *args: Passed on to ``TokenizersBackend.from_pretrained``.
        revision: The Hub revision of ``path_or_repo_id``.
        cache_dir: The Hub cache directory.
        **kwargs: Passed on to ``TokenizersBackend.from_pretrained``. An
            explicit ``add_bos_token`` or ``add_eos_token`` overrides the value
            of ``tokenizer_config.json``.

    Returns:
        A ``TokenizersBackend`` with the normalizer, the pre-tokenizer, the
        model and the decoder of ``tokenizer.json`` and the image tokens after
        its ids, which adds the BOS (and EOS) token as
        ``tokenizer_config.json`` sets.
    """
    from transformers.models.auto.tokenization_auto import get_tokenizer_config
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    # TokenizersBackend.from_pretrained does not keep add_bos_token from
    # tokenizer_config.json, so read the setting and pass it explicitly.
    tokenizer_config = get_tokenizer_config(
        path_or_repo_id,
        revision=revision,
        cache_dir=cache_dir,
        **{key: kwargs[key] for key in _HUB_KWARGS if key in kwargs},
    )
    kwargs.setdefault(
        "add_bos_token", bool(tokenizer_config.get("add_bos_token", False))
    )
    kwargs.setdefault(
        "add_eos_token", bool(tokenizer_config.get("add_eos_token", False))
    )
    # The checkpoint's config.json has no top-level transformers_version, so
    # transformers takes the tokenizer for a Mistral one and warns that its
    # split regex is wrong. The regex is the one of tokenizer.json; False
    # keeps it unchanged (as the default does) without the warning.
    kwargs.setdefault("fix_mistral_regex", False)
    return TokenizersBackend.from_pretrained(
        path_or_repo_id, *args, revision=revision, cache_dir=cache_dir, **kwargs
    )


class SkyworkR1VTokenizer(TokenizerLike):
    """The vLLM tokenizer class of the ``skywork_r1v`` tokenizer mode."""

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        *args,
        trust_remote_code: bool = False,
        revision: str | None = None,
        download_dir: str | None = None,
        **kwargs,
    ):
        """Load :func:`load_tokenizer` with vLLM's cached tokenizer properties.

        ``trust_remote_code`` is accepted for the ``TokenizerLike`` signature
        and not used: the generic tokenizer reads the tokenizer files as data
        and runs no code of the repository.
        """
        from vllm.tokenizers.hf import get_cached_tokenizer

        del trust_remote_code
        tokenizer = load_tokenizer(
            path_or_repo_id,
            *args,
            revision=revision,
            cache_dir=download_dir,
            **kwargs,
        )
        return get_cached_tokenizer(tokenizer)
