# SPDX-License-Identifier: Apache-2.0
"""Backport of vLLM PR #60749: keep special tokens out of xgrammar JSON grammars.

vLLM 0.32.0 compiles every xgrammar grammar against the full vocab. xgrammar then
treats an added special token, for example ``<|endoftext|>``, as text, so a JSON
string can contain it, and the model can emit it inside the JSON.

Like the upstream fix, the backend keeps two compilers. JSON, regex and EBNF
grammars use a vocab without the special tokens. Lark grammars and structural
tags use the full vocab, because both can name special tokens.

The patch copies the vLLM 0.32.0 methods, so it applies to vLLM 0.32.0 only. Any
other vLLM keeps its own methods. Delete this module at the bump to vLLM 0.33,
which has PR #60749.
"""

import functools
import logging
from typing import Any

logger = logging.getLogger(__name__)

_PATCHED_VLLM_VERSION = "0.32.0"

_applied = False


def _create_compiler(xgr: Any, tokenizer_info: Any) -> Any:
    """Build a grammar compiler with the settings of upstream ``__post_init__``."""
    import vllm.envs

    return xgr.GrammarCompiler(
        tokenizer_info,
        max_threads=8,
        cache_enabled=True,
        cache_limit_bytes=vllm.envs.VLLM_XGRAMMAR_CACHE_MB * 1024 * 1024,
    )


def _without_special_tokens(xgr: Any, tokenizer: Any, tokenizer_info: Any) -> Any:
    """Return ``tokenizer_info`` with each special added token removed from the vocab."""
    special_token_ids = {
        token_id
        for token_id, token in getattr(tokenizer, "added_tokens_decoder", {}).items()
        if token.special
    }
    encoded_vocab = [""] * tokenizer_info.vocab_size
    for token, token_id in tokenizer.get_vocab().items():
        if token_id < len(encoded_vocab) and token_id not in special_token_ids:
            encoded_vocab[token_id] = token
    return xgr.TokenizerInfo.from_vocab_and_metadata(
        encoded_vocab, tokenizer_info.dump_metadata()
    )


def _make_post_init(module: Any):
    """Return the vLLM 0.32.0 ``__post_init__`` with the two compilers of PR #60749."""
    xgr = module.xgr

    def post_init(self):
        self.disable_any_whitespace = (
            self.vllm_config.structured_outputs_config.disable_any_whitespace
        )
        model_config = self.vllm_config.model_config
        is_plamo3 = (
            model_config is not None and model_config.hf_config.model_type == "plamo3"
        )

        full_vocab_tokenizer_info = None
        if module.is_mistral_tokenizer(self.tokenizer):
            stop_token_ids = [self.tokenizer.eos_token_id]
            self.vocab_size = len(self.tokenizer.vocab)
            tokenizer_info = xgr.TokenizerInfo(
                encoded_vocab=self.tokenizer.vocab,
                vocab_type=xgr.VocabType.RAW
                if self.tokenizer.is_tekken
                else xgr.VocabType.BYTE_FALLBACK,
                vocab_size=self.vocab_size,
                stop_token_ids=stop_token_ids,
                add_prefix_space=True,
            )
        elif is_plamo3 and callable(
            init_xgrammar := getattr(self.tokenizer, "init_xgrammar", None)
        ):
            tokenizer_info, _ = init_xgrammar()
        else:
            full_vocab_tokenizer_info = xgr.TokenizerInfo.from_huggingface(
                self.tokenizer, vocab_size=self.vocab_size
            )
            tokenizer_info = _without_special_tokens(
                xgr, self.tokenizer, full_vocab_tokenizer_info
            )
        self.compiler = _create_compiler(xgr, tokenizer_info)
        self.full_vocab_compiler = (
            self.compiler
            if full_vocab_tokenizer_info is None
            else _create_compiler(xgr, full_vocab_tokenizer_info)
        )

        self.num_speculative_tokens = 0
        if self.vllm_config.speculative_config is not None:
            self.num_speculative_tokens = (
                self.vllm_config.speculative_config.num_speculative_tokens
            )

    return post_init


def _make_compile_grammar(module: Any):
    """Return the vLLM 0.32.0 ``compile_grammar`` with the routing of PR #60749.

    The body is upstream's. Only Lark grammars and structural tags use
    ``full_vocab_compiler``.
    """
    StructuredOutputOptions = module.StructuredOutputOptions
    XgrammarGrammar = module.XgrammarGrammar
    compile_regex_with_timeout = module.compile_regex_with_timeout
    grammar_is_likely_lark = module.grammar_is_likely_lark
    json = module.json
    xgr = module.xgr

    def compile_grammar(
        self,
        request_type,
        grammar_spec: str,
        stop_token_ids: set[int] | None = None,
    ):
        separators = (",", ":") if self.disable_any_whitespace else None
        if request_type == StructuredOutputOptions.JSON:
            ctx = self.compiler.compile_json_schema(
                grammar_spec,
                any_whitespace=not self.disable_any_whitespace,
                separators=separators,
            )
        elif request_type == StructuredOutputOptions.JSON_OBJECT:
            ctx = self.compiler.compile_json_schema(
                '{"type": "object"}',
                any_whitespace=not self.disable_any_whitespace,
                separators=separators,
            )
        elif request_type == StructuredOutputOptions.GRAMMAR:
            if grammar_is_likely_lark(grammar_spec):
                ctx = self.full_vocab_compiler.compile_lark(grammar_spec)
            else:
                ctx = self.compiler.compile_grammar(grammar_spec)
        elif request_type == StructuredOutputOptions.REGEX:
            ctx = compile_regex_with_timeout(self.compiler.compile_regex, grammar_spec)
        elif request_type == StructuredOutputOptions.STRUCTURAL_TAG:
            s_tag = json.loads(grammar_spec)
            if "structures" in s_tag:
                tags = [
                    xgr.StructuralTagItem(
                        begin=s["begin"],
                        schema=json.dumps(s["schema"]),
                        end=s["end"],
                    )
                    for s in s_tag["structures"]
                ]
                ctx = self.full_vocab_compiler.compile_structural_tag(
                    tags, s_tag["triggers"]
                )
            else:
                ctx = self.full_vocab_compiler.compile_structural_tag(grammar_spec)
        else:
            module.logger.error(
                "Validation should have already occurred. Please file an issue."
            )
            raise ValueError(
                f"grammar is not of valid supported types. ({request_type!s})"
            )

        return XgrammarGrammar(
            matcher=xgr.GrammarMatcher(
                ctx,
                override_stop_tokens=list(stop_token_ids) if stop_token_ids else None,
                max_rollback_tokens=self.num_speculative_tokens,
            ),
            vocab_size=self.vocab_size,
            ctx=ctx,
        )

    return compile_grammar


def apply_xgrammar_special_tokens_patch() -> None:
    """Install the two compilers on ``XgrammarBackend`` for vLLM 0.32.0.

    Call it in the engine process before the first structured-output request. It
    is idempotent. A vLLM that has the upstream fix, or another vLLM version,
    keeps its own methods.

    Example:
        >>> apply_xgrammar_special_tokens_patch()  # doctest: +SKIP
    """
    global _applied
    if _applied:
        return
    import vllm
    from vllm.v1.structured_output import backend_xgrammar as module

    backend_cls = module.XgrammarBackend
    if hasattr(backend_cls, "_create_compiler"):
        # PR #60749 adds this method together with its two compilers.
        return
    if vllm.__version__.split("+")[0] != _PATCHED_VLLM_VERSION:
        logger.warning(
            "The xgrammar special-token backport applies to vLLM 0.32.0 only, not to "
            "vLLM %s. JSON grammars can allow special tokens. Use a vLLM that has "
            "PR #60749.",
            vllm.__version__,
        )
        return

    upstream_destroy = backend_cls.destroy

    @functools.wraps(upstream_destroy)
    def destroy(self):
        self.__dict__.pop("full_vocab_compiler", None)
        upstream_destroy(self)

    backend_cls.__post_init__ = _make_post_init(module)
    backend_cls.compile_grammar = _make_compile_grammar(module)
    backend_cls.destroy = destroy
    _applied = True
    logger.info(
        "Neuron: xgrammar JSON, regex and EBNF grammars compile without special "
        "tokens (backport of vLLM PR #60749)."
    )
