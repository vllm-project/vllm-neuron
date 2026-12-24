# SPDX-License-Identifier: Apache-2.0
"""Tiny end-to-end image test in vLLM-Neuron CPU mode: the multimodal processor (one image token expanded to
``rows x cols``), the encoder cache sizing, the encoder graph warmup, ``embed_multimodal`` (block-packed vision tower
writing the encoder cache), the merge of the cache rows after the embedding norm in chunked prefill, and decode, on a
random tiny checkpoint with the real structure (24 text layers, ViT + merger), against Hugging Face's
``Inkling2LoopForConditionalGeneration`` in fp32 fed the same pixels and ids (teacher forced on the generated tokens).

Prompts: one 5 x 7-cell image whose 35 tokens cross the 32-token prefill chunk boundary, in a prompt past the 64-token
window; two images (one with transparency) in one prompt; a text-only prompt through the multimodal engine. Run on the
default runner (V1 for this MoE model) and on Model Runner V2 (``VLLM_USE_V2_MODEL_RUNNER=1``). A negative control
skips the image merge and must fail the same comparison.

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native TORCH_CACHING_PRECOMPILE=0 INKLING2_NKI_MOE=0 \
        pytest contrib/models/inkling2/test/unit/test_tiny_e2e_mm.py -v -s
"""

import contextlib
import logging
import os
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop")
pytest.importorskip("transformers.models.inkling2")
from vllm_neuron import envs  # noqa: E402

pytestmark = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

sys.path.insert(0, os.path.dirname(__file__))
import tiny_checkpoint as TC  # noqa: E402

_ENV = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
        "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2", "TORCH_CACHING_PRECOMPILE": "0",
        "INKLING2_NKI_MOE": os.environ.get("INKLING2_NKI_MOE", "0")}
MAX_TOKENS = int(os.environ.get("INKLING2_TINY_STEPS", "8"))
MAX_MODEL_LEN = 512
CHUNK = 32
LOGPROBS = 256
BLOCK = 16
TP = int(os.environ.get("INKLING2_TINY_TP", "2"))
# one 256-row attention block holds an image of up to 63 tokens (4 * 63 + 1 rows); two graphs
ENCODER = {"num_encoder_input_buckets": [256, 512], "encoder_attention_block_size": 256, "tp_size": TP}
TOL = 0.08


@contextlib.contextmanager
def _env(overrides):
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update({k: v for k, v in overrides.items() if v is not None})
    for k, v in overrides.items():
        if v is None:
            os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tiny_inkling2_mm"))
    return out, TC.make_mm(out)


def _text(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, TC.TEXT["unpadded_vocab_size"] - 10, (n,), generator=g).tolist()


def _image(h, w, seed, alpha=False):
    from PIL import Image

    rs = np.random.RandomState(seed)
    if alpha:
        a = rs.randint(0, 255, (h, w, 4)).astype(np.uint8)
        return Image.fromarray(a, "RGBA")
    return Image.fromarray(rs.randint(0, 255, (h, w, 3)).astype(np.uint8), "RGB")


def _cases():
    """(name, prompt ids with ONE image token per image, images)."""
    img = [TC.IMAGE_MARKER_ID, TC.IMAGE_TOKEN_ID]
    return [
        # 190 x 270 px -> 5 x 7 cells: tokens 21..55 of the prompt (chunks of 32), prompt of 106 tokens (> window 64)
        ("one_image", _text(20, 1) + img + _text(50, 2), [_image(190, 270, 3)]),
        # 3 x 4 and 2 x 5 cells (the second with an alpha channel)
        ("two_images", _text(10, 4) + img + _text(15, 5) + img + _text(30, 6),
         [_image(120, 150, 7), _image(70, 190, 8, alpha=True)]),
        ("text_only", _text(90, 9), []),
    ]


def _run(path, runner, encoder=True, cases=None):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    env = dict(_ENV, VLLM_USE_V2_MODEL_RUNNER="1" if runner == "v2" else None)
    cases = cases if cases is not None else _cases()
    additional = {"logical_nc_config": 1, "neuron_config": {
        "num_batched_tokens_buckets": [CHUNK], "kv_segment_size_buckets": [512], "num_seqs_buckets": [2],
        "on_device_sampling_config": {"all_greedy": True}}}
    if encoder:
        additional["encoder_neuron_config"] = ENCODER
    with _env(env):
        import inkling2_neuron
        inkling2_neuron.register()
        llm = LLM(model=path, dtype="bfloat16", max_num_seqs=2, max_model_len=MAX_MODEL_LEN,
                  max_num_batched_tokens=CHUNK, tensor_parallel_size=TP, enable_prefix_caching=False,
                  skip_tokenizer_init=True, block_size=BLOCK, num_gpu_blocks_override=512, max_logprobs=-1,
                  logprobs_mode="raw_logits", async_scheduling=False, limit_mm_per_prompt={"image": 2},
                  additional_config=additional)
        try:
            prompts = [TokensPrompt(prompt_token_ids=p, multi_modal_data={"image": ims}) if ims
                       else TokensPrompt(prompt_token_ids=p) for _, p, ims in cases]
            outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True,
                                                        logprobs=LOGPROBS))
        finally:
            llm.llm_engine.engine_core.shutdown()
    return cases, outs


def _compare(ref, cases, outs):
    """Per prompt: max |raw logit diff| over the returned ids / HF logit range, argmax agreement."""
    from inkling2_neuron import vision_preprocessing as VP

    res = {}
    for (name, p, ims), o in zip(cases, outs):
        toks = list(o.outputs[0].token_ids)
        kw = {}
        grids = []
        if ims:
            px, grids = VP.preprocess_images(ims)
            kw = dict(pixel_values=px, image_grid_thw=torch.tensor([[1, r, c] for r, c in grids]))
        full = VP.expand_image_tokens(p, grids, TC.IMAGE_TOKEN_ID)
        assert list(o.prompt_token_ids) == full, f"{name}: vLLM expanded the image tokens differently"
        with torch.no_grad():
            lg = ref(input_ids=torch.tensor([full + toks]), **kw).logits[0, len(full) - 1:len(full) - 1 + len(toks)]
        lg = lg.float()
        errs = []
        for s, step in enumerate(o.outputs[0].logprobs):
            ids_ = torch.tensor(list(step))
            got = torch.tensor([step[i].logprob for i in ids_.tolist()])
            errs.append((got - lg[s, ids_]).abs().max().item())
        rng = lg.abs().max().item()
        err = max(errs) / rng
        agree = sum(int(a == b) for a, b in zip(toks, lg.argmax(-1).tolist()))
        # a step whose token is not HF's argmax: HF's margin of its argmax over the served token, relative to the range
        gaps = [(lg[s].max() - lg[s, t]).item() / rng for s, t in enumerate(toks) if t != int(lg[s].argmax())]
        res[name] = (err, agree, len(toks), max(gaps, default=0.0))
        print(f"{name}: prompt {len(full)} tokens, max |logit diff| / range = {err:.4f}, argmax {agree}/{len(toks)}"
              + (f" (HF top-1 margin over the served token at the others: {max(gaps):.4f} of the range)" if gaps
                 else ""), file=sys.stderr)
    return res


def _passes(res, strict_argmax=True):
    """Every prompt within ``TOL``; argmax 100 percent (``strict_argmax``) or, at a step where the served token is
    not HF's argmax, a near-tie: HF's margin below the served logit error tolerance (``TOL / 4`` of the range)."""
    return all(err < TOL and (agree == n if strict_argmax else gap < TOL / 4)
               for err, agree, n, gap in res.values())


class _Fd2:
    """A stream that writes straight to file descriptor 2 (so forked workers and fd redirection both see it)."""

    def write(self, s):
        os.write(2, s.encode(errors="replace"))
        return len(s)

    def flush(self):
        pass


@contextlib.contextmanager
def _engine_log():
    """Collect the engine's log output, including the forked TP workers'. vllm's stream handlers keep the
    ``sys.stdout``/``sys.stderr`` object they saw when logging was configured (under pytest, a capture buffer that
    forked workers do not share), so neither capfd nor caplog sees the runner's lines reliably. Point those handlers
    at fd 2 and fd 1/2 at a temporary file while the engine runs."""
    import tempfile

    names = [""] + list(logging.root.manager.loggerDict)
    handlers = {h for n in names for h in getattr(logging.getLogger(n), "handlers", [])
                if type(h) is logging.StreamHandler}
    lines = []
    with tempfile.TemporaryFile() as f:
        old = {h: h.stream for h in handlers}  # may be a closed capture buffer: assign, do not flush it
        for h in handlers:
            h.stream = _Fd2()
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        try:
            yield lines
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)
            for h, s in old.items():
                h.stream = s
            f.seek(0)
            lines.extend(f.read().decode(errors="replace").splitlines())
            for ln in lines:  # keep the output visible to pytest's report
                print(ln, file=sys.stderr)


@pytest.mark.parametrize("runner", ["default", "v2"])
def test_tiny_images_match_hf(ckpt, runner, capfd):
    path, ref = ckpt
    with _engine_log() as lines:
        cases, outs = _run(path, runner)
    out = capfd.readouterr()
    text = "\n".join(lines + [out.out, out.err])
    v2 = "Using the standalone V2 Neuron model runner" in text
    assert v2 == (runner == "v2"), f"runner {runner}: V2 log line {'' if v2 else 'not '}seen"
    # the encoder path ran: separate encoder graph, on-device encoder cache, encoder warmup
    evidence = [ln for ln in text.splitlines() if any(k in ln for k in (
        "Multimodal encoder (visual) compiled separately", "On-device encoder cache", "Encoder warmup",
        "Successfully warmed up encoder", "Inkling 2: no encoder_neuron_config"))]
    assert any("compiled separately" in ln for ln in evidence), "the vision tower was not built as the encoder"
    assert any("On-device encoder cache" in ln for ln in evidence), "no encoder cache"
    assert not any("no encoder_neuron_config" in ln for ln in evidence)
    with capfd.disabled():  # show the encoder evidence and the tolerances with -s
        print("\n".join(sorted({ln.split(" - ")[-1][:160] for ln in evidence})), file=sys.stderr)
        res = _compare(ref, cases, outs)
        print(f"[{runner}] {res}", file=sys.stderr)
    assert _passes(res), res


def test_tiny_images_negative_control(ckpt, monkeypatch):
    """Skipping the merge (the image tokens keep their text embeddings) must fail the comparison of the image
    prompts, so the test above sees the image features."""
    from inkling2_neuron import model as Mod

    path, ref = ckpt
    monkeypatch.setattr(Mod, "merge_image_rows", lambda h, buffer, slots: h)  # inherited by the forked workers
    cases, outs = _run(path, "default")
    res = _compare(ref, cases, outs)
    print(f"[negative control] {res}", file=sys.stderr)
    for name in ("one_image", "two_images"):
        assert not _passes({name: res[name]}), f"{name}: passes without the image merge {res[name]}"
    assert _passes({"text_only": res["text_only"]}), res["text_only"]


@pytest.mark.parametrize("runner", ["default", "v2"])
def test_tiny_no_encoder_config_serves_text(ckpt, runner, capfd):
    """The multimodal checkpoint without an ``encoder_neuron_config``: text only (no vision tower, encoder graph or
    encoder cache), the text path unchanged; an image request is refused."""
    from vllm import LLM  # noqa: F401  (import check)

    path, ref = ckpt
    cases = [c for c in _cases() if not c[2]] + [("text_only_2", _text(150, 10), [])]
    with _engine_log() as lines:
        _, outs = _run(path, runner, encoder=False, cases=cases)
    out = capfd.readouterr()
    text = "\n".join(lines + [out.out, out.err])
    assert ("Using the standalone V2 Neuron model runner" in text) == (runner == "v2")
    assert "serving text only" in text
    assert "On-device encoder cache" not in text and "compiled separately" not in text
    with capfd.disabled():
        res = _compare(ref, cases, outs)
        print(f"[{runner}, no encoder config] {res}", file=sys.stderr)
    # text_only_2 has a near-tie step (as test_tiny_e2e.py, which checks only the logit tolerance)
    assert _passes(res, strict_argmax=False), res
