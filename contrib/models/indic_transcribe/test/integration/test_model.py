# SPDX-License-Identifier: Apache-2.0
"""Integration test for the IndicCanary contrib model on Neuron.

The test serves ``bodhan-ai/indic-transcribe-core`` through vLLM with the
``vllm-neuron`` plugin, transcribes a fixed list of public FLEURS clips, and
compares the generated token ids with the checkpoint's own inference code
(``IndicTranscribe.transcribe``) run in FP32 on the host CPU.

Audio
-----
The clips come from the FLEURS test split (``google/fleurs``, CC-BY-4.0) and
are downloaded at test time; no audio is stored in the repository. For each of
the seven languages in ``FLEURS_CONFIGS`` the test sorts the split by file
name and takes the first ``CLIPS_PER_LANGUAGE`` clips of 2 to 8 seconds
(distinct utterance ids), so the list is fixed by the dataset revision
``FLEURS_REVISION``. The download is the ``test.tsv`` and the
``audio/test.tar.gz`` of each language.

Pass threshold
--------------
All clips are submitted at once (decode batches of up to 16). A clip passes
when its device token sequence equals the FP32 reference sequence. A clip
whose sequences differ passes only as a near tie: at the first differing step,
the FP32 reference's top-1 and top-2 logits must be closer than
``NEAR_TIE_MARGIN`` (0.1), and the device token must be the reference's
top-2 token there. At most ``MAX_NEAR_TIES`` clips may be near ties. The
device computes in BF16 (with an FP32 output layer), so a token whose two best
logits are this close can flip; any other difference fails the test.

For reference, on 700 FLEURS test clips (100 per language, batch 16) the
port gave the same tokens as the FP32 reference for 688 clips. Of the other
12, 7 were near ties of this kind (largest margin 0.061), 3 were English
clips that reached the device's length cap (the reference run there used a
larger cap), and 2 diverged past the 64 steps whose reference logits were
kept, so their margin was not checked.

Running
-------
The test needs one logical NeuronCore at LNC 2, the installed plugin package
(so that the engine core and the workers resolve ``indic_transcribe_neuron``), and
access to the gated checkpoint (accept its licence on the Hub and log in)::

    pip install -e contrib/models/indic_transcribe
    NEURON_LOGICAL_NC_CONFIG=2 \\
        pytest contrib/models/indic_transcribe/test/integration/test_model.py \\
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``INDIC_TRANSCRIBE_CHECKPOINT_DIR`` to a local snapshot of the pinned
revision; without it, the test downloads the pinned revision from the Hub.
A first run compiles the encoder, prefill and decode graphs, which takes
longer than vLLM's default timeouts, so the test raises them unless they are
set.
"""

import csv
import importlib.util
import io
import os
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

MODEL_ID = "bodhan-ai/indic-transcribe-core"
# The revision the port was validated on.
REVISION = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"
ARCHITECTURE = "IndicCanaryForConditionalGeneration"

FLEURS_ID = "google/fleurs"
FLEURS_REVISION = "main"
# FLEURS config -> language code of the model prompt.
FLEURS_CONFIGS = {
    "hi_in": "hi",
    "bn_in": "bn",
    "ta_in": "ta",
    "te_in": "te",
    "mr_in": "mr",
    "kn_in": "kn",
    "en_us": "en",
}
CLIPS_PER_LANGUAGE = 2
MIN_SECONDS = 2.0
MAX_SECONDS = 8.0
SAMPLE_RATE = 16000

NEAR_TIE_MARGIN = 0.1
MAX_NEAR_TIES = 1

EOS_ID = 3
PROMPT_LEN = 10
# Output cap of both sides. A clip of at most 8 s ends long before it.
MAX_NEW_TOKENS = 512

# Encoder buckets in 32-row blocks: 2.55 / 5.11 / 10.23 / 15.35 / 20.47 / 30.71 s
# of audio. 384 encoder rows (12 blocks) is the longest clip the graphs take.
ENCODER_GRAPH_SHAPES = [[32, 1], [32, 2], [32, 4], [32, 6], [32, 8], [32, 12]]
MAX_NUM_SEQS = 16

_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}


def engine_kwargs(model_dir):
    """The documented serving configuration (see the README)."""
    return {
        "model": model_dir,
        "tensor_parallel_size": 1,
        "dtype": "bfloat16",
        "max_model_len": 1024,
        "max_num_batched_tokens": 512,
        "max_num_seqs": MAX_NUM_SEQS,
        "block_size": 32,
        "max_logprobs": 0,
        "enable_prefix_caching": False,
        "async_scheduling": True,
        "skip_tokenizer_init": True,
        "limit_mm_per_prompt": {"audio": 1},
        "additional_config": {
            "logical_nc_config": 2,
            "encoder_neuron_config": {
                "tp_size": 1,
                "dp_size": 1,
                "encoder_attention_block_size": 32,
                "encoder_graph_shapes": ENCODER_GRAPH_SHAPES,
                "encoder_cache_num_blocks": 8192,
            },
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [512],
                "num_seqs_buckets": [1, 2, 4, 8, 16],
                "decode_context_length_buckets": [256, 512],
            },
        },
        "ec_manager_config": {
            "encoder_cache_manager_cls": "indic_transcribe_neuron.encoder_cache_manager.BlockEncoderCacheManager"
        },
    }


def checkpoint_dir():
    local = os.environ.get("INDIC_TRANSCRIBE_CHECKPOINT_DIR")
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


def fleurs_clips():
    """``[(uid, lang, samples)]``: the fixed clip list (see the module docstring)."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    out = []
    for cfg, lang in FLEURS_CONFIGS.items():
        tsv = hf_hub_download(
            FLEURS_ID,
            f"data/{cfg}/test.tsv",
            repo_type="dataset",
            revision=FLEURS_REVISION,
        )
        rows = []
        with open(tsv, newline="") as f:
            for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                rows.append({"id": r[0], "file": r[1], "n": int(r[5])})
        rows.sort(key=lambda r: r["file"])
        pick, ids = [], set()
        for r in rows:
            if (
                r["id"] not in ids
                and MIN_SECONDS <= r["n"] / SAMPLE_RATE <= MAX_SECONDS
            ):
                pick.append(r["file"])
                ids.add(r["id"])
            if len(pick) == CLIPS_PER_LANGUAGE:
                break
        tar = hf_hub_download(
            FLEURS_ID,
            f"data/{cfg}/audio/test.tar.gz",
            repo_type="dataset",
            revision=FLEURS_REVISION,
        )
        found = {}
        with tarfile.open(tar, "r:gz") as tf:
            for m in tf:
                base = os.path.basename(m.name)
                if base in pick:
                    wav, sr = sf.read(
                        io.BytesIO(tf.extractfile(m).read()), dtype="float32"
                    )
                    assert sr == SAMPLE_RATE and wav.ndim == 1, (base, sr, wav.shape)
                    found[base] = wav
        assert sorted(found) == sorted(pick), (cfg, pick, sorted(found))
        out += [(f"{lang}_{os.path.splitext(b)[0]}", lang, found[b]) for b in pick]
    return out


def reference(model_dir, clips):
    """FP32 CPU reference: ``{uid: (prompt_ids, generated_ids, step_logits)}``.

    ``generated_ids`` follow the prompt and end with EOS; ``step_logits[i]`` are
    the raw ``lm_head`` logits that chose ``generated_ids[i]``.
    """
    sys.path.insert(0, model_dir)  # the checkpoint ships its inference code
    from indic_transcribe import IndicTranscribe

    asr = IndicTranscribe.from_pretrained(model_dir, device="cpu", dtype=torch.float32)
    cap = {}

    def lm_hook(module, inputs, output):
        cap.setdefault("steps", []).append(output[:, -1].float().clone())

    asr.model.lm_head.register_forward_hook(lm_hook)
    generate = asr.model.generate

    def gen(*a, **k):
        out = generate(*a, **k)
        cap["gen"] = out.clone()
        return out

    asr.model.generate = gen
    out = {}
    for uid, lang, wav in clips:
        cap.clear()
        asr.transcribe(
            torch.from_numpy(wav),
            lang=lang,
            mode="native",
            max_new_tokens=MAX_NEW_TOKENS,
        )
        prompt = asr.tokenizer.encode_prompt(lang)
        ids = [int(x) for x in cap["gen"][0].tolist()]
        assert ids[:PROMPT_LEN] == prompt, (uid, ids[:PROMPT_LEN], prompt)
        out[uid] = (prompt, ids[PROMPT_LEN:], torch.cat(cap["steps"], 0))
    sys.path.remove(model_dir)
    return out


def reference_in_subprocess(model_dir, out_path):
    """Run ``reference`` in a fresh interpreter and load its result.

    The HF reference uses all host threads (OpenMP). vLLM forks its engine core
    from this process, and a fork after an OpenMP parallel region can hang, so
    the test process itself never runs the reference.
    """
    subprocess.run(
        [sys.executable, __file__, "--reference", model_dir, str(out_path)],
        check=True,
    )
    return torch.load(out_path, weights_only=False)


def strip_after_eos(ids):
    return ids[: ids.index(EOS_ID) + 1] if EOS_ID in ids else ids


def compare(ref_ids, ref_logits, dev_ids):
    """``("exact" | "near_tie" | "fail", details)`` for one clip."""
    ref_ids, dev_ids = strip_after_eos(ref_ids), strip_after_eos(dev_ids)
    if ref_ids == dev_ids:
        return "exact", {}
    step = next(
        (i for i, (a, b) in enumerate(zip(ref_ids, dev_ids)) if a != b),
        min(len(ref_ids), len(dev_ids)),
    )
    if step >= min(len(ref_ids), len(dev_ids)) or step >= ref_logits.shape[0]:
        return "fail", {
            "step": step,
            "reason": "length differs with no differing token",
        }
    top2 = torch.topk(ref_logits[step], 2)
    margin = float(top2.values[0] - top2.values[1])
    second = int(top2.indices[1])
    details = {
        "step": step,
        "ref_token": ref_ids[step],
        "dev_token": dev_ids[step],
        "ref_top2": second,
        "margin": margin,
    }
    if margin < NEAR_TIE_MARGIN and dev_ids[step] == second:
        return "near_tie", details
    return "fail", details


@pytest.mark.timeout(10800)
def test_fleurs_tokens_match_fp32_reference(tmp_path):
    assert importlib.util.find_spec("indic_transcribe_neuron") is not None, (
        "install the plugin package first: pip install -e contrib/models/indic_transcribe"
    )
    for k, v in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(k, v)
    model_dir = checkpoint_dir()
    clips = fleurs_clips()
    assert len(clips) == CLIPS_PER_LANGUAGE * len(FLEURS_CONFIGS)
    ref = reference_in_subprocess(model_dir, tmp_path / "reference.pt")

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(**engine_kwargs(model_dir))
    assert llm.llm_engine.model_config.architectures == [ARCHITECTURE]
    prompts = [
        TokensPrompt(
            prompt_token_ids=list(ref[uid][0]),
            multi_modal_data={"audio": (np.asarray(wav), SAMPLE_RATE)},
        )
        for uid, _, wav in clips
    ]
    params = SamplingParams(
        temperature=0,
        detokenize=False,
        max_tokens=MAX_NEW_TOKENS,
        stop_token_ids=[EOS_ID],
    )
    outs = llm.generate(prompts, params, use_tqdm=False)

    verdicts = {}
    for (uid, _, _), out in zip(clips, outs):
        _, ref_ids, ref_logits = ref[uid]
        verdicts[uid] = compare(ref_ids, ref_logits, list(out.outputs[0].token_ids))
    for uid, (v, d) in verdicts.items():
        print(f"{uid}: {v} {d}", flush=True)
    failed = {u: d for u, (v, d) in verdicts.items() if v == "fail"}
    ties = {u: d for u, (v, d) in verdicts.items() if v == "near_tie"}
    assert not failed, f"token mismatches that are not near ties: {failed}"
    assert len(ties) <= MAX_NEAR_TIES, (
        f"{len(ties)} near ties (at most {MAX_NEAR_TIES}): {ties}"
    )


if __name__ == "__main__":
    # The reference subprocess of ``reference_in_subprocess``.
    assert sys.argv[1] == "--reference", sys.argv
    torch.save(reference(sys.argv[2], fleurs_clips()), sys.argv[3])
