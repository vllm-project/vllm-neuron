# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Run the tiny checkpoint through vLLM Neuron in CPU mode, in its own process.

``test/unit/test_tiny_e2e.py`` starts this script once for each case, so that
each engine gets a new process and a new distributed environment. The script
registers the factory in its own process. The TP workers are forks of it, so
they inherit the registration.

Before the requests, each worker runs its encoder warmup. The warmup calls the
encoder with ``build_encoder_synthetic_inputs`` and the encoder cache, the same
inputs the device graph trace uses. CPU eager mode skips the warmup at engine
start, so the script calls it.

Usage:
    python3 -P tiny_engine_run.py CHECKPOINT TP BATCH NUM_REQUESTS OUT.pt
"""

import importlib.util
import sys
from pathlib import Path

import torch

ARCHITECTURE = "NemotronParseForConditionalGeneration"
PROMPT = [2, 0, 5, 6, 7, 8]  # decoder start, <s>, then 4 word tokens
NEW_TOKENS = 8


def _load_local_src():
    name = "contrib_nemotron_parse_local_src"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _warm_up_encoder(worker) -> None:
    """Run the encoder warmup of one worker, in the worker process."""
    worker._warmup_encoder()


def main(checkpoint: str, tp_size: int, batch_size: int, num_requests: int, out: str):
    from vllm import LLM, ModelRegistry, SamplingParams

    local_src = _load_local_src()
    utils = local_src.helper("nemotron_parse_utils")
    local_src.load("hf_config").register_hf_configs()
    ModelRegistry.register_model(
        ARCHITECTURE, local_src.load().NemotronParseForConditionalGeneration
    )
    vocab = utils.TINY_DECODER["vocab_size"]
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=tp_size,
        dtype="bfloat16",
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=batch_size,
        block_size=16,
        num_gpu_blocks_override=32,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        limit_mm_per_prompt={"image": 1},
        additional_config={
            "encoder_neuron_config": {
                "tp_size": tp_size,
                "dp_size": 1,
                "encoder_attention_block_size": 32,
                "num_encoder_input_buckets": [32],
            },
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [128],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        llm.collective_rpc(_warm_up_encoder)
        outputs = llm.generate(
            [
                {
                    "prompt_token_ids": PROMPT,
                    "multi_modal_data": {"image": utils.tiny_image()},
                }
            ]
            * num_requests,
            SamplingParams(
                temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True, logprobs=vocab
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    results = []
    for output in outputs:
        completion = output.outputs[0]
        logits = torch.full((len(completion.logprobs), vocab), float("nan"))
        for step, logprobs in enumerate(completion.logprobs):
            for token_id, lp in logprobs.items():
                if token_id < vocab:
                    logits[step, token_id] = lp.logprob
        results.append(
            {
                "prompt_len": len(output.prompt_token_ids),
                "tokens": list(completion.token_ids),
                "logits": logits,
            }
        )
    torch.save(results, out)


if __name__ == "__main__":
    checkpoint, tp, batch, num, out = sys.argv[1:6]
    main(checkpoint, int(tp), int(batch), int(num), out)
