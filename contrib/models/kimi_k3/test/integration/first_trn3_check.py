# SPDX-License-Identifier: Apache-2.0
"""First Trn3 check: a few real layers on device against the same model on CPU.

Builds a truncated copy of a release checkpoint (the first
``--layers`` decoder layers: with 4 layers, 3 KDA layers + 1 MLA (+DSA on K3.1)
layer, layer 0 dense, 3 MoE layers with all 896 MXFP4 experts), serves it with
vLLM, and records the greedy tokens and the raw logits of every generated token.

    # 1) make the truncated checkpoint (config.json + symlinks to the shards it needs)
    python first_trn3_check.py make --src /data/models/Kimi-K3 --dst /data/kimi-vllm/K3-4L --layers 4
    # 2) device run (vLLM-Neuron, TP 32 / EP 32), then the CPU reference teacher-forced on the
    #    device tokens (the same model code on 32 MPExecutor CPU ranks, EP 32)
    NEURON_LOGICAL_NC_CONFIG=2 python first_trn3_check.py run --model /data/kimi-vllm/K3-4L --tp 32 --bucket 256 --out neuron.pt
    VLLM_NEURON_CPU_MODE=1 python first_trn3_check.py cpuref --model /data/kimi-vllm/K3-4L --device-out neuron.pt --out cpu.pt
    # 3) compare
    python first_trn3_check.py compare cpu.pt neuron.pt
(A single-process ``VLLM_NEURON_CPU_MODE=1 ... run --tp 1`` reference also works but takes hours:
the dense reference MoE runs all 896 experts on one core.)

Two nodes (TP 128, 64 ranks per node): the same ``run`` command on both nodes with
``--nnodes 2 --master-addr HEAD_IP`` and ``--node-rank 0`` on the head (which generates
and writes ``--out``) or ``--node-rank 1`` on the other node (headless workers).
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

MAX_TOKENS = 8


def make(src: str, dst: str, layers: int) -> None:
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    need = set()
    for key, shard in wm.items():
        if not key.startswith("language_model."):
            continue
        m = re.search(r"layers\.(\d+)\.", key)
        if m is None or int(m.group(1)) < layers:
            need.add(shard)
    for item in src.iterdir():
        if item.name.endswith(".safetensors") and item.name not in need:
            continue
        if item.name in ("config.json",):
            continue
        link = dst / item.name
        if not link.exists():
            link.symlink_to(item)
    cfg = json.loads((src / "config.json").read_text())
    cfg["text_config"]["num_hidden_layers"] = layers
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"{dst}: {layers} layers, shards {sorted(need)}")


def head_overrides(model: str, tp: int) -> dict:
    """The ``hf_overrides`` entry for a TP degree that does not divide the head count.

    vLLM requires ``text_config.num_attention_heads % tp == 0`` (96 heads at TP 128 fail);
    pass the padded count and the real one (src/config.py, "Padded head count and vLLM")."""
    heads = json.loads((Path(model) / "config.json").read_text())["text_config"]["num_attention_heads"]
    if heads % tp == 0:
        return {}
    padded = -(-heads // tp) * tp
    return {"text_config": {"num_attention_heads": padded, "unpadded_num_attention_heads": heads}}


def run(model: str, tp: int, out: str, bucket: int = 512, opt_level: int | None = None,
        prompt_lens: str = "16,300", max_model_len: int = 2048, batch: int = 1,
        kv_segment: int = 512, nnodes: int = 1, node_rank: int = 0,
        master_addr: str | None = None, master_port: int = 29611,
        prompt_set: str = "synthetic", max_tokens: int = MAX_TOKENS) -> None:
    """``batch`` > 1: up to ``batch`` sequences per step, and all prompts in one ``generate`` call.

    ``kv_segment``: ``kv_segment_size_buckets`` of the neuron config. Model Runner V2 chunks a
    prompt longer than ``bucket`` only with segmented prefill; the model reads its context from
    the cache and ignores the segment size. 0 leaves it unset.

    ``nnodes`` > 1: one TP group over the nodes; ``node_rank`` > 0 runs this node's
    workers headless (as ``vllm serve --headless``) until the head shuts down.

    ``prompt_set``: ``synthetic`` (token ids ``1000..1000+n`` for each of ``prompt_lens``),
    ``short`` (the three prompts of the 2,048-token accuracy cases) or ``k31sparse`` (the
    ~4,000-token Kimi-K3.1 prompt), the last two tokenized as in ``kimi_k3_test_utils``."""
    import torch
    from vllm import LLM, ModelRegistry, SamplingParams

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _local_src import src_package

    for arch in src_package().ARCHITECTURES:
        ModelRegistry.register_model(arch, src_package().KimiK3ForConditionalGeneration)
    if os.environ.get("VLLM_NEURON_CPU_MODE") != "1":
        # On device, serve on Model Runner V2 (README, "Usage"). The CPU-mode run is
        # eager, and eager execution runs on Model Runner V1 only.
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    vocab = 163840
    extra = {} if opt_level is None else {"optimization_level": opt_level}
    if nnodes > 1:
        extra.update(nnodes=nnodes, node_rank=node_rank, master_addr=master_addr, master_port=master_port)
    kwargs = dict(
        **extra,
        model=model,
        trust_remote_code=True,
        tensor_parallel_size=tp,
        enable_expert_parallel=tp > 1,
        # >= the platform's auto encoder_attention_block_size (2048): the auto encoder
        # buckets are re-validated on a second config pass (vllm_neuron/vllm/platform.py:477-481),
        # and a 1024-token model length fails there for any config with a vision_config.
        max_model_len=max_model_len,
        max_num_batched_tokens=bucket,
        max_num_seqs=batch,
        block_size=128,
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        # quantization_config: see test/unit/test_vllm_e2e.py
        hf_overrides={"quantization_config": {}, **head_overrides(model, tp)},
        enforce_eager=os.environ.get("VLLM_NEURON_CPU_MODE") == "1",
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [bucket],
                "num_seqs_buckets": [batch],
                **({"kv_segment_size_buckets": [kv_segment]} if kv_segment else {}),
            }
        },
    )
    if node_rank > 0:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        config = EngineArgs(**kwargs).create_engine_config(headless=True)
        MultiprocExecutor(config, monitor_workers=False).start_worker_monitor(inline=True)
        return
    if prompt_set == "synthetic":
        prompts = [list(range(1000, 1000 + int(n))) for n in prompt_lens.split(",")]
    else:
        import kimi_k3_test_utils as KU

        tokenizer = KU.load_tokenizer(model)
        texts = KU.short_case_prompts(tokenizer) if prompt_set == "short" else KU.k31_sparse_case_prompts(tokenizer)
        prompts = [list(tokenizer(t)["input_ids"]) for t in texts]
        print("prompt lengths", [len(p) for p in prompts], flush=True)
    llm = LLM(**kwargs)
    res = []
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=vocab, ignore_eos=True)
    if batch > 1:
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
    else:
        outs = [llm.generate([{"prompt_token_ids": p}], params)[0] for p in prompts]
    for p, o in zip(prompts, outs):
        rows = []
        for step in o.outputs[0].logprobs:
            r = torch.full((vocab,), float("nan"))
            for t, lp in step.items():
                r[t] = lp.logprob
            rows.append(r)
        res.append({"prompt": p, "tokens": list(o.outputs[0].token_ids), "logits": torch.stack(rows)})
    torch.save(res, out)
    llm.llm_engine.engine_core.shutdown()


def _mxfp8(x: "torch.Tensor") -> "torch.Tensor":
    """Quantize-dequantize to MXFP8 E4M3 in 32-wide blocks of the last dim (nkilib ``quantize_to_mx``).

    The rule of ``test/unit/test_moe_situ_kernel.py::_mxfp8``: an E8M0 scale
    2^(floor(log2 amax) - 7) per block, then a round to E4M3 within +-448.
    """
    import torch

    b = x.float().unflatten(-1, (-1, 32))
    scale = torch.exp2((torch.frexp(b.abs().amax(-1, keepdim=True))[1] - 1 - 7).float())
    return ((b / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).flatten(-2).to(x.dtype)


def _round_expert_activations_like_kernel(model, moe) -> None:
    """Give the dense MXFP4 experts the activation rounding of the Trn3 SiTU MoE kernel.

    As ``test_moe_situ_kernel.py::_dense_mxfp8``: MXFP8 on the latent (the gate/up input)
    and on the SiTU output (the down input), BF16 affinities. The weights stay exact.
    """
    import torch

    situ = moe.situ_and_mul
    moe.situ_and_mul = lambda gate, up, beta, linear_beta: _mxfp8(situ(gate, up, beta, linear_beta))
    for m in model.modules():
        if isinstance(m, moe.KimiSparseMoeBlock) and m.mxfp4:
            m.routed_expert_down_proj.register_forward_hook(lambda mod, args, out: _mxfp8(out))
            local = m._local_affinities
            m._local_affinities = lambda aff, local=local: local(aff).to(torch.bfloat16).to(aff.dtype)


def _route_hooks(moe, force: str | None, dump: str | None, state: dict) -> None:
    """Wrap ``moe.route`` (the router of every MoE layer) to dump or replace its affinities.

    ``state`` holds the request index and token positions of the current forward (set by
    ``Step``) and a per-forward MoE-layer counter. ``force``: a ``torch.save``'d
    ``{(req, moe_layer): {position: (expert_ids, weights)}}`` (e.g. from a device capture);
    each row's affinities become those weights at those experts, zero elsewhere.
    ``dump``: rank 0 saves its own top-k in the same format.
    """
    import torch
    import torch.distributed as dist

    forced = torch.load(force) if force else None
    dumped: dict = {}
    route = moe.route

    def routed(*args, **kwargs):
        aff = route(*args, **kwargs)
        key = (state["req"], state["layer"])
        state["layer"] += 1
        pos = state["pos"].tolist()
        if dump is not None and dist.get_rank() == 0:
            w, ids = aff.float().topk(args[3], dim=-1)  # route(x, weight, bias, top_k, ...)
            rows = dumped.setdefault(key, {})
            for i, p in enumerate(pos):
                rows.setdefault(p, (ids[i].clone(), w[i].clone()))  # padding rows repeat a real position
            torch.save(dumped, dump)
        if forced is not None:
            out = torch.zeros_like(aff)
            for i, p in enumerate(pos):
                ids, w = forced[key][p]
                out[i, ids.long()] = w.to(aff.dtype)
            aff = out
        return aff

    moe.route = routed


def _cpu_rank_load(checkpoint: str, dtype: str = "bfloat16", max_model_len: int = 2048, mx_act: bool = False,
                   force_routing: str | None = None, dump_routing: str | None = None):
    """One CPU rank of the reference: the same model code, EP over the ranks.

    ``dtype="float32"`` builds the FP32 variant directly (the factory admits BF16 only);
    ``mx_act`` adds the MoE kernel's MXFP8 activation rounding to the dense experts;
    ``force_routing`` / ``dump_routing``: see ``_route_hooks``.
    """
    from importlib import import_module

    import torch

    import kimi_test_utils as U
    from _local_src import src_package
    from vllm_neuron.model.neuron_config import NeuronConfig

    U.set_mock_vllm_config(ep_enabled=True, block_size=128)
    pkg = src_package()
    hf_config, neuron_config = U.load_top_config(checkpoint), NeuronConfig(on_device_sampling_config=None)
    with torch.device("meta"):
        if dtype == "bfloat16":
            model = pkg.KimiK3ForConditionalGeneration.from_configs(hf_config, neuron_config)
        else:
            config = pkg.KimiK3Config.from_configs(hf_config, neuron_config)
            config.torch_dtype = getattr(torch, dtype)
            model = import_module(pkg.__name__ + ".model").KimiK3ForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    if mx_act:
        _round_expert_activations_like_kernel(model, import_module(pkg.__name__ + ".moe"))
    state = {"req": None, "pos": None, "layer": 0}
    if force_routing or dump_routing:
        _route_hooks(import_module(pkg.__name__ + ".moe"), force_routing, dump_routing, state)
    model.bind_kv_cache(U.make_cache(model.get_kv_spec().layers, max(40, max_model_len // 128 + 1), block_size=128))

    class Step(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m, self.names = m, [s.name for s in m.get_kv_spec().layers]

        def forward(self, ids, pos, slots, table, mql, samp, req=None):
            state.update(req=None if req is None else int(req), pos=pos, layer=0)
            meta = {"block_table_tensor": table, "slot_mapping": slots, "max_query_len": mql,
                    "block_size": 128, "max_blocks_per_seq": table.shape[1], "decode_token_threshold": 1}
            with torch.no_grad():
                return self.m(input_ids=ids, positions=pos, attn_metadata={n: meta for n in self.names},
                              sampling_positions=samp).float()

    return Step(model.eval())


def cpuref(model: str, ranks: int, device_out: str, out: str, dtype: str = "bfloat16", max_model_len: int = 2048,
           mx_act: bool = False, force_routing: str | None = None, dump_routing: str | None = None) -> None:
    """Teacher-forced CPU logits on the device's tokens (MPExecutor ranks on the host CPU)."""
    from functools import partial

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(world_size=ranks, model_load=partial(_cpu_rank_load, model, dtype, max_model_len, mx_act,
                                                    force_routing, dump_routing),
                          device="cpu", ep_degree=ranks)

    def run(*args):
        executor.dispatch(*args)
        return torch.as_tensor(executor.collect(36000.0)[0])

    table = torch.arange(1, max_model_len // 128 + 1, dtype=torch.int32)[None]  # as the device block table
    res = []
    for req, item in enumerate(torch.load(device_out)):
        ids = item["prompt"] + item["tokens"]
        n = len(item["prompt"])
        bucket = 128 * -(-n // 128)
        pad = bucket - n
        slot = lambda p: int(table[0, p // 128]) * 128 + p % 128  # noqa: E731
        rows = [run(torch.tensor(ids[:n] + [0] * pad, dtype=torch.int32),
                    torch.tensor(list(range(n)) + [n - 1] * pad), torch.tensor([slot(p) for p in range(n)] + [0] * pad),
                    table, bucket, torch.tensor([n - 1]), req)[0]]
        for i in range(1, len(item["tokens"])):
            p = n - 1 + i
            rows.append(run(torch.tensor([ids[p]], dtype=torch.int32), torch.tensor([p]), torch.tensor([slot(p)]),
                            table, 1, torch.tensor([0]), req)[0])
        res.append({"prompt": item["prompt"], "tokens": [int(r.argmax()) for r in rows], "logits": torch.stack(rows)})
    torch.save(res, out)
    from vllm_neuron.utils.executor import _worker_pool

    _worker_pool.shutdown_all()  # the pooled workers outlive the executor otherwise


def compare(a: str, b: str) -> None:
    import torch

    ra, rb = torch.load(a), torch.load(b)
    for x, y in zip(ra, rb):
        same = x["tokens"] == y["tokens"]
        n = min(len(x["tokens"]), len(y["tokens"]))
        first = next((i for i in range(n) if x["tokens"][i] != y["tokens"][i]), n)
        la, lb = x["logits"][: first + 1], y["logits"][: first + 1]  # teacher-forced prefix only
        err = (la - lb).abs().amax(-1) / la.abs().amax(-1)
        print(f"prompt {len(x['prompt'])} tok: tokens equal {same} (first diff {first}); "
              f"rel max |dlogit| per step {[round(e, 4) for e in err.tolist()]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--src"); m.add_argument("--dst"); m.add_argument("--layers", type=int, default=4)
    r = sub.add_parser("run"); r.add_argument("--model"); r.add_argument("--tp", type=int); r.add_argument("--out"); r.add_argument("--bucket", type=int, default=512); r.add_argument("--opt-level", type=int)
    r.add_argument("--prompt-lens", default="16,300"); r.add_argument("--max-model-len", type=int, default=2048)
    r.add_argument("--batch", type=int, default=1, help="max sequences per step; > 1 also submits all prompts together")
    r.add_argument("--kv-segment", type=int, default=512, help="kv_segment_size_buckets entry; 0 = unset")
    r.add_argument("--nnodes", type=int, default=1); r.add_argument("--node-rank", type=int, default=0)
    r.add_argument("--master-addr"); r.add_argument("--master-port", type=int, default=29611)
    r.add_argument("--prompt-set", choices=["synthetic", "short", "k31sparse"], default="synthetic")
    r.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    x = sub.add_parser("cpuref"); x.add_argument("--model"); x.add_argument("--ranks", type=int, default=32)
    x.add_argument("--device-out"); x.add_argument("--out"); x.add_argument("--dtype", default="bfloat16")
    x.add_argument("--mx-act", action="store_true", help="MXFP8 expert activations, as the Trn3 MoE kernel")
    x.add_argument("--force-routing", help="use these per-layer expert ids/weights (see _route_hooks)")
    x.add_argument("--dump-routing", help="save this run's per-layer top-k ids/weights here")
    x.add_argument("--max-model-len", type=int, default=2048)
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.src, args.dst, args.layers)
    elif args.cmd == "run":
        run(args.model, args.tp, args.out, args.bucket, args.opt_level, args.prompt_lens, args.max_model_len,
            args.batch, args.kv_segment, args.nnodes, args.node_rank, args.master_addr, args.master_port,
            args.prompt_set, args.max_tokens)
    elif args.cmd == "cpuref":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        cpuref(args.model, args.ranks, args.device_out, args.out, args.dtype, args.max_model_len, args.mx_act,
               args.force_routing, args.dump_routing)
    else:
        compare(args.a, args.b)
