# SPDX-License-Identifier: Apache-2.0
"""FastAPI entrypoint for the EPD Router.

Thin process/HTTP wiring around Router. Builds the renderer, an httpx client for
the VE pool (running vLLM with --mm-encoder-only + ec_producer role) and a
second httpx client for the PD pool (additional_config
{"mm_language_model_only": true} + ec_consumer role) at startup, and exposes:

* POST /v1/chat/completions -- preprocess once, HRW-route each media item to a
  VE, wait for ready acks (which carry the per-mm_hash EC locator), then drive
  a chosen PD's /inference/v1/generate with token_ids + placeholders +
  kv_transfer_params.ec_locator, and return an OpenAI ChatCompletion-shaped
  JSON body. When stream=True, PD's tokens-only SSE stream is
  incrementally detokenized on the router and re-emitted as OpenAI
  chat.completion.chunk frames.
* GET /healthcheck.

The Router also drives the 3-way shape (VE + P + D). Give --prefill-endpoint
and --decode-endpoint in place of --pd-endpoint. A P engine (kv_producer and
ec_consumer, language model only) pulls the embeddings from a VE and runs the
prefill with max_tokens=1. A D engine (kv_consumer, language model only, no EC)
pulls the KV from that P engine and runs the decode.

Example (co-located 1VE + 1PD on one host)::

    python examples/vllm_neuron/vllm/disaggregated_encoder/server.py \\
        --model Qwen/Qwen3-VL-8B-Instruct \\
        --ve-endpoint 127.0.0.1:8300 \\
        --pd-endpoint 127.0.0.1:8100 \\
        --port 8000

Example (co-located 1VE + 1P + 1D on one host)::

    python examples/vllm_neuron/vllm/disaggregated_encoder/server.py \\
        --model Qwen/Qwen3-VL-8B-Instruct \\
        --ve-endpoint 127.0.0.1:8300 \\
        --prefill-endpoint 127.0.0.1:8100 \\
        --decode-endpoint 127.0.0.1:8101 \\
        --port 8000

Serving a quantized checkpoint additionally needs --quantization, even though
the router loads no weights -- see the --quantization help text in parse_args::

    python examples/vllm_neuron/vllm/disaggregated_encoder/server.py \\
        --model /path/to/qwen3-vl-mxfp8 \\
        --quantization mxfp8 \\
        --ve-endpoint 127.0.0.1:8300 \\
        --pd-endpoint 127.0.0.1:8100 \\
        --port 8000
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import msgspec
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

from vllm_neuron import envs
from vllm_neuron.vllm.disaggregated_encoder.codec import build_renderer
from vllm_neuron.vllm.disaggregated_encoder.router import (
    Router,
    classify_error,
    error_payload,
    post_encode,
    post_generate,
    post_generate_stream,
)
from vllm_neuron.vllm.disaggregated_encoder.router_metrics import RecordWriter
from vllm_neuron.vllm.disaggregated_encoder.routing import (
    Endpoint,
    PdRegistry,
    VeRegistry,
)

logger = logging.getLogger(__name__)

# Must stay below the VE/PD servers' VLLM_HTTP_TIMEOUT_KEEP_ALIVE (5 s).
UPSTREAM_KEEPALIVE_EXPIRY_S = 2.0


def _upstream_pool_limits() -> httpx.Limits:
    return httpx.Limits(
        max_connections=None,
        max_keepalive_connections=None,
        keepalive_expiry=UPSTREAM_KEEPALIVE_EXPIRY_S,
    )


def _map_router_error(exc: BaseException, request_id: str) -> JSONResponse:
    """Router / upstream exception → OpenAI-shaped JSONResponse."""
    status, err_type, message = classify_error(exc)
    logger.warning(
        "router error %s (%s): %s",
        request_id,
        status,
        exc,
        exc_info=(status == 500),
    )
    return JSONResponse(
        status_code=status,
        content=error_payload(message, err_type, request_id, code=status),
    )


def load_placement_policy(spec: str | None) -> Any:
    """Build the placement policy that --placement-policy names.

    Args:
        spec: "package.module:factory", where factory is a class or a zero-argument
            callable that returns a policy. None keeps the Router's default, the
            reference policy (rendezvous hashing for VEs, round-robin for PDs).

    Returns:
        A new policy object, or None for the default.

    Raises:
        ValueError: If spec is not package.module:factory.
    """
    if spec is None:
        return None
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(
            f"--placement-policy expects package.module:factory, got {spec!r}"
        )
    return getattr(importlib.import_module(module_name), attr)()


def _build_preproc_pool(
    model: str,
    quantization: str | None,
    media_io_kwargs: dict[str, Any] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
    encoder_neuron_config: dict[str, Any] | None = None,
) -> Any:
    """Build the separate-process HF-preprocessing pool (spawn).

    The Router runs preprocessing in a spawn multiprocessing.Pool: each worker
    renders on its own GIL and stages pixels into its own shm store, returning only
    handles. Worker count is tunable via VLLM_NEURON_EPD_PREPROC_WORKERS (default 8)

    Args:
        model: HF model id / path (must match the VE/PD model).
        quantization: PD/VE neuron_config.quantization
        media_io_kwargs: Per-modality media-loader kwargs forwarded to each
            worker's renderer (e.g. {"video": {"min_frames": 58, "max_frames": 58}})
        mm_processor_kwargs: Extra HF processor kwargs for each worker's renderer.
        encoder_neuron_config: The VE's encoder_neuron_config, so preprocessing
            shards long videos for the VE's vision buckets.
    """
    from vllm_neuron.vllm.disaggregated_encoder.preproc_pool import PreprocPool

    workers = max(1, envs.VLLM_NEURON_EPD_PREPROC_WORKERS)
    pool = PreprocPool(
        model,
        workers,
        envs.VLLM_NEURON_EPD_SHM_BUFFER_BYTES,
        quantization=quantization,
        media_io_kwargs=media_io_kwargs,
        mm_processor_kwargs=mm_processor_kwargs,
        encoder_neuron_config=encoder_neuron_config,
    )
    logger.info(
        "EPD Router separate-process preprocessing: %d worker(s), "
        "%.1f GB shm each (%.1f GB total)",
        workers,
        envs.VLLM_NEURON_EPD_SHM_BUFFER_BYTES / 2**30,
        workers * envs.VLLM_NEURON_EPD_SHM_BUFFER_BYTES / 2**30,
    )
    return pool


@dataclass
class RouterConfig:
    """Static configuration for the Router process.

    Args:
        model: HF model id / path (must match VE + PD).
        ve_instances: (host, port) pairs for the Vision Encoders.
        pd_instances: (host, port) pairs for Prefill/Decode servers, or for the
            D engines of the 3-way shape.
        host: Bind host for the Router's own HTTP server.
        port: Bind port for the Router's own HTTP server.
        ve_timeout_s: Per-VE /inference/v1/generate request timeout (seconds).
        pd_timeout_s: Per-PD /inference/v1/generate request timeout (seconds).
        quantization: Neuron quantization of the checkpoint (e.g. "mxfp8"), or
            None for an unquantized one. Declared only so the renderer's
            VllmConfig passes the Neuron platform's quantization validator; the
            router loads no weights.
        media_io_kwargs: Per-modality media-loader kwargs
        metrics_file: Path for the per-request phase records (JSONL). None
            measures the phases and writes nothing.
        placement_policy: "package.module:factory" of a placement policy. None
            uses the Router's reference policy.
        prefill_instances: (host, port) pairs for the P engines of the 3-way
            shape. Empty selects the 2-way shape.
        placement_gateways: Gateway name to base URL. A policy's logical
            target (Target.via) names one of them; the Router sends that call
            to the URL with the gateway profile header.
        decode_slots: Hold a PD call while this many are in flight (2-way
            shape only). 0 sends every call at once.
    """

    model: str
    ve_instances: list[tuple[str, int]]
    pd_instances: list[tuple[str, int]]
    host: str = "127.0.0.1"
    port: int = 8000
    ve_timeout_s: float = 120.0
    pd_timeout_s: float = 600.0
    quantization: str | None = None
    media_io_kwargs: dict[str, Any] | None = None
    mm_processor_kwargs: dict[str, Any] | None = None
    encoder_neuron_config: dict[str, Any] | None = None
    metrics_file: str | None = None
    placement_policy: str | None = None
    prefill_instances: list[tuple[str, int]] = field(default_factory=list)
    placement_gateways: dict[str, str] = field(default_factory=dict)
    decode_slots: int = 0

    def ve_endpoints(self) -> list[Endpoint]:
        """VE endpoints with stable ids ve-0, ve-1, ... (HRW candidates)."""
        return [Endpoint(f"ve-{i}", h, p) for i, (h, p) in enumerate(self.ve_instances)]

    def pd_endpoints(self) -> list[Endpoint]:
        """PD endpoints with stable ids pd-0, pd-1, ... (round-robin pool).

        In the 3-way shape, these are the D endpoints, with ids d-0, d-1, ...
        """
        prefix = "d" if self.prefill_instances else "pd"
        return [
            Endpoint(f"{prefix}-{i}", h, p)
            for i, (h, p) in enumerate(self.pd_instances)
        ]

    def prefill_endpoints(self) -> list[Endpoint]:
        """P endpoints of the 3-way shape with stable ids p-0, p-1, ..."""
        return [
            Endpoint(f"p-{i}", h, p) for i, (h, p) in enumerate(self.prefill_instances)
        ]


def build_app(config: RouterConfig) -> FastAPI:
    """Construct the FastAPI app for config.

    Args:
        config: The Router configuration.

    Returns:
        A FastAPI app whose lifespan builds the renderer, the VE + PD client
        pools, and the Router; and which serves /v1/chat/completions and
        /healthcheck.
    """
    ve_registry = VeRegistry(config.ve_endpoints())
    pd_registry = PdRegistry(config.pd_endpoints())
    placement_policy = load_placement_policy(config.placement_policy)
    # 3-way shape: pd_registry holds the D engines, and p_registry the P engines.
    p_registry = (
        PdRegistry(config.prefill_endpoints()) if config.prefill_instances else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ve_client = httpx.AsyncClient(
            timeout=config.ve_timeout_s, limits=_upstream_pool_limits()
        )
        pd_client = httpx.AsyncClient(
            timeout=config.pd_timeout_s, limits=_upstream_pool_limits()
        )
        preproc_pool = _build_preproc_pool(
            config.model,
            config.quantization,
            media_io_kwargs=config.media_io_kwargs,
            mm_processor_kwargs=config.mm_processor_kwargs,
            encoder_neuron_config=config.encoder_neuron_config,
        )

        # Cap the router process's own CPU thread pool: it only tokenizes/detokenizes
        # and relays I/O, so an uncapped torch/OMP pool is idle waste that oversubscribes
        # the host against the co-located engine driver processes.
        import torch as _torch

        _torch.set_num_threads(1)
        os.environ.setdefault("OMP_NUM_THREADS", "1")

        # The router's renderer is used ONLY for its tokenizer, so a single thread.
        renderer = build_renderer(
            config.model,
            renderer_num_workers=1,
            quantization=config.quantization,
            media_io_kwargs=config.media_io_kwargs,
            mm_processor_kwargs=config.mm_processor_kwargs,
            encoder_neuron_config=config.encoder_neuron_config,
        )

        # A gateway call also gets headers= and model= (see Router).
        async def _post_encode(base_url, items, request_id, **gateway):
            return await post_encode(ve_client, base_url, items, request_id, **gateway)

        async def _post_generate(base_url, body, **gateway):
            return await post_generate(pd_client, base_url, body, **gateway)

        def _post_generate_stream(base_url, body, **gateway):
            return post_generate_stream(pd_client, base_url, body, **gateway)

        app.state.ve_client = ve_client
        app.state.pd_client = pd_client
        record_writer = (
            RecordWriter(config.metrics_file) if config.metrics_file else None
        )
        app.state.record_writer = record_writer
        app.state.router = Router(
            renderer=renderer,
            ve_registry=ve_registry,
            pd_registry=pd_registry,
            post_encode=_post_encode,
            post_generate=_post_generate,
            post_generate_stream=_post_generate_stream,
            preproc_pool=preproc_pool,
            record_writer=record_writer,
            placement_policy=placement_policy,
            p_registry=p_registry,
            gateways=config.placement_gateways,
            gateway_model=config.model,
            decode_slots=config.decode_slots or None,
        )
        logger.info(
            "EPD Router ready: model=%s ves=%s pds=%s gateways=%s",
            config.model,
            ve_registry.ids(),
            pd_registry.ids(),
            config.placement_gateways,
        )
        if p_registry is not None:
            logger.info(
                "EPD Router 3-way shape: p=%s d=%s", p_registry.ids(), pd_registry.ids()
            )
        try:
            yield
        finally:
            await ve_client.aclose()
            await pd_client.aclose()
            preproc_pool.close()
            if record_writer is not None:
                record_writer.close()

    app = FastAPI(lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        try:
            body = await request.json()
            if not isinstance(body, dict) or not body.get("messages"):
                raise ValueError("body must be an object with non-empty 'messages'")
            req = ChatCompletionRequest.model_validate(body)
            max_tokens = req.max_completion_tokens or req.max_tokens
            sp = req.to_sampling_params(
                max_tokens=max_tokens, default_sampling_params={}
            )
            sampling = msgspec.to_builtins(sp)
            # The 3-way shape cannot serve some sampling (n > 1, prompt
            # logprobs). Reject it with a 400 before any engine call.
            request.app.state.router.validate_sampling(sampling)
        except (ValueError, ValidationError) as exc:
            return _map_router_error(exc, request_id)
        messages = body["messages"]
        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options")
        # Validation-only teacher-forcing override: drive PD with these exact
        # prompt tokens (image still encoded from messages). Gated behind
        # VLLM_NEURON_DEBUG_MODE so a client can't bypass tokenization on a
        # deployed instance; ignored (None) in production.
        debug_prompt_token_ids = (
            body.get("prompt_token_ids") if envs.VLLM_NEURON_DEBUG_MODE else None
        )
        chat_template_kwargs = {
            "add_generation_prompt": body.get("add_generation_prompt", True)
        }
        model_name = body.get("model") or config.model

        router: Router = request.app.state.router
        if stream:
            return StreamingResponse(
                router.stream_generate_request(
                    messages,
                    sampling,
                    model=model_name,
                    stream_options=stream_options,
                    chat_template_kwargs=chat_template_kwargs,
                    request_id=request_id,
                ),
                media_type="text/event-stream",
            )

        try:
            result = await router.generate_request(
                messages,
                sampling,
                model=model_name,
                chat_template_kwargs=chat_template_kwargs,
                request_id=request_id,
                debug_prompt_token_ids=debug_prompt_token_ids,
            )
        except Exception as exc:
            return _map_router_error(exc, request_id)
        return JSONResponse(content=result)

    @app.get("/healthcheck")
    async def healthcheck():
        return {
            "status": "ok",
            "ve_instances": len(ve_registry.ids()),
            "pd_instances": len(pd_registry.ids()),
        }

    return app


def _parse_endpoint(spec: str) -> tuple[str, int]:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"expected host:port, got {spec!r}")
    host, _, port = spec.rpartition(":")
    return host, int(port)


def _parse_gateway(spec: str) -> tuple[str, str]:
    name, sep, url = spec.partition("=")
    if not sep or not name or not url.startswith(("http://", "https://")):
        raise argparse.ArgumentTypeError(
            f"expected NAME=http://host:port, got {spec!r}"
        )
    return name, url.rstrip("/")


def parse_args(argv: list[str] | None = None) -> RouterConfig:
    """Parse CLI args into a RouterConfig."""
    parser = argparse.ArgumentParser(description="EPD Router")
    parser.add_argument(
        "--model",
        required=True,
        help="HF model id or local path. Must be the same checkpoint the VE "
        "and PD engines were launched with -- the router tokenizes and "
        "detokenizes with it.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for the router's own HTTP server (default: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for the router's own HTTP server (default: %(default)s).",
    )
    parser.add_argument(
        "--ve-endpoint",
        dest="ve_endpoints",
        type=_parse_endpoint,
        action="append",
        required=True,
        help="host:port of a Vision Encoder engine. Repeat once per VE; media "
        "items are spread over the pool by rendezvous hashing.",
    )
    parser.add_argument(
        "--ve-timeout-s",
        type=float,
        default=120.0,
        help="Per-VE encode request timeout in seconds (default: %(default)s). "
        "Raise it if a cold VE is still compiling vision buckets.",
    )
    parser.add_argument(
        "--pd-endpoint",
        dest="pd_endpoints",
        type=_parse_endpoint,
        action="append",
        default=None,
        help="host:port of a Prefill+Decode engine. Repeat once per PD; "
        "requests are assigned round-robin.",
    )
    parser.add_argument(
        "--prefill-endpoint",
        dest="prefill_endpoints",
        type=_parse_endpoint,
        action="append",
        default=None,
        help="host:port of a P engine of the 3-way shape (kv_producer, "
        "ec_consumer, language model only). Repeat once per P. Give it with "
        "--decode-endpoint, in place of --pd-endpoint.",
    )
    parser.add_argument(
        "--decode-endpoint",
        dest="decode_endpoints",
        type=_parse_endpoint,
        action="append",
        default=None,
        help="host:port of a D engine of the 3-way shape (kv_consumer, language "
        "model only, no EC). Repeat once per D.",
    )
    parser.add_argument(
        "--pd-timeout-s",
        type=float,
        default=600.0,
        help="Per-PD generate request timeout in seconds (default: %(default)s). "
        "Must cover the full generation, not just time-to-first-token. In the "
        "3-way shape, it is the timeout of each P and each D request.",
    )
    parser.add_argument(
        "--quantization",
        default=None,
        help="Neuron quantization of the checkpoint, e.g. mxfp8. Required for a "
        "quantized checkpoint even though the router loads no weights: the "
        "renderer builds a VllmConfig, and the Neuron platform rejects the "
        "checkpoint's quantization_config unless the CPU-dequant "
        "quantization is declared here.",
    )
    parser.add_argument(
        "--media-io-kwargs",
        default=None,
        help="JSON per-modality media-loader kwargs, e.g. "
        '\'{"video": {"min_frames": 58, "max_frames": 58}}\'. Required for '
        "video: the router is the media loader in EPD. Without a frame count, "
        "the loader samples a clip down to a few frames. The Qwen3-VL loader "
        "ignores num_frames, so set min_frames and max_frames.",
    )
    parser.add_argument(
        "--mm-processor-kwargs",
        default=None,
        help="JSON extra kwargs for the HF multimodal processor, e.g. "
        "'{\"max_pixels\": 262144}' to cap per-frame resolution so a high-res "
        "video fits the VE's compiled vision buckets.",
    )
    parser.add_argument(
        "--encoder-neuron-config",
        default=None,
        help="JSON encoder_neuron_config of the VE engines, e.g. "
        '\'{"encoder_graph_shapes": [[1024, 32]], "video_sharding": true}\'. '
        "Preprocessing reads the vision buckets and the long-video sharding "
        "settings from it, so the router splits a long video into the shards "
        "that the VE can encode. Omit it, or leave video_sharding unset, and "
        "long videos are not split.",
    )
    parser.add_argument(
        "--metrics-file",
        default=None,
        help="Path to a JSONL file for the per-request phase records. Each line "
        "holds one record: the preprocess, route, VE and PD spans of one client "
        "request. Omit it to measure the phases and write nothing.",
    )
    parser.add_argument(
        "--placement-policy",
        default=None,
        help="Placement policy as package.module:factory, where factory is a class "
        "or a zero-argument callable returning an object with place_encode, "
        "select_pd and select_prefill (see "
        "vllm_neuron/vllm/disaggregated_encoder/placement.py). The module must be "
        "importable. Default: the reference policy, rendezvous hashing for VEs "
        "and round-robin for PDs.",
    )
    parser.add_argument(
        "--placement-gateway",
        dest="placement_gateways",
        type=_parse_gateway,
        action="append",
        default=[],
        metavar="NAME=URL",
        help="A gateway a placement policy may send calls through, e.g. "
        "epp=http://127.0.0.1:18900 for llm-d's EPP behind Envoy. Repeat once "
        "per gateway. A call to a gateway carries the x-llm-d-epp-profile "
        "header (encode, prefill or decode) and the --model name in its body, and the "
        "gateway picks the engine. Default: none.",
    )
    parser.add_argument(
        "--decode-slots",
        type=int,
        default=0,
        metavar="N",
        help="Hold a PD call while N are in flight, and send it when one "
        "finishes. Set N to the decode slots of the pool (engines times "
        "--max-num-seqs), so that a gateway that picks the least loaded engine "
        "always finds a free one. 2-way shape only. Default: 0, no limit.",
    )

    args = parser.parse_args(argv)
    pd = args.pd_endpoints or []
    prefill = args.prefill_endpoints or []
    decode = args.decode_endpoints or []
    # The 2-way shape needs PD engines. The 3-way shape needs P and D engines
    # together, and no PD engine.
    if bool(prefill) != bool(decode) or bool(pd) == bool(decode):
        parser.error(
            "Give --pd-endpoint (2-way shape), or --prefill-endpoint and "
            "--decode-endpoint (3-way shape)."
        )
    gateways = dict(args.placement_gateways)
    if len(gateways) != len(args.placement_gateways):
        parser.error("--placement-gateway names must be distinct")
    if args.decode_slots < 0:
        parser.error("--decode-slots must be 0 or more")
    if args.decode_slots and prefill:
        # The wait would come after P, which keeps the KV cache only for its
        # kv_lease_duration unless a D renews it.
        parser.error("--decode-slots is for the 2-way shape (--pd-endpoint) only")
    return RouterConfig(
        model=args.model,
        ve_instances=list(args.ve_endpoints),
        pd_instances=list(decode or pd),
        host=args.host,
        port=args.port,
        ve_timeout_s=args.ve_timeout_s,
        pd_timeout_s=args.pd_timeout_s,
        quantization=args.quantization,
        media_io_kwargs=(
            json.loads(args.media_io_kwargs) if args.media_io_kwargs else None
        ),
        mm_processor_kwargs=(
            json.loads(args.mm_processor_kwargs) if args.mm_processor_kwargs else None
        ),
        encoder_neuron_config=(
            json.loads(args.encoder_neuron_config)
            if args.encoder_neuron_config
            else None
        ),
        metrics_file=args.metrics_file,
        placement_policy=args.placement_policy,
        prefill_instances=list(prefill),
        placement_gateways=gateways,
        decode_slots=args.decode_slots,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint: parse args, build the app, and serve with uvicorn."""
    import uvicorn

    config = parse_args(argv)
    uvicorn.run(build_app(config), host=config.host, port=config.port)


if __name__ == "__main__":
    main()
