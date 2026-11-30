# SPDX-License-Identifier: Apache-2.0
"""llm-d's Endpoint Picker (EPP) and Envoy in front of a single-node EPD stack.

With the EPP placement policy (llmd_epp_policy.py), the Router sends each
/inference/v1/generate call to one local Envoy and tags it with an
``x-llm-d-epp-profile``, as llm-d's Coordinator does. Envoy asks the EPP over
ext_proc which engine serves the call and forwards the call there. The EPP reads
the engines from a static endpoints file (its file-discovery plugin), so no
Kubernetes is involved:

* encode picks a VE: mm-embeddings-cache-scorer (the EPP's model of each VE's
  encoder cache), the call's placement hint, then load;
* decode picks a PD, or a D of the 3-way shape, by load;
* prefill picks a P of the 3-way shape, by load.

Every plugin ships in stock llm-d-router v1.0.0. The binaries come from
LLMD_EPP_BIN and LLMD_ENVOY_BIN, by default /usr/local/bin/epp and
/usr/local/bin/envoy (the EPD tutorial shows how to install them), and must be
the versions in EPP_VERSION and ENVOY_VERSION. Envoy
listens on 127.0.0.1 (its own config). The EPP has no bind flag, so its
ext_proc, health and metrics listeners bind every interface.

Example:

    gateway = GatewaySpec.for_topology(topo)
    with run_llmd_gateway(gateway, artifacts_dir=out) as url:
        ...  # start the Router with --placement-gateway epp=<url>
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import requests

from .process_utils import terminate_process_tree, wait_for_ports_released

# The binaries, by environment variable and default path.
EPP_BIN_ENV, EPP_BIN_DEFAULT = "LLMD_EPP_BIN", "/usr/local/bin/epp"
ENVOY_BIN_ENV, ENVOY_BIN_DEFAULT = "LLMD_ENVOY_BIN", "/usr/local/bin/envoy"
# The versions the EPP and Envoy configs below are written for. epp has no
# --version flag, but `epp --help` logs its build stamp; `envoy --version`
# prints ".../<version>/Clean/RELEASE/BoringSSL".
EPP_VERSION = "v1.0.0"
ENVOY_VERSION = "1.40.2"
_EPP_VERSION_RE = re.compile(r'"build-ref":"([^"]*)"')
_ENVOY_VERSION_RE = re.compile(r"version: \S*?/(\d+\.\d+\.\d+)/")
_INSTALL_HINT = (
    f"Install llm-d-router {EPP_VERSION}'s epp and Envoy {ENVOY_VERSION} (see "
    "the EPD tutorial), or set LLMD_EPP_BIN and LLMD_ENVOY_BIN to their paths."
)

# The gateway name the Router and the EPP policy agree on (--placement-gateway).
GATEWAY_NAME = "epp"
# The engine role label the EPP's encode-, prefill- and decode-filter select on.
ROLE_LABEL = "llm-d.ai/role"
# The label that names each engine by its Router id (ve-0, pd-3, ...), so the
# EPP's header-label-affinity-scorer can match a call's placement hint.
ROUTER_ID_LABEL = "vllm-neuron.aws/epd-router-id"
# The encode weights. active-request-scorer gives a VE at most 1 for load. The
# placement hint outweighs load. mm-embeddings-cache-scorer gives CACHE_WEIGHT
# times the share of the call's tokens a VE holds, so a VE that holds a whole
# chunk wins it even from an idle VE that the hint names (3 > 1.2 + 1). A VE
# that holds part of a chunk beats the hinted VE above a 40% share when both
# are equally loaded, and above a 73% share when it is the busier one.
HINT_WEIGHT = 1.2
CACHE_WEIGHT = 3

_PROFILE_HEADER = "x-llm-d-epp-profile"
# placement.HINT_HEADER: the placement hint a logical target carries.
HINT_HEADER = "x-vllm-neuron-epd-hint"
_LOOPBACK = "127.0.0.1"


def find_binaries() -> tuple[Path, Path]:
    """Return (envoy, epp), each an executable file of the expected version.

    Reads LLMD_ENVOY_BIN and LLMD_EPP_BIN on every call, so they may be set
    after this module is imported. Runs each binary once to read its version
    (about 30 ms each).

    Raises:
        FileNotFoundError: If a binary is missing or not executable.
        RuntimeError: If a binary is not ENVOY_VERSION or EPP_VERSION. An epp
            built without llm-d's release ldflags has an empty build stamp, so
            it fails too.
    """
    found = []
    for env, default, flag, pattern, expected in (
        (
            ENVOY_BIN_ENV,
            ENVOY_BIN_DEFAULT,
            "--version",
            _ENVOY_VERSION_RE,
            ENVOY_VERSION,
        ),
        (EPP_BIN_ENV, EPP_BIN_DEFAULT, "--help", _EPP_VERSION_RE, EPP_VERSION),
    ):
        path = Path(os.environ.get(env) or default)
        if not (path.is_file() and os.access(path, os.X_OK)):
            raise FileNotFoundError(
                f"{path} is missing or not executable. {_INSTALL_HINT}"
            )
        version = _binary_version(path, flag, pattern)
        if version != expected:
            shown = repr(version) if version else "no version"
            raise RuntimeError(
                f"`{path} {flag}` reports {shown}, expected {expected!r}. "
                f"{_INSTALL_HINT}"
            )
        found.append(path)
    return found[0], found[1]


def _binary_version(path: Path, flag: str, pattern: re.Pattern[str]) -> str | None:
    """The version that `path flag` prints, or None if it prints none."""
    try:
        result = subprocess.run(
            [str(path), flag],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = pattern.search(result.stdout + result.stderr)
    return match.group(1) if match else None


@dataclass(frozen=True)
class GatewayEndpoint:
    """One engine the EPP may pick.

    role is the llm-d role label: "encode" for a VE, "decode" for a PD (or a D
    of the 3-way shape), "prefill" for a P of the 3-way shape. router_id is the
    engine's id in the Router (ve-0, p-1, d-2, ...), the value a placement hint
    names. None leaves the engine without one.
    """

    name: str
    port: int
    role: str
    router_id: str | None = None


@dataclass(frozen=True)
class GatewaySpec:
    """Everything needed to start the EPP and Envoy for one EPD stack.

    Args:
        endpoints: The VEs and PDs, in pool order.
        encoder_cache_tokens: Merged tokens each VE's encoder cache holds.
            The EPP keeps its own LRU per VE of this size, weighs each item by
            its placeholder length from the call body, and scores a VE by the
            share of the call's tokens it believes the VE still holds.
        decode_threshold_tokens: In-flight tokens at which token-load-scorer
            scores a PD (or a D) 0.
        prefill_threshold_tokens: The same for a P of the 3-way shape. Only
            used when the endpoints include a prefill role.
        envoy_port: Envoy's listener, the URL the Router calls.
        envoy_admin_port: Envoy's admin listener (readiness only).
        epp_grpc_port: The EPP's ext_proc listener.
        epp_health_port: The EPP's gRPC health listener.
        epp_metrics_port: The EPP's Prometheus listener.
    """

    endpoints: tuple[GatewayEndpoint, ...]
    encoder_cache_tokens: int
    decode_threshold_tokens: int
    prefill_threshold_tokens: int = 0
    envoy_port: int = 18900
    envoy_admin_port: int = 18901
    epp_grpc_port: int = 18902
    epp_health_port: int = 18903
    epp_metrics_port: int = 18904

    @property
    def has_prefill(self) -> bool:
        """True for the 3-way shape: the EPP gets a prefill profile."""
        return any(e.role == "prefill" for e in self.endpoints)

    @property
    def url(self) -> str:
        """The gateway URL the Router sends its calls to."""
        return f"http://{_LOOPBACK}:{self.envoy_port}"

    @property
    def ports(self) -> list[int]:
        return [
            self.envoy_port,
            self.envoy_admin_port,
            self.epp_grpc_port,
            self.epp_health_port,
            self.epp_metrics_port,
        ]

    @classmethod
    def for_topology(cls, topo: Any, **overrides: Any) -> "GatewaySpec":
        """Derive the endpoints and the EPP's model sizes from an EPDTopology.

        The VE cache size is what build_serve_cmd gives a VE: its
        encoder_cache_num_blocks less the scratch block, times
        encoder_cache_block_size. Pass encoder_cache_tokens to override.
        """
        # The decode role is the PD pool, or the D pool of the 3-way shape.
        # The Router ids follow server.py: ve-<i>, p-<i>, and pd-<i> (d-<i> in
        # the 3-way shape), in pool order.
        p_pool = list(getattr(topo, "p", []))
        decode_pool = [*topo.pd, *getattr(topo, "d", [])]
        decode_prefix = "d" if p_pool else "pd"
        endpoints = (
            tuple(
                GatewayEndpoint(e.label, e.port, "encode", f"ve-{i}")
                for i, e in enumerate(topo.ve)
            )
            + tuple(
                GatewayEndpoint(e.label, e.port, "prefill", f"p-{i}")
                for i, e in enumerate(p_pool)
            )
            + tuple(
                GatewayEndpoint(e.label, e.port, "decode", f"{decode_prefix}-{i}")
                for i, e in enumerate(decode_pool)
            )
        )
        if "encoder_cache_tokens" not in overrides:
            overrides["encoder_cache_tokens"] = _ve_cache_tokens(topo)
        overrides.setdefault(
            "decode_threshold_tokens", topo.max_num_seqs * topo.max_model_len
        )
        # Each P of the 3-way shape runs one sequence.
        overrides.setdefault("prefill_threshold_tokens", topo.max_model_len)
        return cls(endpoints=endpoints, **overrides)


def _ve_cache_tokens(topo: Any) -> int:
    from .epd_common import _DEFAULT_CACHE_EMBEDS

    encoder_cfg = dict(topo.encoder_neuron_config or {})
    encoder_cfg.update(topo.ve_encoder_neuron_config or {})
    block_size = int(encoder_cfg.get("encoder_cache_block_size") or 1)
    num_blocks = int(
        encoder_cfg.get(
            "encoder_cache_num_blocks", _DEFAULT_CACHE_EMBEDS // block_size + 1
        )
    )
    # One block is padding scratch, not cache.
    return max(1, (num_blocks - 1) * block_size)


def endpoints_file(spec: GatewaySpec) -> dict[str, Any]:
    """The EPP file-discovery endpoints file."""
    return {
        "endpoints": [
            {
                "name": e.name,
                "address": _LOOPBACK,
                "port": str(e.port),
                "labels": {
                    ROLE_LABEL: e.role,
                    **({ROUTER_ID_LABEL: e.router_id} if e.router_id else {}),
                },
            }
            for e in spec.endpoints
        ]
    }


def epp_config(spec: GatewaySpec, endpoints_path: str) -> dict[str, Any]:
    """The EPP's EndpointPickerConfig: one scheduling profile per call kind.

    header-profile-handler runs the profile the x-llm-d-epp-profile header
    names. A call without the header, or with any other value, is rejected.
    Affinity outweighs load on encode, and load decides among VEs that hold
    none of a chunk. A call's placement hint (HINT_HEADER, from EppPolicy)
    sits between the two: it outweighs load, so a request's chunks stay one
    per VE, and a VE that holds the whole chunk outweighs the hint and any
    load (HINT_WEIGHT, CACHE_WEIGHT). The 3-way shape adds a prefill profile,
    which places the P call by load as the decode profile places the D call.

    Every score comes from the EPP's own request accounting, so the EPP
    scrapes no engine /metrics (injectDefaults false). token-producer's
    default estimate backend reads the token ids and placeholders from the
    call body; it renders nothing.

    The EPP also adds its default utilization-detector filter to each profile.
    With no scraped metrics it sees every engine as stale and keeps them all,
    its fail-open rule, so it never removes a candidate here.
    """
    prefill_plugins: list[dict[str, Any]] = []
    prefill_profiles: list[dict[str, Any]] = []
    if spec.has_prefill:
        prefill_plugins = [
            {"type": "prefill-filter"},
            {
                "name": "prefill-token-load-scorer",
                "type": "token-load-scorer",
                "parameters": {"queueThresholdTokens": spec.prefill_threshold_tokens},
            },
        ]
        prefill_profiles = [
            {
                "name": "prefill",
                "plugins": [
                    {"pluginRef": "prefill-filter"},
                    {"pluginRef": "active-request-scorer", "weight": 1},
                    {"pluginRef": "prefill-token-load-scorer", "weight": 1},
                    {"pluginRef": "max-score-picker"},
                ],
            }
        ]
    return {
        "apiVersion": "llm-d.ai/v1",
        "kind": "EndpointPickerConfig",
        "plugins": [
            {
                "name": "endpoints",
                "type": "file-discovery",
                "parameters": {"path": endpoints_path, "watchFile": False},
            },
            {
                "type": "header-profile-handler",
                "parameters": {"headerName": _PROFILE_HEADER},
            },
            {"type": "encode-filter"},
            {"type": "decode-filter"},
            {"type": "token-producer"},
            {
                "type": "mm-embeddings-cache-producer",
                "parameters": {
                    "cacheSizeInEmbeddingsPerServer": spec.encoder_cache_tokens
                },
            },
            {"type": "mm-embeddings-cache-scorer"},
            {
                "type": "header-label-affinity-scorer",
                "parameters": {
                    "headerName": HINT_HEADER,
                    "labelKey": ROUTER_ID_LABEL,
                    "stampResponseHeader": False,
                },
            },
            {"type": "active-request-scorer"},
            {
                "type": "token-load-scorer",
                "parameters": {"queueThresholdTokens": spec.decode_threshold_tokens},
            },
            {"type": "max-score-picker"},
            *prefill_plugins,
        ],
        "dataLayer": {
            "injectDefaults": False,
            "discovery": {"endpoints": {"pluginRef": "endpoints"}},
        },
        "schedulingProfiles": [
            {
                "name": "encode",
                "plugins": [
                    {"pluginRef": "encode-filter"},
                    {
                        "pluginRef": "mm-embeddings-cache-scorer",
                        "weight": CACHE_WEIGHT,
                    },
                    {
                        "pluginRef": "header-label-affinity-scorer",
                        "weight": HINT_WEIGHT,
                    },
                    {"pluginRef": "active-request-scorer", "weight": 1},
                    {"pluginRef": "max-score-picker"},
                ],
            },
            {
                "name": "decode",
                "plugins": [
                    {"pluginRef": "decode-filter"},
                    {"pluginRef": "active-request-scorer", "weight": 1},
                    {"pluginRef": "token-load-scorer", "weight": 1},
                    {"pluginRef": "max-score-picker"},
                ],
            },
            *prefill_profiles,
        ],
    }


# One access-log line per call. The two COMMON_DURATION spans are what the
# gateway adds: request side, from the last request byte in to the first byte
# sent to the engine (ext_proc and the EPP's pick); response side, from the
# engine's first byte to the first byte sent back to the Router.
_ACCESS_LOG_FORMAT = {
    "start": "%START_TIME(%s.%6f)%",
    "path": "%REQ(:PATH)%",
    "profile": f"%REQ({_PROFILE_HEADER.upper()})%",
    "request_id": "%REQ(X-REQUEST-ID)%",
    "upstream": "%UPSTREAM_HOST%",
    "code": "%RESPONSE_CODE%",
    "flags": "%RESPONSE_FLAGS%",
    "req_bytes": "%BYTES_RECEIVED%",
    "resp_bytes": "%BYTES_SENT%",
    "duration_ms": "%DURATION%",
    "req_path_us": "%COMMON_DURATION(DS_RX_END:US_TX_BEG:us)%",
    "resp_path_us": "%COMMON_DURATION(US_RX_BEG:DS_TX_BEG:us)%",
    "upstream_ms": "%COMMON_DURATION(US_TX_BEG:US_RX_END:ms)%",
}


def envoy_config(spec: GatewaySpec, access_log_path: str) -> dict[str, Any]:
    """Envoy: one 127.0.0.1 listener, ext_proc to the EPP, ORIGINAL_DST upstream.

    The EPP answers each call with the x-gateway-destination-endpoint header,
    and the ORIGINAL_DST cluster forwards the call to that engine. A call
    without the profile header gets a 404 here and never reaches an engine.
    If the EPP is down or rejects the call, Envoy returns the error to the
    Router (failure_mode_allow stays false), so nothing falls back to HRW.
    """
    ext_proc = {
        "name": "envoy.filters.http.ext_proc",
        "typed_config": {
            "@type": "type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor",
            "grpc_service": {
                "envoy_grpc": {
                    "cluster_name": "epp",
                    "authority": f"{_LOOPBACK}:{spec.epp_grpc_port}",
                },
                "timeout": "10s",
            },
            "processing_mode": {
                "request_header_mode": "SEND",
                "response_header_mode": "SEND",
                "request_body_mode": "FULL_DUPLEX_STREAMED",
                "response_body_mode": "FULL_DUPLEX_STREAMED",
                "request_trailer_mode": "SEND",
                "response_trailer_mode": "SEND",
            },
            "message_timeout": "600s",
            "failure_mode_allow": False,
        },
    }
    route_timeout = {"timeout": "3600s", "idle_timeout": "3600s"}
    hcm = {
        "@type": "type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
        "stat_prefix": "epd",
        # Keep the Router's per-call x-request-id, so each access-log line
        # joins its Router phase record.
        "preserve_external_request_id": True,
        "access_log": [
            {
                "name": "envoy.access_loggers.file",
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.access_loggers.file.v3.FileAccessLog",
                    "path": access_log_path,
                    "log_format": {"json_format": _ACCESS_LOG_FORMAT},
                },
            }
        ],
        "route_config": {
            "name": "epd",
            "virtual_hosts": [
                {
                    "name": "epd",
                    "domains": ["*"],
                    "routes": [
                        {
                            "match": {
                                "prefix": "/",
                                "headers": [
                                    {"name": _PROFILE_HEADER, "present_match": True}
                                ],
                            },
                            "route": {
                                "cluster": "original_destination_cluster",
                                **route_timeout,
                            },
                        },
                        {
                            "match": {"prefix": "/"},
                            "direct_response": {"status": 404},
                            "typed_per_filter_config": {
                                "envoy.filters.http.ext_proc": {
                                    "@type": "type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExtProcPerRoute",
                                    "disabled": True,
                                }
                            },
                        },
                    ],
                }
            ],
        },
        "http_filters": [
            ext_proc,
            {
                "name": "envoy.filters.http.router",
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.filters.http.router.v3.Router"
                },
            },
        ],
    }

    def _addr(port: int) -> dict[str, Any]:
        return {"socket_address": {"address": _LOOPBACK, "port_value": port}}

    return {
        "admin": {"address": _addr(spec.envoy_admin_port)},
        "static_resources": {
            "listeners": [
                {
                    "name": "epd",
                    "address": _addr(spec.envoy_port),
                    "filter_chains": [
                        {
                            "filters": [
                                {
                                    "name": "envoy.filters.network.http_connection_manager",
                                    "typed_config": hcm,
                                }
                            ]
                        }
                    ],
                }
            ],
            "clusters": [
                {
                    "name": "epp",
                    "type": "STATIC",
                    "connect_timeout": "10s",
                    "typed_extension_protocol_options": {
                        "envoy.extensions.upstreams.http.v3.HttpProtocolOptions": {
                            "@type": "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions",
                            "explicit_http_config": {"http2_protocol_options": {}},
                        }
                    },
                    "load_assignment": {
                        "cluster_name": "epp",
                        "endpoints": [
                            {
                                "lb_endpoints": [
                                    {"endpoint": {"address": _addr(spec.epp_grpc_port)}}
                                ]
                            }
                        ],
                    },
                },
                {
                    "name": "original_destination_cluster",
                    "type": "ORIGINAL_DST",
                    "connect_timeout": "30s",
                    "lb_policy": "CLUSTER_PROVIDED",
                    "original_dst_lb_config": {
                        "use_http_header": True,
                        "http_header_name": "x-gateway-destination-endpoint",
                    },
                    # Close idle upstream connections before the engines'
                    # uvicorn keep-alive (5 s) does, so Envoy never reuses a
                    # connection the engine is closing.
                    "typed_extension_protocol_options": {
                        "envoy.extensions.upstreams.http.v3.HttpProtocolOptions": {
                            "@type": "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions",
                            "common_http_protocol_options": {"idle_timeout": "2s"},
                            "explicit_http_config": {"http_protocol_options": {}},
                        }
                    },
                },
            ],
        },
    }


def epp_cmd(epp: Path, spec: GatewaySpec, config_path: str) -> list[str]:
    """The EPP command line. Plain-text gRPC on the host's own network."""
    return [
        str(epp),
        "--config-file",
        config_path,
        "--pool-name",
        "epd",
        "--grpc-port",
        str(spec.epp_grpc_port),
        "--grpc-health-port",
        str(spec.epp_health_port),
        "--metrics-port",
        str(spec.epp_metrics_port),
        "--secure-serving=false",
        "--enable-pprof=false",
        "--tracing=false",
        # header-profile-handler is an Alpha plugin in v1.0.0.
        "--allow-experimental-plugins",
    ]


def envoy_cmd(envoy: Path, config_path: str) -> list[str]:
    # Two workers is plenty for the Router's call rate, and the engines'
    # driver processes keep the rest of the host. No hot restart, so two
    # stacks on one host do not share Envoy's shared-memory domain. The access
    # log reaches the file within a second rather than Envoy's default 10.
    return [
        str(envoy),
        "-c",
        config_path,
        "--concurrency",
        "2",
        "--disable-hot-restart",
        "--file-flush-interval-msec",
        "1000",
    ]


# The EPP exports one series per endpoint in its datastore.
_ENDPOINT_SERIES = re.compile(
    r'^llm_d_epp_per_endpoint_queue_size\{[^}]*model_server_endpoint="([^"]+)"', re.M
)


def _epp_ready(spec: GatewaySpec) -> bool:
    """True once the EPP's datastore holds every endpoint from the file."""
    try:
        text = requests.get(
            f"http://{_LOOPBACK}:{spec.epp_metrics_port}/metrics", timeout=5
        ).text
    except requests.RequestException:
        return False
    loaded = set(_ENDPOINT_SERIES.findall(text))
    return loaded == {e.name for e in spec.endpoints}


def _envoy_ready(spec: GatewaySpec) -> bool:
    try:
        response = requests.get(
            f"http://{_LOOPBACK}:{spec.envoy_admin_port}/ready", timeout=5
        )
    except requests.RequestException:
        return False
    return bool(response.status_code == 200)


def _log_tail(log_path: str, lines: int = 5) -> str:
    try:
        with open(log_path, errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return ""


def _ports_in_use(ports: list[int]) -> list[int]:
    """The ports where something already accepts a connection on loopback.

    A connect probe, not a bind: the EPP and Envoy listen on loopback too.
    """
    busy = []
    for port in ports:
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex((_LOOPBACK, port)) == 0:
                busy.append(port)
    return busy


def _wait(check, proc: subprocess.Popen, label: str, log_path: str, timeout_s: float):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            # The tail usually names the cause (a port in use, a bad config), so
            # a log that keeps only the exception still shows it.
            raise RuntimeError(
                f"{label} exited with code {proc.returncode} before becoming "
                f"ready; see {log_path}. Last lines:\n{_log_tail(log_path)}"
            )
        # Ready only while the process runs: a check that passes against
        # another process on the same port does not count.
        if check() and proc.poll() is None:
            return
        time.sleep(0.5)
    raise RuntimeError(f"{label} not ready after {timeout_s:.0f}s; see {log_path}")


@contextmanager
def _process(cmd: list[str], log_path: str, label: str, http_ports: list[int]):
    with open(log_path, "w") as log_f:
        print(f"    [{label}] launch → {log_path}", flush=True)
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            yield proc
        finally:
            terminate_process_tree(proc.pid, name=label, timeout=30)
            wait_for_ports_released(http_ports, host=_LOOPBACK, timeout=60)


@contextmanager
def run_llmd_gateway(
    spec: GatewaySpec,
    *,
    artifacts_dir: str,
    ready_timeout_s: float = 120.0,
) -> Iterator[str]:
    """Start the EPP, then Envoy; yield the gateway URL; stop both on exit.

    Writes endpoints.json, epp_config.json and envoy.json to
    artifacts_dir/llmd/, with epp.log, envoy.log and the per-call
    envoy_access.jsonl beside them.
    """
    envoy, epp = find_binaries()
    busy = _ports_in_use(spec.ports)
    if busy:
        # Most likely an EPP or Envoy left by a killed run. Its readiness
        # answers would pass for the new processes, which then fail to bind.
        raise RuntimeError(
            f"The gateway ports {busy} already accept connections, likely an EPP "
            "or Envoy left by an earlier run. Stop it (see Clean up in the EPD "
            "tutorial) and start again."
        )
    work = Path(artifacts_dir) / "llmd"
    work.mkdir(parents=True, exist_ok=True)
    endpoints_path = work / "endpoints.json"
    epp_config_path = work / "epp_config.json"
    envoy_config_path = work / "envoy.json"
    endpoints_path.write_text(json.dumps(endpoints_file(spec), indent=2) + "\n")
    epp_config_path.write_text(
        json.dumps(epp_config(spec, str(endpoints_path)), indent=2) + "\n"
    )
    envoy_config_path.write_text(
        json.dumps(envoy_config(spec, str(work / "envoy_access.jsonl")), indent=2)
        + "\n"
    )

    with ExitStack() as stack:
        epp_log = str(work / "epp.log")
        epp_proc = stack.enter_context(
            _process(
                epp_cmd(epp, spec, str(epp_config_path)),
                epp_log,
                "epp",
                [spec.epp_metrics_port],
            )
        )
        _wait(lambda: _epp_ready(spec), epp_proc, "epp", epp_log, ready_timeout_s)

        envoy_log = str(work / "envoy.log")
        envoy_proc = stack.enter_context(
            _process(
                envoy_cmd(envoy, str(envoy_config_path)),
                envoy_log,
                "envoy",
                [spec.envoy_port, spec.envoy_admin_port],
            )
        )
        _wait(
            lambda: _envoy_ready(spec), envoy_proc, "envoy", envoy_log, ready_timeout_s
        )
        print(f"    [llmd] gateway ready at {spec.url}", flush=True)
        yield spec.url
