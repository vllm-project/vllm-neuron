# SPDX-License-Identifier: Apache-2.0
# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stream named Hugging Face weights via NIXL LIBFABRIC on Neuron."""

import base64
import math
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
    WeightSource,
    VLLMWeightSyncClient,
)

_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class NixlTrainerInitInfo(TrainerInitInfo):
    backend = "nixl"


@dataclass
class NixlInitInfo(WeightTransferInitInfo):
    agent_metadata: str
    buffer_size: int
    tied_embeddings: bool


@dataclass
class NixlUpdateInfo(WeightTransferUpdateInfo):
    name: str
    dtype: str
    shape: list[int]
    descs: str


def _new_agent():
    from nixl._api import nixl_agent, nixl_agent_config

    return nixl_agent(
        f"neuron-{uuid.uuid4()}", nixl_agent_config(backends=["LIBFABRIC"])
    )


class _StagingBuffer:
    """One reusable host registration per process, sized for the largest tensor."""

    def __init__(self, size: int):
        self.data = torch.empty(size, dtype=torch.uint8, device="cpu")
        self.agent = _new_agent()
        self.registration = self.agent.register_memory(self.data)

    def view(self, dtype: str, shape: list[int]) -> torch.Tensor:
        if dtype not in _DTYPES:
            raise ValueError(f"Unsupported NIXL weight dtype: {dtype}")
        size = math.prod(shape) * _DTYPES[dtype].itemsize
        if size > self.data.numel() or any(dim < 0 for dim in shape):
            raise ValueError(f"Invalid NIXL weight shape: {shape}")
        return self.data[:size].view(_DTYPES[dtype]).view(shape)

    def close(self):
        self.agent.deregister_memory(self.registration)


class NixlTrainerWeightTransferEngine(TrainerWeightTransferEngine[NixlTrainerInitInfo]):
    """Rank zero stages each tensor until all inference workers have read it."""

    init_info_cls = NixlTrainerInitInfo
    _buffer = None
    _active = False

    @classmethod
    def trainer_init(
        cls,
        init_info: NixlTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ):
        if source is None:
            raise ValueError("NIXL requires a weight source")
        engine = cls(client=client, source=source, is_sender=init_info.is_sender)
        engine._params = {param.name: param for param in source.metadata()}
        for param in engine._params.values():
            if param.dtype not in _DTYPES.values():
                raise ValueError(
                    f"Unsupported NIXL weight dtype for {param.name}: {param.dtype}"
                )
        if engine.is_sender:
            size = max(
                math.prod(p.shape) * p.dtype.itemsize for p in engine._params.values()
            )
            engine._buffer = _StagingBuffer(size)
            try:
                client.init_weight_transfer_engine(
                    {
                        "agent_metadata": base64.b64encode(
                            engine._buffer.agent.get_agent_metadata()
                        ).decode(),
                        "buffer_size": size,
                        "tied_embeddings": "model.embed_tokens.weight" in engine._params
                        and "lm_head.weight" not in engine._params,
                    }
                )
            except Exception:
                engine.shutdown()
                raise
        return engine

    @contextmanager
    def weight_update(self):
        """Group multiple named updates into one worker update session."""
        if self._active:
            raise RuntimeError("A weight update is already active")
        if self.is_sender:
            self.client.start_weight_update()
        self._active = True
        try:
            yield
        finally:
            self._active = False
            if self.is_sender:
                self.client.finish_weight_update()

    @torch.no_grad()
    def update_named_param(self, name: str, weight: torch.Tensor) -> None:
        """Send a single full HF tensor, optionally inside weight_update()."""
        if not self.is_sender:
            return
        param = self._params[name]
        if weight.shape != tuple(param.shape):
            raise ValueError(
                f"{name}: expected shape {param.shape}, got {weight.shape}"
            )
        dtype = str(param.dtype).removeprefix("torch.")
        shape = list(weight.shape)
        with nullcontext() if self._active else self.weight_update():
            view = self._buffer.view(dtype, shape)
            view.copy_(weight)
            agent = self._buffer.agent
            descs = agent.get_serialized_descs(agent.get_xfer_descs(view.reshape(-1)))
            # The RPC returns only after every worker has consumed this buffer.
            self.client.update_weights(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": shape,
                    "descs": base64.b64encode(descs).decode(),
                }
            )

    def send_weights(self) -> None:
        """All ranks iterate the source to participate in FSDP gathers."""
        assert self.source is not None
        pending = set(self._params)
        with self.weight_update():
            for name, tensor in self.source:
                pending.remove(name)
                self.update_named_param(name, tensor)
            if pending:
                raise ValueError(
                    f"Incomplete NIXL update, missing weights: {sorted(pending)}"
                )

    def shutdown(self) -> None:
        if self._buffer is not None:
            self._buffer.close()
            self._buffer = None


class NixlWeightTransferEngine(WeightTransferEngine[NixlInitInfo, NixlUpdateInfo]):
    """Read one tensor per request and apply the checkpoint loader for this rank."""

    init_info_cls = NixlInitInfo
    update_info_cls = NixlUpdateInfo
    _buffer = None
    _active = False

    def init_transfer_engine(self, init_info: NixlInitInfo) -> None:
        self.shutdown()
        if not hasattr(self.model, "named_weight_loader"):
            raise RuntimeError(
                "NIXL requires a model loaded with named weight updates enabled"
            )
        self._buffer = _StagingBuffer(init_info.buffer_size)
        try:
            self._remote_agent = self._buffer.agent.add_remote_agent(
                base64.b64decode(init_info.agent_metadata)
            )
        except Exception:
            self.shutdown()
            raise
        self._tied = init_info.tied_embeddings

    def start_weight_update(self) -> None:
        if self._buffer is None or self._active:
            raise RuntimeError("NIXL requires an initialized, idle transfer engine")
        self._active = True

    def receive_weights(self, update_info: NixlUpdateInfo) -> None:
        if not self._active:
            raise RuntimeError("Call start_weight_update before update_weights")
        weight = self._buffer.view(update_info.dtype, update_info.shape)
        agent = self._buffer.agent
        local = agent.get_xfer_descs(weight.reshape(-1))
        remote = agent.deserialize_descs(base64.b64decode(update_info.descs))
        handle = agent.initialize_xfer("READ", local, remote, self._remote_agent)
        try:
            state = agent.transfer(handle)
            while state == "PROC":
                state = agent.check_xfer_state(handle)
        finally:
            handle.release()
        if state != "DONE":
            raise RuntimeError(f"NIXL READ failed (state {state}).")

        loader = self.model.named_weight_loader
        loader.load_named_weight(update_info.name, weight)
        # Some checkpoints store a separate head even when the trainer ties it.
        if (
            self._tied
            and update_info.name == "model.embed_tokens.weight"
            and "lm_head.weight" in loader
        ):
            loader.load_named_weight("lm_head.weight", weight)

    def finish_weight_update(self) -> None:
        if not self._active:
            raise RuntimeError("No active NIXL weight update")
        self._active = False

    def shutdown(self) -> None:
        self._active = False
        if self._buffer is not None:
            self._buffer.close()
            self._buffer = None
