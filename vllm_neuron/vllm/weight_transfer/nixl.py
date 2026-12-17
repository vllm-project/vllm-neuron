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

"""Full-model weight transfer via NIXL LIBFABRIC on Neuron."""

import base64
import copy
import json
import math
import os
import struct
import tempfile
import uuid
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

_SAFETENSORS_DTYPES = {
    torch.float32: "F32",
    torch.bfloat16: "BF16",
    torch.float16: "F16",
}


class NixlTrainerInitInfo(TrainerInitInfo):
    backend = "nixl"


@dataclass
class NixlInitInfo(WeightTransferInitInfo):
    agent_metadata: str
    descs: str
    header: dict


def _new_agent():
    from nixl._api import nixl_agent, nixl_agent_config

    return nixl_agent(
        f"neuron-{uuid.uuid4()}", nixl_agent_config(backends=["LIBFABRIC"])
    )


class NixlTrainerWeightTransferEngine(TrainerWeightTransferEngine[NixlTrainerInitInfo]):
    """Stage a complete checkpoint on rank zero for all workers to read."""

    init_info_cls = NixlTrainerInitInfo

    @classmethod
    def trainer_init(
        cls,
        init_info: NixlTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ):
        if source is None:
            raise ValueError("NIXL requires a full-model weight source")
        engine = cls(client=client, source=source, is_sender=init_info.is_sender)
        metadata = source.metadata()
        if engine.is_sender:
            engine._register_buffer(metadata)
        return engine

    def _register_buffer(self, metadata):
        # Align each tensor to its element size by placing wider dtypes first.
        header = {}
        self._slots = {}
        offset = 0
        for param in sorted(metadata, key=lambda p: -p.dtype.itemsize):
            name, dtype, shape = param.name, param.dtype, param.shape
            if dtype not in _SAFETENSORS_DTYPES:
                raise ValueError(f"Unsupported NIXL weight dtype for {name}: {dtype}")
            end = offset + math.prod(shape) * dtype.itemsize
            header[name] = {
                "dtype": _SAFETENSORS_DTYPES[dtype],
                "shape": shape,
                "data_offsets": [offset, end],
            }
            self._slots[name] = (offset, end, dtype, shape)
            offset = end
        self.buffer = torch.empty(offset, dtype=torch.uint8, device="cpu")
        self.agent = _new_agent()
        self.agent.register_memory(self.agent.get_reg_descs(self.buffer))
        descs = self.agent.get_xfer_descs(self.buffer)
        self.client.init_weight_transfer_engine(
            {
                "agent_metadata": base64.b64encode(
                    self.agent.get_agent_metadata()
                ).decode(),
                "descs": base64.b64encode(
                    self.agent.get_serialized_descs(descs)
                ).decode(),
                "header": header,
            }
        )

    @torch.no_grad()
    def send_weights(self) -> None:
        # All ranks participate in sharded sources' collectives.
        assert self.source is not None
        if not self.is_sender:
            for _ in self.source:
                pass
            return
        pending = set(self._slots)
        for name, tensor in self.source:
            pending.remove(name)
            begin, end, dtype, shape = self._slots[name]
            if tensor.shape != shape:
                raise ValueError(
                    f"Unexpected shape for {name}: {tensor.shape}, expected {shape}"
                )
            self.buffer[begin:end].view(dtype).view(shape).copy_(tensor)
        if pending:
            raise ValueError(
                f"Incomplete NIXL update, missing weights: {sorted(pending)}"
            )
        self.client.start_weight_update()
        self.client.update_weights({})
        self.client.finish_weight_update()

    def shutdown(self) -> None:
        self.agent = None
        self.buffer = None


class NixlWeightTransferEngine(
    WeightTransferEngine[NixlInitInfo, WeightTransferUpdateInfo]
):
    """Read a full checkpoint into shared memory and load this rank's shard."""

    init_info_cls = NixlInitInfo
    update_info_cls = WeightTransferUpdateInfo
    _weights_dir = None
    _active = False

    def init_transfer_engine(self, init_info: NixlInitInfo) -> None:
        self.shutdown()
        header = json.dumps(init_info.header).encode()
        # Align the safetensors data section to eight bytes.
        header += b" " * (-len(header) % 8)
        data_size = max(entry["data_offsets"][1] for entry in init_info.header.values())
        file_size = 8 + len(header) + data_size
        # Deleted when a new trainer connects, which replaces it, or when the worker exits
        self._weights_dir = tempfile.TemporaryDirectory(
            prefix="neuron-weights-", dir="/dev/shm"
        )
        path = os.path.join(self._weights_dir.name, "model.safetensors")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(header)) + header)
            f.truncate(file_size)
        # The NIXL READ lands in the file itself, which `load_weights` then reads from the page cache
        weights = torch.from_file(path, shared=True, size=file_size, dtype=torch.uint8)[
            8 + len(header) :
        ]

        self._nixl = _new_agent()
        self._nixl.register_memory(self._nixl.get_reg_descs(weights))
        self._local_descs = self._nixl.get_xfer_descs(weights)
        self._remote_descs = self._nixl.deserialize_descs(
            base64.b64decode(init_info.descs)
        )
        self._remote_agent = self._nixl.add_remote_agent(
            base64.b64decode(init_info.agent_metadata)
        )
        self._weights = weights  # keep the registered mapping alive
        self._tied = "lm_head.weight" not in init_info.header

    def start_weight_update(self) -> None:
        if self._weights_dir is None or self._active:
            raise RuntimeError("NIXL requires an initialized, idle transfer engine")
        self._active = True

    def receive_weights(self, update_info: WeightTransferUpdateInfo) -> None:
        if not self._active:
            raise RuntimeError("Call start_weight_update before update_weights")
        try:
            self._read_checkpoint()
        except Exception:
            self._active = False
            raise

    def _read_checkpoint(self) -> None:
        from vllm.config import set_current_vllm_config

        handle = self._nixl.initialize_xfer(
            "READ", self._local_descs, self._remote_descs, self._remote_agent
        )
        try:
            state = self._nixl.transfer(handle)
            while state == "PROC":
                state = self._nixl.check_xfer_state(handle)
        finally:
            handle.release()
        if state != "DONE":
            raise RuntimeError(
                f"NIXL READ of the trainer's weights failed (state {state})."
            )

        # The live parameters lost their weight loaders in `load_state_dict(assign=True)`, so the file is loaded into
        # a fresh replica, built on `meta` like the original, and copied over: in place, so the compiled graphs keep
        # pointing at the same tensors.
        model = self.model
        hf_config = copy.copy(self.vllm_config.model_config.hf_config)
        if self._tied:
            # vLLM unties the embeddings when the checkpoint on disk has an `lm_head` (e.g. Qwen3-0.6B), but the trainer
            # sends tied weights once. Tying them again loads the `lm_head` from the embeddings.
            hf_config.tie_word_embeddings = True
        with set_current_vllm_config(self.vllm_config):
            with torch.device("meta"):
                staged = type(model).from_configs(hf_config, self.neuron_config)
            staged.load_weights(self._weights_dir.name, torch.device("cpu"), None)
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, tensor in staged.named_parameters():
                params[name].copy_(tensor)

    def finish_weight_update(self) -> None:
        if not self._active:
            raise RuntimeError("No active NIXL weight update")
        self._active = False

    def shutdown(self) -> None:
        self._active = False
        if self._weights_dir is not None:
            self._nixl = None
            self._weights = None
            self._weights_dir.cleanup()
            self._weights_dir = None
