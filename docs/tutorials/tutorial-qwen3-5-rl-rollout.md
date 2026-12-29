# Tutorial: Set up a Trainium rollout server for RL training (Qwen3.5)

<!-- meta: description: Set up a Trn2 instance as the rollout sampler for SkyRL LoRA training with ART's weight refresh, serving Qwen3.6/3.8-27B with full-vocabulary NKI sampling. -->
<!-- meta: keywords: RL, rollout, SkyRL, ART, LoRA, weight refresh, Qwen3.5, Qwen3.8-27B, NKI sampling, Trn2, Neuron 2.34 -->
<!-- meta: date_updated: 2026-12-29 -->
<!-- Content type: procedural-tutorial -->

This tutorial sets up one Trn2 instance as the rollout server of an RL
training run. The server samples with Qwen3.6-27B or Qwen3.8-27B. It returns
the logprob of each sampled token, and it loads each new LoRA checkpoint
from the trainer without a restart.

## Overview

The training run has two sides:

- **Trainer**, on GPUs: SkyRL trains a LoRA adapter with FSDP or Megatron.
  After each step, it uploads the adapter to S3 and sends its sampling
  requests to the rollout server. The trainer's setup belongs to the RL
  framework. See
  [ART's SkyRL serving guide](https://github.com/awslabs/agentcore-rl-toolkit)
  (`src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/README.md`).
- **Rollout server**, on Trainium (this tutorial): `vllm serve` with ART's
  sampling plugins. A request that names a new checkpoint makes the server
  download the adapter, merge it into the base model on the CPU, and load the
  merged weights on every worker.

The server uses full-vocabulary NKI sampling
(`"stochastic_sampling_backend": "nki"`). It samples in the model graph with
async scheduling and returns each sampled token's logprob. See
[Full-vocabulary NKI sampling](../guides/reference-configuration.md#full-vocabulary-nki-sampling).

The layout in this tutorial is the one of the AppWorld RL run in ART's
hybrid training example (`examples/trn_gpu_hybrid_training`): eight
data-parallel engines of eight logical NeuronCores each (all 64 cores of a
`trn2.48xlarge` at LNC 2), 16 sequences per engine, 64K context.

## Prerequisites

- A `trn2.48xlarge` instance launched from the AWS Deep Learning AMI
  **Deep Learning AMI Neuron PyTorch Inference vLLM 0.32.0.1.4.0 (Ubuntu 24.04)**
  (Neuron SDK 2.34.1). Find its ID in your region with:

  ```bash
  aws ssm get-parameter --region REGION \
      --name /aws/service/neuron/dlami/pytorch-inference-vllm-0.32.0.1.4.0/ubuntu-24.04/latest/image_id \
      --query Parameter.Value --output text
  ```

  - The AMI provides the Neuron driver, runtime, collectives and tools.
  - It also provides the Python environment
    `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_4_0`, with vLLM
    0.32.0, vLLM Neuron 0.32.0.1.4.0, the Neuron compiler and NKI. The
    multi-framework **Deep Learning AMI Neuron (Ubuntu 24.04)** of the same
    SDK has the same environment.
- An instance role with `s3:GetObject` on the trainer's checkpoint prefix. Add
  `s3:ListBucket` to get a 404 instead of a 403 for a missing checkpoint.
- Network access from the trainer to the server port (8000 below), and from
  the instance to S3, GitHub and Hugging Face. The ART guide lists the network
  rules and the shared API key under "Network and permissions".

## Step 1: Mount local NVMe storage

The checkpoint (about 56 GB) and the merged checkpoints go on local NVMe:

- the root volume has about 50 GB free, which does not fit the checkpoint;
- reading from local disk keeps the weight refresh short.

The AMI leaves the instance-store disks unformatted. Pick an empty 1.7 TB
disk from `lsblk`; the root volume is usually `nvme0n1`.

```bash
lsblk
sudo mkfs.ext4 -F /dev/nvme1n1
sudo mkdir -p /mnt/nvme && sudo mount /dev/nvme1n1 /mnt/nvme && sudo chown "$USER" /mnt/nvme
```

The instance store is erased when the instance stops. Download the
checkpoint again after a stop.

## Step 2: Install this branch, ART's plugins and the merge dependencies

Activate the AMI's vLLM environment and install this branch over its
vllm-neuron. `--no-deps` keeps the Neuron packages of the AMI. Install it as a
regular package, not with `-e`: ART's serving folder, which Step 4 puts on
`PYTHONPATH`, has a `vllm_neuron/` folder that hides an editable install, and
vLLM then fails to load the plugin (`module 'vllm_neuron' has no attribute
'register'`).

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_4_0/bin/activate
cd /mnt/nvme
git clone https://github.com/vllm-project/vllm-neuron.git
git -C vllm-neuron fetch origin pull/131/head && git -C vllm-neuron checkout FETCH_HEAD
pip install --no-deps ./vllm-neuron
pip install peft==0.18.1 accelerate==1.15.0   # ART's CPU merge of the LoRA adapter
git clone https://github.com/awslabs/agentcore-rl-toolkit.git
python -m pip show vllm vllm-neuron neuronx-cc | grep -E "^(Name|Version|Location)"
```

`pip show` should list vllm-neuron 0.32.0.1.3.0, this branch's version, in
place of the AMI's 0.32.0.1.4.0. Reinstall it after changing the checkout.
The environment is owned by the default `ubuntu` user, so the installs do not
need `sudo`.

On a new instance, the first `import vllm_neuron` (and the first server start)
can take several minutes before anything is logged. EBS loads the AMI's blocks
on their first read. Later imports take seconds.

## Step 3: Download the base checkpoint

```bash
hf download Qwen/Qwen3.8-27B --local-dir /mnt/nvme/models/Qwen3.8-27B
```

`Qwen/Qwen3.6-27B` has the same architecture. The server reads this
directory as the immutable base. Each checkpoint from the trainer is merged
into a copy under the merged-checkpoints directory, and the base itself is
never modified.

## Step 4: Start the rollout server

```bash
export PYTHONPATH=/mnt/nvme/agentcore-rl-toolkit/src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving
export TOKENIZERS_PARALLELISM=false TORCH_DEVICE_BACKEND_AUTOLOAD=0
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_VISIBLE_DEVICES=0-63   # TP8 x DP8: all 64 logical cores
export NEURON_SKIP_EFA_AFFINITY=1 FI_EFA_FORK_SAFE=1            # the instance has no EFA interface
# The first start compiles every graph; these keep vLLM from timing out meanwhile.
export VLLM_ENGINE_READY_TIMEOUT_S=14400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=14400
export VLLM_NEURON_COMPILATION_TIMEOUT=14400 VLLM_RPC_TIMEOUT=100000
export VLLM_NEURON_WORKER_TERMINATION_TIMEOUT=60
# Qwen3.5 decode kernels and data-parallel routing of the RL run.
export VLLM_NEURON_BACKEND_DELTANET_DECODE_CONV_IN_KERNEL=1
export VLLM_NEURON_BACKEND_QWEN3_5_ATTN_DECODE_KERNEL=tkg
export VLLM_NEURON_DP_PREFIX_AFFINITY=1
# ART's weight refresh.
export ART_BASE_CHECKPOINT=/mnt/nvme/models/Qwen3.8-27B
export ART_MERGED_CHECKPOINTS_DIR=/mnt/nvme/merged
export ART_TRAINER_CHECKPOINTS_URI=s3://BUCKET/PREFIX   # the trainer's SKYRL_CHECKPOINTS_BASE
export AWS_REGION=REGION
export ART_SAMPLED_LOGPROBS_ONLY=1
export VLLM_API_KEY=SHARED_KEY               # the trainer's SKYRL_EXTERNAL_INFERENCE_API_KEY
mkdir -p "$ART_MERGED_CHECKPOINTS_DIR"

vllm serve "$ART_BASE_CHECKPOINT" --served-model-name initial --host PRIVATE_IP --port 8000 \
    --middleware skyrl_sampler.ModelResolver --worker-extension-cls skyrl_sampler.WeightRefreshWorker \
    --api-server-count 1 --trust-remote-code \
    --tensor-parallel-size 8 --data-parallel-size 8 --data-parallel-size-local 8 \
    --max-model-len 65536 --max-num-seqs 16 --max-num-batched-tokens 2048 \
    --enable-prefix-caching --async-scheduling \
    --logprobs-mode processed_logprobs --generation-config vllm \
    --additional-config '{"neuron_config": {"num_seqs_buckets": [1, 2, 4, 8, 16],
        "decode_context_length_buckets": [4096, 8192, 12288, 16384, 24576, 32768],
        "num_batched_tokens_buckets": [256, 512, 1024, 2048],
        "on_device_sampling_config": {}, "stochastic_sampling_backend": "nki"}}'
```

- **Variables.** Replace `PRIVATE_IP`, `BUCKET/PREFIX`, `REGION` and
  `SHARED_KEY`. Set `NEURON_SKIP_EFA_AFFINITY=1` only when the instance was
  launched without an EFA interface; without it, such a server stops at
  startup.
- **ART's plugins** come from the `skyrl_sampler` package of the ART checkout
  on `PYTHONPATH`.
  - `skyrl_sampler.ModelResolver` maps a model name of the form
    `<model id>_<checkpoint>` to a weight refresh. With
    `ART_SAMPLED_LOGPROBS_ONLY=1` it sends a completion's `logprobs` as 0,
    which is the value the NKI sampler computes.
  - `skyrl_sampler.WeightRefreshWorker` loads the merged weights on every
    worker.
  - ART's `serving/vllm_neuron/serve.sh` starts the same server from a serving
    profile. The hybrid training example has this layout as a profile.
- **Kernels.** `VLLM_NEURON_BACKEND_DELTANET_DECODE_CONV_IN_KERNEL=1` runs the
  DeltaNet decode convolution inside the in-place decode kernel, and `tkg` is
  the token-generation kernel for the full-attention layers (the default).
- **Startup.** The first start compiles every prefill and decode graph and
  runs each one once, then the server answers `GET /health`: about 60 minutes
  on a new instance. A later start with the same installation and flags
  reuses the compiled graphs in `$VLLM_CACHE_ROOT/neuron/`
  (`~/.cache/vllm/neuron/` by default) and still runs each graph once: about
  55 minutes.
- **Multi-turn agent rollouts.** `VLLM_NEURON_DP_PREFIX_AFFINITY=1` sends the
  next turn of a session to the engine that holds its prefix. See
  [Data-parallel routing](../guides/reference-configuration.md#data-parallel-routing).

## Step 5: Check the server

Send a request shaped like SkyRL's: a seed, temperature 1, the full
vocabulary (`top_k: -1`, `top_p: 1.0`), and `logprobs: 0`.

```bash
curl -s http://PRIVATE_IP:8000/v1/completions \
    -H "Authorization: Bearer $VLLM_API_KEY" -H "Content-Type: application/json" \
    -d '{"model": "initial", "prompt": "Question: What is 17 + 25?\nAnswer:",
         "max_tokens": 16, "temperature": 1.0, "top_k": -1, "top_p": 1.0,
         "seed": 0, "logprobs": 0}' | python -m json.tool
```

The response has one value in `choices[0].logprobs.token_logprobs` per
generated token. Sending the request again with the same seed returns the
same tokens. In a batch of a different composition, an occasional sequence
can still differ: the bf16 rounding depends on the batch.

The NKI sampler rejects `top_k`/`top_p` other than -1/1.0 with HTTP 400,
along with the other options listed in the reference. The engine keeps
serving after the rejection.

## Step 6: Connect the trainer and check a weight refresh

Point the trainer's external inference at `http://PRIVATE_IP:8000`, with the
same API key and the same checkpoints base. The first sampling request that
names a new checkpoint, for example `model_71d90030_ss1_seq4`, waits while
the server prepares it:

1. download the adapter archive from `ART_TRAINER_CHECKPOINTS_URI`;
2. merge it into the base on the CPU;
3. pause generation, load the weights on all 64 workers, and resume.

The server log then has a `weight_refresh` JSON line:

- `applied` should list 64 workers.
- `changed_parameters` counts the parameters whose values changed on each
  worker. It includes the 192 DeltaNet state buffers of Qwen3.8-27B, which
  every refresh resets. A value above 192 means the adapter changed weights.

A request that names a replaced version gets HTTP 409.

SkyRL's sampling client times out after 300 s, and the client then has to
retry the first request after each checkpoint. Keep the base checkpoint and
`ART_MERGED_CHECKPOINTS_DIR` on local NVMe; on remote storage the CPU merge
takes several minutes longer. An all-linear adapter changes most of the
model's weights (46 GB for Qwen3.8-27B):

- With ART's plugins at `decc355`, its refresh took 324 s, 276 s of it in the
  CPU merge, which runs on one thread. Each refresh also left about 6 GB of
  host memory per worker until Python's next full garbage collection, which
  ran a 64-worker server out of host memory at the ninth refresh of the RL
  run.
- ART versions with `ART_PREPARE_THREADS` merge on half the CPUs and release
  that memory after each refresh: 134 s, with host memory unchanged across
  refreshes.

## Validated configuration

This branch is the vLLM Neuron tree of the AppWorld RL run in ART's hybrid
training example: 20 steps of GRPO with an all-linear LoRA adapter on
Qwen3.8-27B, trained by SkyRL Megatron on GPUs. Its rollout server ran the
command of Step 4 on a `trn2.48xlarge` with an internal Neuron environment
(neuronx-cc 2.29, NKI 0.8). It also used two things outside this tutorial:

- an NKI kernel library patched for 512-row gate/up tiles in the decode MLP
  kernel (bit-exact, faster decode steps);
- ART's plugins with the multi-threaded merge and the memory release of
  Step 6.

The steps of this tutorial on a new `trn2.48xlarge` from the SDK 2.34.1 AMI
(`ami-0a2033907fe8108ed` in us-east-2, without EFA), with adapters of that run
served from a local S3 stand-in:

| Check | Result |
| ---- | ---- |
| CPU unit tests (`pytest test/vllm_neuron --ignore=test/vllm_neuron/functional`) with SDK 2.34.1's Python packages | 420 passed, 95 skipped |
| First start (compile and warmup, TP8 x DP8, 64K) | 59.5 min. A later start with the same installation: 55 min |
| The request of Step 5 | 200 with one finite logprob per token. The same seed returns the same tokens |
| Unsupported sampling options (`top_k: 20`, `min_tokens`) | 400 with a message, and the engine keeps serving |
| Needle retrieval at 3.9K, 31K and 59K tokens, greedy | correct at every length |
| Decode at batch 1, 4K / 32K context | 18.7 / 20.2 ms per token |
| 128 requests in flight (4K prompt, 512 tokens out, T=1) | 3,640 tokens/s |
| ART weight refresh with the run's step-10 and step-20 adapters | All 64 workers applied each version, and the replaced version gets 409. 324 s at ART `decc355`, 134 s with `ART_PREPARE_THREADS` and the memory release |

## Troubleshooting

| Symptom | Cause and fix |
| ---- | ---- |
| `Failed to load plugin neuron` and `AttributeError: module 'vllm_neuron' has no attribute 'register'` at startup | vllm-neuron was installed with `pip install -e`, and ART's serving folder on `PYTHONPATH` hides it. Reinstall it with `pip install --no-deps ./vllm-neuron`. |
| `RuntimeError: No EFA device found at /sys/bus/pci/devices/.../infiniband` at startup | The instance has no EFA interface. Set `NEURON_SKIP_EFA_AFFINITY=1`. |
| Nothing is logged for minutes after the first import or start | EBS is loading the AMI's blocks on their first read. Wait; later starts are fast. |
| `[NCC_EVRF066] NKI kernel 'deltanet_prefill_v2' is configured with LNC=2, but neuronx-cc is using LNC=1` at startup | The Qwen3.5 kernels run at LNC 2, and vLLM Neuron 0.32 defaults to LNC 1 for other models. Set `NEURON_LOGICAL_NC_CONFIG=2`, and remove a `logical_nc_config` of 1 from the configuration. |
| `TimeoutError: Timed out waiting for engine core processes to start` about 10 minutes into the first start | With more than one data-parallel engine, the API server waits 600 s for the compile by default. Set `VLLM_ENGINE_READY_TIMEOUT_S=14400`. |
| HTTP 400 "does not support top_k/top_p" | Send `top_k: -1` and `top_p: 1.0`, or serve with `--generation-config vllm` so the checkpoint's `generation_config.json` does not set them. |
| HTTP 503 after a failed refresh | ART stops serving when a refresh fails after it blocked admission. Fix the cause in the log and restart the server. |
| The trainer's first request after each checkpoint times out | The refresh takes longer than the client's 300 s timeout. Keep the base and the merged checkpoints on local NVMe, and retry the request. |
