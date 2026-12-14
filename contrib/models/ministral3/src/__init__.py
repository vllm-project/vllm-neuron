# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 contrib model for vllm-neuron (package ``ministral3_neuron``).

Kept import-free: vLLM imports ``ministral3_neuron.plugin`` in every process at startup, and that should not pull in
torch or the modeling code. Import ``ministral3_neuron.factory`` / ``ministral3_neuron.model`` directly instead.
"""
