# SPDX-License-Identifier: Apache-2.0
"""Pooling-model support for the Neuron model runner V2.

- :mod:`.pooling_runner` keeps the per-request pooling state and runs the
  pooler on the hidden states of a prefill step.
"""
