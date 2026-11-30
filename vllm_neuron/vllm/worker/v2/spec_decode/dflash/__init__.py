# SPDX-License-Identifier: Apache-2.0
"""DFlash speculative decoding on the V2 runner.

- :mod:`.draft_inputs` builds the context and query-block inputs from the
  target-graph outputs.
- :mod:`.draft_adapter` is the compiled draft graph.
- :mod:`.speculator` loads the draft model and wires it to the runner.
"""
