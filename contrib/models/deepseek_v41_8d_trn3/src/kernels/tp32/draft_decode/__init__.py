# SPDX-License-Identifier: Apache-2.0
"""The optimized DSpark drafter of the flat scheme's decode steps, with its own copies of the
helper modules it calls:

    draft_seq.draft_body       `draft_decode_tp32`, a step of one sequence (was `../draft_kernel`)
    draft_batched.draft_body   `draft_decode_batched_tp32`, every sequence of a step in one launch
                               (was `../../batched/draft_kernel`)
    layout.prepare             the decode drafter's weight layout: `main_proj` and the shared
                               expert's gate / up projections column-sharded over the 64 ranks
                               (`mk_model.draft_weights_decode` applies it once)

Produced in the standalone workspace ~/ds41_dspark_draft (recorded inputs / golden outputs of the
live tp32 server, 64-rank executor, AutoHelix loop; workspace commit 645012e). Bit-exact with the
original drafters on the recorded cases (one and ten sequences at 1k and 8k context: drafted
tokens, confidences and window-cache rows) and ~2.6-2.7x faster there. `mk_kernels.draft` /
`draft_batched` route the decode phase here (`DEEPSEEK_V41_OPT_KERNELS`: kind "draft_decode");
the prefill phase keeps the original kernels and weights.
"""

from ... import blockquant  # noqa: F401
from . import draft_batched, draft_seq, layout, mk_common, mk_compress, mk_moe, mk_mx  # noqa: F401

#: the single-sequence entry (`draft_seq`) reads the head rows K-major, `[dim // 128, 128, part]` (= head_w.T):
#: its head GEMM runs in the PE's column-tiling mode (`mk_compress._gemm_ct`); `mk_model.draft_weights_decode
#: (kmajor_head=True)` passes the model's copy (`mk_model.head_kmajor`). The batched entry keeps the rows as they are.
HEAD_W_KMAJOR = True
