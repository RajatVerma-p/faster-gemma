# SPDX-License-Identifier: GPL-3.0-or-later
#
# Copyright (C) 2026 Rajat Verma
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Fused grouped int8-dequant GEMV for GPU hot experts (v0.4 Change 3a).

At single-token decode the hot-expert branch is dominated NOT by matmul FLOPs but
by the on-the-fly int8->fp16 dequant: the current path runs `w.to(fp16)*scale`
per expert per projection (~24 tiny elementwise launches/layer x 30 layers) and
materializes ~140 MB of fp16 weights/layer that are read once and thrown away.
torch._weight_int8pack_mm doesn't help — it's per-expert, same launch overhead.

This kernel fuses the whole layer's hot experts into ONE launch: for a single
token x[H] and G stacked experts with int8 weights W[G,N,H] + per-row fp16 scale
S[G,N], it computes y[G,N] = (x @ (W[g].float * S[g,:,None]).T) — dequantizing in
registers, never writing the fp16 weight. One program per (expert g, output-row
block n), each thread-block streams the int8 row, multiplies by x, scales, sums.

Used for both projections of the hot experts:
  gate_up: W[G, 2*moe_int, H], scale[G, 2*moe_int]  -> y[G, 2*moe_int]
  down:    W[G, H, moe_int],   scale[G, H]           -> y[G, H]
(the activation gate*up between them stays in torch — cheap, [G, moe_int]).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_int8_gemv_kernel(
    x_ptr,          # fp16 [G, K]  (per-expert input rows; for shared input, broadcast upstream)
    w_ptr,          # int8 [G, N, K]
    s_ptr,          # fp16 [G, N]
    y_ptr,          # fp16 [G, N]
    G, N, K,
    stride_xg, stride_xk,
    stride_wg, stride_wn, stride_wk,
    stride_sg, stride_sn,
    stride_yg, stride_yn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_n = tl.program_id(1)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # [BLOCK_N] output rows
    n_mask = n_off < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    x_g = x_ptr + pid_g * stride_xg
    w_gn = w_ptr + pid_g * stride_wg + n_off[:, None] * stride_wn
    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        x_blk = tl.load(x_g + k_off * stride_xk, mask=k_mask, other=0.0).to(tl.float32)  # [BLOCK_K]
        w_blk = tl.load(w_gn + k_off[None, :] * stride_wk,
                        mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.float32)  # [BLOCK_N, BLOCK_K]
        acc += tl.sum(w_blk * x_blk[None, :], axis=1)

    s = tl.load(s_ptr + pid_g * stride_sg + n_off * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
    y = acc * s
    tl.store(y_ptr + pid_g * stride_yg + n_off * stride_yn, y.to(tl.float16), mask=n_mask)


def grouped_int8_gemv(x, w_q, scale, BLOCK_N=64, BLOCK_K=256):
    """y[g,n] = sum_k x[g,k] * w_q[g,n,k] * scale[g,n], dequant fused in registers.

    x:     fp16 [G, K]   (per-expert input; broadcast the single token upstream)
    w_q:   int8 [G, N, K]
    scale: fp16 [G, N]
    returns fp16 [G, N]
    """
    G, N, K = w_q.shape
    assert x.shape == (G, K)
    y = torch.empty((G, N), dtype=torch.float16, device=x.device)
    grid = (G, triton.cdiv(N, BLOCK_N))
    _grouped_int8_gemv_kernel[grid](
        x, w_q, scale, y, G, N, K,
        x.stride(0), x.stride(1),
        w_q.stride(0), w_q.stride(1), w_q.stride(2),
        scale.stride(0), scale.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return y
