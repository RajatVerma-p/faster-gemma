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

"""Decompose the GPU hot-expert branch cost at single-token decode.

The compiled-path breakdown leaves ~32 ms/token for "GPU hot experts + indexing"
(12 hot experts x 30 layers). For a [1,2816] token that is a trivial amount of
matmul FLOPs, so something else dominates. Hypothesis: the on-the-fly int8->fp16
dequant (`w.to(fp16) * scale`) materializes a full ~8 MB fp16 weight per expert
per token — pure memory traffic, ~12x30 times/token.

This microbench isolates, for one layer's 12 hot experts on a [1,2816] input:
  A) current: per-expert loop, on-the-fly dequant, then F.linear
  B) matmul only: weights pre-dequantized to fp16 (upper bound if dequant were free)
  C) dequant only: just the .to(fp16)*scale, no matmul

If B << A and C ~= A-B, the dequant is the cost and a fused dequant+GEMM kernel
(Change 3) is the lever. Sizes match the real model (moe_int=704, hidden=2816).
"""

import time
import torch
import torch.nn.functional as F

H, MOE_INT, NHOT = 2816, 704, 12
dev = "cuda:0"


def make_int8_experts(n):
    gu = torch.randn(n, 2 * MOE_INT, H, dtype=torch.float16, device=dev)
    dn = torch.randn(n, H, MOE_INT, dtype=torch.float16, device=dev)
    gu_s = gu.abs().amax(-1, keepdim=True) / 127.0
    dn_s = dn.abs().amax(-1, keepdim=True) / 127.0
    gu_q = (gu / gu_s).round().clamp(-127, 127).to(torch.int8)
    dn_q = (dn / dn_s).round().clamp(-127, 127).to(torch.int8)
    return gu_q, dn_q, gu_s.to(torch.float16), dn_s.to(torch.float16)


def main():
    torch.manual_seed(0)
    gu_q, dn_q, gu_s, dn_s = make_int8_experts(NHOT)
    act = torch.nn.GELU(approximate="tanh")
    x = torch.randn(1, H, dtype=torch.float16, device=dev)
    REP = 200
    LAYERS = 30  # report per-token (x30 layers)

    def sync(): torch.cuda.synchronize()

    # A) current path: dequant in the loop
    def path_A():
        for e in range(NHOT):
            gu_w = gu_q[e].to(torch.float16) * gu_s[e]
            dn_w = dn_q[e].to(torch.float16) * dn_s[e]
            g, u = F.linear(x, gu_w).chunk(2, -1)
            F.linear(act(g) * u, dn_w)

    # B) matmul only (pre-dequantized)
    gu_f = (gu_q.to(torch.float16) * gu_s)
    dn_f = (dn_q.to(torch.float16) * dn_s)
    def path_B():
        for e in range(NHOT):
            g, u = F.linear(x, gu_f[e]).chunk(2, -1)
            F.linear(act(g) * u, dn_f[e])

    # C) dequant only
    def path_C():
        for e in range(NHOT):
            _ = gu_q[e].to(torch.float16) * gu_s[e]
            _ = dn_q[e].to(torch.float16) * dn_s[e]

    for fn in (path_A, path_B, path_C):
        for _ in range(20):
            fn()
    sync()

    res = {}
    for name, fn in (("A dequant+matmul", path_A), ("B matmul only", path_B),
                     ("C dequant only", path_C)):
        sync(); t0 = time.perf_counter()
        for _ in range(REP):
            fn()
        sync()
        per_layer = (time.perf_counter() - t0) / REP * 1000
        res[name] = per_layer
        print(f"{name:20s}: {per_layer:.3f} ms/layer  -> {per_layer*LAYERS:.1f} ms/token")

    print(f"\ndequant share of current path: "
          f"{(res['C dequant only']/res['A dequant+matmul'])*100:.0f}%")


if __name__ == "__main__":
    main()
