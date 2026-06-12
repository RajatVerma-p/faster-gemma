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

"""Validate + bench the fused grouped int8 GEMV kernel (Change 3a) standalone.

Correctness: vs the CURRENT int8 path (dequant then F.linear) — int8 is already
lossy vs bf16, so the kernel must match the int8 path, not the bf16 reference.
Speed: vs the current per-expert dequant loop, per layer and per token (x30).
"""

import time
import torch
import torch.nn.functional as F

from fused_expert_kernel import grouped_int8_gemv

dev = "cuda:0"
H, I, NHOT = 2816, 704, 12


def main():
    torch.manual_seed(0)
    act = torch.nn.GELU(approximate="tanh")
    # Realistic weight scale (~1/sqrt(fan_in)) so fp16 matmuls don't overflow —
    # mirrors trained weight magnitudes; otherwise random N(0,1) x K=2816 blows
    # past fp16's 65504 range and both paths produce inf/nan.
    gu = torch.randn(NHOT, 2 * I, H, dtype=torch.float16, device=dev) / (H ** 0.5)
    dn = torch.randn(NHOT, H, I, dtype=torch.float16, device=dev) / (I ** 0.5)
    gu_s = gu.abs().amax(-1, keepdim=True) / 127
    dn_s = dn.abs().amax(-1, keepdim=True) / 127
    gu_q = (gu / gu_s).round().clamp(-127, 127).to(torch.int8)
    dn_q = (dn / dn_s).round().clamp(-127, 127).to(torch.int8)
    gu_sf, dn_sf = gu_s.to(torch.float16), dn_s.to(torch.float16)
    x = torch.randn(1, H, dtype=torch.float16, device=dev)

    # Reference (current int8 path): per-expert dequant + F.linear, full layer.
    def ref_layer():
        outs = []
        for e in range(NHOT):
            gw = gu_q[e].to(torch.float16) * gu_sf[e]
            dw = dn_q[e].to(torch.float16) * dn_sf[e]
            g, u = F.linear(x, gw).chunk(2, -1)
            outs.append(F.linear(act(g) * u, dw))
        return torch.cat(outs, 0)  # [NHOT, H]

    # Fused: grouped GEMV for gate_up, activation, grouped GEMV for down.
    xb = x.expand(NHOT, H).contiguous()

    def fused_layer():
        gu_out = grouped_int8_gemv(xb, gu_q, gu_sf.squeeze(-1))  # [NHOT, 2I]
        g, u = gu_out.chunk(2, -1)
        h = (act(g) * u).contiguous()                            # [NHOT, I]
        return grouped_int8_gemv(h, dn_q, dn_sf.squeeze(-1))     # [NHOT, H]

    ref = ref_layer()
    got = fused_layer()
    md = (got - ref).abs().max().item()
    rel = md / ref.abs().max().item()
    print(f"correctness vs int8 path: maxdiff {md:.4f} (rel {rel:.2e})")

    for fn in (ref_layer, fused_layer):
        for _ in range(30):
            fn()
    torch.cuda.synchronize()

    for name, fn in (("current per-expert", ref_layer), ("fused grouped", fused_layer)):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(300):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / 300 * 1000
        print(f"{name:20s}: {ms:.3f} ms/layer -> {ms*30:.1f} ms/token")


if __name__ == "__main__":
    main()
