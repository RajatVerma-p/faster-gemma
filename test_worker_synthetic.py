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

"""Fast synthetic check of the cold-expert worker plumbing (no 26B load).

Validates: spawn + shared-memory weights + queue round-trip produce a result
bit-identical to the inline reference computation. Mirrors the CPU branch of
_hybrid_experts_forward exactly.
"""

import torch
import torch.nn.functional as F

from expert_worker import ColdExpertWorker


def inline_cold(h_cpu, idx_cpu, w_cpu, cold_eids, gate_up, down, num_experts, act):
    mask = F.one_hot(idx_cpu, num_classes=num_experts).permute(2, 1, 0)
    final = torch.zeros_like(h_cpu)
    for eid in cold_eids:
        top_k_pos, token_idx = torch.where(mask[eid])
        cur = h_cpu[token_idx]
        gate, up = F.linear(cur, gate_up[eid]).chunk(2, dim=-1)
        out = F.linear(act(gate) * up, down[eid])
        out = out * w_cpu[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, out)
    return final


def main():
    torch.manual_seed(0)
    H, MOE_INT, NE, K = 2816, 704, 16, 8
    NLAYERS = 3
    act = torch.nn.GELU(approximate="tanh")

    gate_up = [torch.randn(NE, 2 * MOE_INT, H, dtype=torch.bfloat16) for _ in range(NLAYERS)]
    down = [torch.randn(NE, H, MOE_INT, dtype=torch.bfloat16) for _ in range(NLAYERS)]

    # Reference copies BEFORE share_memory_ (storage is shared in-place, values
    # are identical either way, but keep a clean reference).
    ref_gu = [t.clone() for t in gate_up]
    ref_dn = [t.clone() for t in down]

    worker = ColdExpertWorker(gate_up, down, NE, cpu_threads=16)
    worker.start()

    ok = True
    for layer in range(NLAYERS):
        T = 1  # single-token decode shape
        h = torch.randn(T, H, dtype=torch.bfloat16)
        idx = torch.randint(0, NE, (T, K))
        w = torch.rand(T, K, dtype=torch.bfloat16)
        cold = torch.unique(idx).tolist()

        got = worker.compute(layer, h, idx, w, cold)
        ref = inline_cold(h, idx, w, cold, ref_gu[layer], ref_dn[layer], NE, act)

        exact = torch.equal(got, ref)
        print(f"layer {layer}: cold={len(cold)} bit-exact={exact} "
              f"maxdiff={(got.float()-ref.float()).abs().max().item():.2e}")
        ok = ok and exact

    worker.stop()
    print("\nPASS" if ok else "\nFAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
