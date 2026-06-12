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

"""Realistic-granularity overlap prototype for v0.4 Change 2.

The synthetic proxy (experiments_overlap_proxy.py) used a 150-FFN workload per
call (~13 ms) where IPC is negligible -> 1.64x. But the REAL per-layer cold
workload at decode is only ~5 experts (~1.6 ms), dispatched 30x per token.
At that granularity, queue IPC per layer may swamp the overlap gain.

This prototype measures the truth:
  - a spawn worker holds real-sized expert weights (bf16) in shared memory
  - per "token" we dispatch 30 layers x ~5 experts, each a [1,2816] vector
  - compare: (seq) GPU then CPU per layer, vs (ovl) dispatch CPU, run GPU,
    collect — one layer behind.

If overlap still wins at this granularity, Change 2 is viable. If IPC dominates,
we need batched dispatch (all 30 layers at once) or an in-process C++/OpenMP
path instead of a Python worker.
"""

import time
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F


HIDDEN = 2816
MOE_INT = 704
N_LAYERS = 30
COLD_PER_LAYER = 5
N_EXPERTS_STORE = 16  # weights pool the worker holds per layer (shared mem)


def worker(inq, outq, gate_up, down):
    torch.set_num_threads(16)
    act = torch.nn.GELU(approximate="tanh")
    while True:
        msg = inq.get()
        if msg is None:
            break
        layer, x, eids = msg  # x: [1,2816] bf16, eids: list of expert ids
        out = torch.zeros(1, HIDDEN, dtype=torch.bfloat16)
        gu = gate_up[layer]
        dn = down[layer]
        for e in eids:
            g, u = F.linear(x, gu[e]).chunk(2, -1)
            out += F.linear(act(g) * u, dn[e])
        outq.put(out)


def main():
    mp.set_start_method("spawn", force=True)
    torch.set_num_threads(16)

    # Real-sized expert weights per layer, in shared memory (bf16).
    print(f"Allocating {N_LAYERS} layers x {N_EXPERTS_STORE} experts in shm...")
    gate_up = []
    down = []
    for _ in range(N_LAYERS):
        gu = torch.randn(N_EXPERTS_STORE, 2 * MOE_INT, HIDDEN, dtype=torch.bfloat16).share_memory_()
        dn = torch.randn(N_EXPERTS_STORE, HIDDEN, MOE_INT, dtype=torch.bfloat16).share_memory_()
        gate_up.append(gu)
        down.append(dn)

    inq = mp.Queue()
    outq = mp.Queue()
    p = mp.Process(target=worker, args=(inq, outq, gate_up, down))
    p.start()

    # GPU proxy for one layer's compiled scaffolding (~0.77 ms/layer measured).
    dev = "cuda:0"
    gw = torch.randn(2816, 2816, dtype=torch.float16, device=dev)

    def gpu_layer():
        s = torch.randn(1, 2816, dtype=torch.float16, device=dev)
        for _ in range(3):
            s = F.linear(s, gw)
        torch.cuda.synchronize()

    x = torch.randn(1, HIDDEN, dtype=torch.bfloat16)
    eids = list(range(COLD_PER_LAYER))

    # warmup worker + gpu
    for _ in range(3):
        inq.put((0, x, eids)); outq.get(); gpu_layer()

    REP = 20

    # Sequential: per layer, GPU then CPU (current v0.3 behavior).
    t0 = time.perf_counter()
    for _ in range(REP):
        for L in range(N_LAYERS):
            gpu_layer()
            inq.put((L, x, eids)); outq.get()
    seq = (time.perf_counter() - t0) / REP * 1000

    # Overlapped one-layer-behind: dispatch CPU layer L, run GPU layer L+1,
    # collect L. Pipeline across the 30 layers.
    t0 = time.perf_counter()
    for _ in range(REP):
        inq.put((0, x, eids))            # prime layer 0
        for L in range(1, N_LAYERS):
            gpu_layer()                  # GPU does layer L's scaffolding...
            inq.put((L, x, eids))        # ...while CPU starts layer L
            outq.get()                   # collect layer L-1
        gpu_layer(); outq.get()          # drain last
    ovl = (time.perf_counter() - t0) / REP * 1000

    print(f"\n=== realistic granularity ({COLD_PER_LAYER} experts/layer x {N_LAYERS} layers) ===")
    print(f"sequential (GPU then CPU/layer): {seq:.1f} ms/token")
    print(f"overlapped (1 layer behind):     {ovl:.1f} ms/token")
    print(f"speedup: {seq/ovl:.2f}x")
    print(f"=> projected decode: {1000/ovl:.1f} tok/s (expert+scaffold only, no attn KV)")

    inq.put(None)
    p.join()


if __name__ == "__main__":
    main()
