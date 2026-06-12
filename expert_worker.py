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

"""Background CPU expert-compute worker for v0.4 Change 2.

The cold (non-GPU-resident) experts of Gemma 4 are computed on the 16-core
CPU. In v0.3 that matmul (~48 ms/token) runs inline on the main process and
blocks the decode loop. This module moves it into a separate **process** so it
can overlap the GPU's scaffolding + hot-expert work (one layer behind).

Why a process, not a thread: the CPU matmul holds the GIL, so a thread gives
~0.96x (no overlap, measured). A spawn process with the expert weights in
**shared memory** (`.share_memory_()`, zero-copy) sidesteps the GIL entirely.

Spawn (not fork) is required: the main process has already initialized CUDA,
and forking a CUDA-initialized process is unsafe. The worker itself is
CPU-only and never touches CUDA, so spawn — which starts a fresh interpreter —
is correct and safe.

**Transport (critical for throughput):** requests/results go over a duplex
`Pipe` carrying **numpy** arrays, NOT torch tensors. torch registers a global
fd-sharing reducer, so sending a torch tensor over ANY multiprocessing channel
triggers a shared-memory handle dance — measured **1.8 ms round-trip** for a
[1,2816] tensor, which at 30 layers/token dominates everything. numpy arrays
pickle as plain bytes (~0.05 ms round-trip, 30x cheaper). bf16 has no numpy
dtype, so bf16 tensors are reinterpreted as int16 (zero-copy, bit-exact) for
transit and viewed back to bf16 on each side. See bench_ipc_transport.py.

Protocol (duplex Pipe, request then matching response):
  request:  (layer_idx, h_i16[T,hidden], idx_i64[T,K], w_i16[T,K], cold_eids)
  response: (layer_idx, final_i16[T,hidden])   # int16 view of bf16
The per-expert matmul mirrors `_hybrid_experts_forward`'s CPU branch exactly
(same op order, dtype, thread count) so the result is bit-identical to the
in-process v0.3 path — the only change is *where* it runs.
"""

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F


_STOP = "__stop__"


def _bf16_to_np(t):
    """Zero-copy reinterpret a bf16 tensor as an int16 numpy array (picklable)."""
    return t.contiguous().view(torch.int16).numpy()


def _np_to_bf16(a):
    """Inverse of _bf16_to_np: int16 numpy array -> bf16 torch tensor."""
    return torch.from_numpy(a).view(torch.bfloat16)


def _worker_loop(conn, gate_up_shared, down_shared, num_experts, cpu_threads):
    """Worker process entry point.

    gate_up_shared / down_shared are lists (one entry per decoder layer) of the
    packed bf16 expert weight tensors, living in shared memory. Because they are
    shared, the child sees the SAME storage as the parent at zero copy.
    """
    torch.set_num_threads(cpu_threads)
    # gelu_pytorch_tanh — matches Gemma4TextExperts.act_fn bit-for-bit.
    act_fn = torch.nn.GELU(approximate="tanh")

    with torch.no_grad():
        while True:
            msg = conn.recv()
            if msg == _STOP:
                break
            layer_idx, h_i16, idx_np, w_i16, cold_eids = msg
            h_cpu = _np_to_bf16(h_i16)
            idx_cpu = torch.from_numpy(idx_np)
            w_cpu = _np_to_bf16(w_i16)

            gate_up = gate_up_shared[layer_idx]
            down = down_shared[layer_idx]

            mask = F.one_hot(idx_cpu, num_classes=num_experts).permute(2, 1, 0)
            final = torch.zeros_like(h_cpu)
            for eid in cold_eids:
                top_k_pos, token_idx = torch.where(mask[eid])
                cur = h_cpu[token_idx]
                gate, up = F.linear(cur, gate_up[eid]).chunk(2, dim=-1)
                out = F.linear(act_fn(gate) * up, down[eid])
                out = out * w_cpu[token_idx, top_k_pos, None]
                final.index_add_(0, token_idx, out)

            conn.send((layer_idx, _bf16_to_np(final)))


class ColdExpertWorker:
    """Manages the cold-expert compute subprocess and its duplex Pipe.

    Usage:
      worker = ColdExpertWorker(gate_up_per_layer, down_per_layer,
                                num_experts, cpu_threads)
      worker.start()
      # synchronous (Stage A, bit-exact):
      out = worker.compute(layer_idx, h_cpu, idx_cpu, w_cpu, cold_eids)
      # asynchronous (Stage B, one layer behind):
      worker.dispatch(layer_idx, h_cpu, idx_cpu, w_cpu, cold_eids)
      layer_idx, out = worker.collect()
      ...
      worker.stop()

    The weight tensors are moved into shared memory in-place via share_memory_()
    so the subprocess reads them with zero copy. The caller's modules keep using
    the same tensor objects (storage is shared, not replaced).

    Requests/results carry numpy arrays over a Pipe (see module docstring) —
    torch tensors over the channel would be ~30x slower (fd-sharing reducer).
    """

    def __init__(self, gate_up_per_layer, down_per_layer, num_experts,
                 cpu_threads=16):
        self.num_experts = num_experts
        self.cpu_threads = cpu_threads
        # Move the packed expert weights into shared memory (in-place on storage).
        self._gate_up = [t.share_memory_() for t in gate_up_per_layer]
        self._down = [t.share_memory_() for t in down_per_layer]
        self._ctx = mp.get_context("spawn")
        self._conn = None       # parent end of the duplex pipe
        self._proc = None
        self._pending = 0       # dispatched-but-not-collected requests

    def start(self):
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        self._conn = parent_conn
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(child_conn, self._gate_up, self._down,
                  self.num_experts, self.cpu_threads),
            daemon=True,
        )
        self._proc.start()

    def dispatch(self, layer_idx, h_cpu, idx_cpu, w_cpu, cold_eids):
        """Queue a cold-expert request without waiting for the result."""
        self._conn.send((layer_idx, _bf16_to_np(h_cpu), idx_cpu.numpy(),
                         _bf16_to_np(w_cpu), cold_eids))
        self._pending += 1

    def collect(self):
        """Block for the next ready result. Returns (layer_idx, final_bf16)."""
        layer_idx, final_i16 = self._conn.recv()
        self._pending -= 1
        return layer_idx, _np_to_bf16(final_i16)

    @property
    def pending(self):
        return self._pending

    def compute(self, layer_idx, h_cpu, idx_cpu, w_cpu, cold_eids):
        """Synchronous round-trip: dispatch then collect (Stage A, bit-exact)."""
        self.dispatch(layer_idx, h_cpu, idx_cpu, w_cpu, cold_eids)
        _, final = self.collect()
        return final

    def stop(self):
        if self._proc is None:
            return
        try:
            self._conn.send(_STOP)
            self._proc.join(timeout=5)
        finally:
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None
