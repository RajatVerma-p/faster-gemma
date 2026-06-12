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

"""Micro-bench the per-layer worker IPC cost in isolation (no 26B load).

Stage B's pipeline was net-negative partly because each layer ships a tiny
[1,2816] tensor through mp.Queue 30x/token, and torch tensors over a Queue use
the file-descriptor sharing path (a syscall + handle dance per tensor). This
isolates pure round-trip latency for a few transports so we can pick the
cheapest before re-integrating:

  - torch tensor over mp.Queue (current)
  - numpy array over mp.Queue (plain pickle, no fd dance)
  - raw bytes over a duplex Pipe (lowest overhead)

The worker does NO compute here — we measure transport only. Compare against
the ~0.31 ms/expert matmul: IPC must be a small fraction of the ~1.6 ms/layer
cold work for overlap to pay off.
"""

import time
import numpy as np
import torch
import torch.multiprocessing as mp


HIDDEN = 2816
REP = 2000


def echo_queue_torch(inq, outq):
    while True:
        m = inq.get()
        if m is None:
            break
        outq.put(m)


def echo_queue_numpy(inq, outq):
    while True:
        m = inq.get()
        if m is None:
            break
        outq.put(m)


def echo_pipe_bytes(conn):
    while True:
        m = conn.recv_bytes()
        if m == b"x":
            break
        conn.send_bytes(m)


def bench_queue_torch(ctx):
    inq, outq = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=echo_queue_torch, args=(inq, outq), daemon=True)
    p.start()
    x = torch.randn(1, HIDDEN, dtype=torch.bfloat16)
    for _ in range(50):
        inq.put(x); outq.get()
    t0 = time.perf_counter()
    for _ in range(REP):
        inq.put(x); outq.get()
    dt = (time.perf_counter() - t0) / REP * 1000
    inq.put(None); p.join()
    return dt


def bench_queue_numpy(ctx):
    inq, outq = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=echo_queue_numpy, args=(inq, outq), daemon=True)
    p.start()
    x = np.random.randn(1, HIDDEN).astype(np.float32)
    for _ in range(50):
        inq.put(x); outq.get()
    t0 = time.perf_counter()
    for _ in range(REP):
        inq.put(x); outq.get()
    dt = (time.perf_counter() - t0) / REP * 1000
    inq.put(None); p.join()
    return dt


def bench_pipe_bytes(ctx):
    a, b = ctx.Pipe(duplex=True)
    p = ctx.Process(target=echo_pipe_bytes, args=(b,), daemon=True)
    p.start()
    x = np.random.randn(1, HIDDEN).astype(np.float32).tobytes()
    for _ in range(50):
        a.send_bytes(x); a.recv_bytes()
    t0 = time.perf_counter()
    for _ in range(REP):
        a.send_bytes(x); a.recv_bytes()
    dt = (time.perf_counter() - t0) / REP * 1000
    a.send_bytes(b"x"); p.join()
    return dt


def main():
    ctx = mp.get_context("spawn")
    print(f"round-trip latency, {REP} reps, [1,{HIDDEN}] payload:")
    print(f"  torch tensor / mp.Queue:  {bench_queue_torch(ctx):.3f} ms")
    print(f"  numpy array  / mp.Queue:  {bench_queue_numpy(ctx):.3f} ms")
    print(f"  raw bytes    / Pipe:      {bench_pipe_bytes(ctx):.3f} ms")
    print("\n(per-layer cold matmul ~1.6 ms; x30 layers/token)")


if __name__ == "__main__":
    main()
