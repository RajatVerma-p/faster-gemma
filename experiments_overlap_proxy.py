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

import torch, time
import torch.multiprocessing as mp
import torch.nn.functional as F

def worker(inq, outq, gu, dn):
    torch.set_num_threads(16)
    while True:
        x = inq.get()
        if x is None: break
        out = torch.zeros(1,2816,dtype=torch.bfloat16)
        for i in range(150):
            g,u=F.linear(x,gu[i]).chunk(2,-1); out+=F.linear(F.gelu(g)*u,dn[i])
        outq.put(out)

if __name__=='__main__':
    mp.set_start_method('spawn', force=True)
    torch.set_num_threads(16)
    gu=[torch.randn(1408,2816,dtype=torch.bfloat16).share_memory_() for _ in range(150)]
    dn=[torch.randn(2816,704,dtype=torch.bfloat16).share_memory_() for _ in range(150)]
    inq=mp.Queue(); outq=mp.Queue()
    p=mp.Process(target=worker,args=(inq,outq,gu,dn)); p.start()
    dev='cuda:0'; gw=torch.randn(4096,4096,dtype=torch.float16,device=dev); gx=torch.randn(64,4096,dtype=torch.float16,device=dev)
    x=torch.randn(1,2816,dtype=torch.bfloat16)
    def gpu():
        s=gx
        for _ in range(40): s=F.linear(s,gw)
        torch.cuda.synchronize()
    inq.put(x); outq.get()  # warmup
    t0=time.perf_counter()
    for _ in range(5):
        gpu(); inq.put(x); outq.get()
    seq=(time.perf_counter()-t0)/5
    t0=time.perf_counter()
    for _ in range(5):
        inq.put(x); gpu(); outq.get()
    ovl=(time.perf_counter()-t0)/5
    print(f'process seq: {seq*1000:.0f}ms  overlapped: {ovl*1000:.0f}ms  speedup: {seq/ovl:.2f}x')
    inq.put(None); p.join()
