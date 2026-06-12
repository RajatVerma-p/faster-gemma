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

"""Measure the real per-token expert-branch breakdown at decode.

Change 2 aims to hide the cold-expert (CPU) cost behind GPU work. Before
building the async worker we need the real numbers this machine produces:

  - per-LAYER cold-expert compute time (the unit a worker would handle)
  - per-LAYER GPU<->CPU sync/transfer cost (the stall we want to hide)
  - how many cold experts are routed per layer per token
  - total expert-branch time per token

These set the IPC budget (round-trip must be << per-layer stall) and tell us
whether one-layer-behind overlap can plausibly hide the cost.
"""

import time
import torch
import torch.nn.functional as F
import numpy as np

from config import OffloadConfig
from model_loader import resolve_arch_config, load_tokenizer
from offloaded_model import OffloadedGemmaModel


def main():
    dev = "cuda:0"
    cfg = OffloadConfig(device=dev, compile_model=False, gpu_hot_experts_per_layer=12)
    arch = resolve_arch_config(cfg.model_name)
    model = OffloadedGemmaModel.from_pretrained(arch, cfg, dev, torch.float16)
    tok = load_tokenizer(cfg.model_name)
    model.warmup(tok)

    # Per-layer instrumentation: wrap each expert module's cpu branch timing.
    stats = {"cold_compute_ms": [], "sync_ms": [], "n_cold": [], "total_ms": []}

    expert_mods = [m for m in model.model.modules()
                   if type(m).__name__ == "Gemma4TextExperts"]

    # Monkey-patch a timed cold-expert path onto each module for one token.
    def make_timed(m):
        orig = m.forward

        def timed(hidden_states, top_k_index, top_k_weights):
            t_all = time.perf_counter()
            device = hidden_states.device
            in_dtype = hidden_states.dtype
            gpu_eids = m._gpu_eids
            idx_flat = top_k_index.flatten()
            hit = torch.unique(idx_flat).tolist()
            cpu_hits = [e for e in hit if e != m.num_experts and e not in gpu_eids]
            gpu_hits = [e for e in hit if e != m.num_experts and e in gpu_eids]
            final = torch.zeros_like(hidden_states)

            if cpu_hits:
                t_sync = time.perf_counter()
                h_cpu = hidden_states.to("cpu", torch.bfloat16)
                idx_cpu = top_k_index.to("cpu")
                w_cpu = top_k_weights.to("cpu", torch.bfloat16)
                torch.cuda.synchronize()
                sync_ms = (time.perf_counter() - t_sync) * 1000

                t_c = time.perf_counter()
                mask_cpu = F.one_hot(idx_cpu, num_classes=m.num_experts).permute(2, 1, 0)
                final_cpu = torch.zeros_like(h_cpu)
                for eid in cpu_hits:
                    tk, ti = torch.where(mask_cpu[eid])
                    cur = h_cpu[ti]
                    g, u = F.linear(cur, m.gate_up_proj[eid]).chunk(2, -1)
                    out = F.linear(m.act_fn(g) * u, m.down_proj[eid])
                    out = out * w_cpu[ti, tk, None]
                    final_cpu.index_add_(0, ti, out)
                compute_ms = (time.perf_counter() - t_c) * 1000

                t_back = time.perf_counter()
                final += final_cpu.to(device, in_dtype)
                torch.cuda.synchronize()
                sync_ms += (time.perf_counter() - t_back) * 1000

                stats["cold_compute_ms"].append(compute_ms)
                stats["sync_ms"].append(sync_ms)
                stats["n_cold"].append(len(cpu_hits))

            if gpu_hits and m._gpu_gate_up is not None:
                h_gpu = hidden_states.to(torch.float16)
                w_gpu = top_k_weights.to(torch.float16)
                mask_gpu = F.one_hot(top_k_index, num_classes=m.num_experts).permute(2, 1, 0)
                for eid in gpu_hits:
                    slot = m._gpu_slot[eid]
                    tk, ti = torch.where(mask_gpu[eid])
                    cur = h_gpu[ti]
                    gu_w = m._gpu_gate_up[slot].to(torch.float16) * m._gpu_gu_scale[slot]
                    dn_w = m._gpu_down[slot].to(torch.float16) * m._gpu_dn_scale[slot]
                    g, u = F.linear(cur, gu_w).chunk(2, -1)
                    out = F.linear(m.act_fn(g) * u, dn_w)
                    out = out * w_gpu[ti, tk, None]
                    final.index_add_(0, ti, out.to(in_dtype))
            stats["total_ms"].append((time.perf_counter() - t_all) * 1000)
            return final
        return timed

    for m in expert_mods:
        m.forward = make_timed(m)

    # One decode step over a primed cache.
    msgs = [{"role": "user", "content": "Write a short essay about the history of computing."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)["input_ids"].to(dev)
    from transformers import StaticCache
    cache = StaticCache(config=model.model.config.get_text_config(), max_cache_len=ids.shape[1] + 8)
    with torch.inference_mode():
        o = model.model(input_ids=ids, use_cache=True, past_key_values=cache,
                        cache_position=torch.arange(ids.shape[1], device=dev), logits_to_keep=1)
        cur = o.logits[:, -1, :].argmax(-1, keepdim=True)
        # clear prefill stats, measure 3 pure decode steps
        for k in stats:
            stats[k].clear()
        cp = ids.shape[1]
        for _ in range(3):
            model.model(input_ids=cur, use_cache=True, past_key_values=cache,
                        cache_position=torch.tensor([cp], device=dev), logits_to_keep=1)
            cp += 1

    nlayers = len(expert_mods)
    print(f"\n=== Per-token expert-branch breakdown (decode, {nlayers} MoE layers) ===")
    cc = np.array(stats["cold_compute_ms"])
    sy = np.array(stats["sync_ms"])
    nc = np.array(stats["n_cold"])
    to = np.array(stats["total_ms"])
    steps = 3
    print(f"cold experts/layer: mean {nc.mean():.1f} (min {nc.min()}, max {nc.max()})")
    print(f"per-layer cold compute: mean {cc.mean():.2f} ms")
    print(f"per-layer GPU<->CPU sync: mean {sy.mean():.2f} ms")
    print(f"per-TOKEN totals (sum over layers / step):")
    print(f"  cold compute: {cc.sum()/steps:.1f} ms")
    print(f"  sync stall:   {sy.sum()/steps:.1f} ms")
    print(f"  expert branch total: {to.sum()/steps:.1f} ms")
    print(f"\nIPC budget: a worker round-trip must be << per-layer sync ({sy.mean():.2f} ms)")


if __name__ == "__main__":
    main()
