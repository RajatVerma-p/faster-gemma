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

"""Microbenchmark harness for v0.4 work.

Loads the offloaded model ONCE and measures the things the v0.4 design hinges on:

  - eager scaffolding GPU-kernel time per decode step (experts noop'd)
  - end-to-end decode tok/s (real expert path)
  - (optionally) the same with compile_model=True

Run:
  PYTORCH_ALLOC_CONF=expandable_segments:True \
    ~/.venv/bin/python3 bench_decode.py [--compile] [--scaffold-only] [--max-tokens N]

This is the ground-truth before/after tool for Changes 1 and 2. It deliberately
reuses OffloadedGemmaModel so we measure the real path, not a proxy.
"""

import argparse
import time
import types

import torch

from config import OffloadConfig
from model_loader import resolve_arch_config, load_tokenizer
from offloaded_model import OffloadedGemmaModel


def _noop_experts(self, hidden_states, top_k_index, top_k_weights):
    """Replace expert compute with zeros to isolate scaffolding GPU time."""
    return torch.zeros_like(hidden_states)


def time_scaffolding(model, tokenizer, steps=16, warmup=8):
    """CUDA-event GPU time per decode step with experts noop'd.

    Isolates the attention+norm+router+lm_head GPU-kernel cost — the quantity
    Change 1 (compile) attacks. Returns mean ms/step (GPU) and wall ms/step.
    """
    # Swap every expert module to the noop forward.
    expert_mods = [m for m in model.model.modules()
                   if type(m).__name__ == "Gemma4TextExperts"]
    saved = []
    for m in expert_mods:
        saved.append(m.forward)
        m.forward = types.MethodType(_noop_experts, m)

    try:
        ids = tokenizer.encode("The history of science is", return_tensors="pt").to(model.device)
        with torch.inference_mode():
            # StaticCache: pre-allocated, fixed layer count + seqlen so the
            # compiled decoder layers don't recompile on every growing-KV step
            # (the real cause of "no compile win" — len(cache.layers)==N guards).
            from transformers import StaticCache
            text_cfg = model.model.config.get_text_config()
            cache = StaticCache(config=text_cfg, max_cache_len=512)
            pos = torch.arange(ids.shape[1], device=model.device).unsqueeze(0)
            out = model.model(input_ids=ids, use_cache=True,
                              past_key_values=cache, cache_position=pos.squeeze(0),
                              logits_to_keep=1)
            pkv = out.past_key_values
            next_id = out.logits[:, -1, :].argmax(-1, keepdim=True)
            cur_pos = ids.shape[1]

            def step(cur_id, cache, position):
                cp = torch.tensor([position], device=model.device)
                o = model.model(input_ids=cur_id, use_cache=True,
                                past_key_values=cache, cache_position=cp,
                                logits_to_keep=1)
                return o.logits[:, -1, :].argmax(-1, keepdim=True), o.past_key_values

            for _ in range(warmup):
                next_id, pkv = step(next_id, pkv, cur_pos)
                cur_pos += 1
            torch.cuda.synchronize()

            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            wall0 = time.perf_counter()
            ev_start.record()
            for _ in range(steps):
                next_id, pkv = step(next_id, pkv, cur_pos)
                cur_pos += 1
            ev_end.record()
            torch.cuda.synchronize()
            wall = (time.perf_counter() - wall0) / steps * 1000
            gpu = ev_start.elapsed_time(ev_end) / steps
    finally:
        for m, fwd in zip(expert_mods, saved):
            m.forward = fwd
    return gpu, wall


def time_decode(model, tokenizer, max_tokens=48):
    """End-to-end greedy decode tok/s with the real expert path."""
    ids = tokenizer.encode("Write a short essay about the history of computing.",
                           return_tensors="pt").to(model.device)
    model.reset_expert_caches()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen = model.generate(ids, max_new_tokens=max_tokens, temperature=0.0)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return len(gen) / dt, len(gen), dt, model.expert_stats()


def time_decode_static(model, tokenizer, max_tokens=48):
    """Greedy decode via a manual StaticCache loop (real experts).

    Drives generation with fixed single-token shapes so the per-layer compiled
    graphs are captured once and replayed — bypassing HF generate()'s shape
    churn that otherwise recompiles every step. This is the production decode
    path for the compiled engine.
    """
    from transformers import StaticCache
    msgs = [{"role": "user",
             "content": "Write a short essay about the history of computing."}]
    ids = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt",
        return_dict=True)["input_ids"].to(model.device)
    prompt_len = ids.shape[1]
    text_cfg = model.model.config.get_text_config()
    cache = StaticCache(config=text_cfg, max_cache_len=prompt_len + max_tokens + 1)
    model.reset_expert_caches()

    out_ids = []
    with torch.inference_mode():
        pos = torch.arange(prompt_len, device=model.device)
        o = model.model(input_ids=ids, use_cache=True, past_key_values=cache,
                        cache_position=pos, logits_to_keep=1)
        cur = o.logits[:, -1, :].argmax(-1, keepdim=True)
        out_ids.append(cur.item())
        cur_pos = prompt_len
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max_tokens - 1):
            cp = torch.tensor([cur_pos], device=model.device)
            o = model.model(input_ids=cur, use_cache=True, past_key_values=cache,
                            cache_position=cp, logits_to_keep=1)
            cur = o.logits[:, -1, :].argmax(-1, keepdim=True)
            out_ids.append(cur.item())
            cur_pos += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    n = max_tokens - 1
    return n / dt, n, dt, model.expert_stats(), tokenizer.decode(out_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--scaffold-only", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--hot", type=int, default=12)
    args = ap.parse_args()

    device = "cuda:0"
    dtype = torch.float16
    config = OffloadConfig(model_name=args.model, device=device,
                           compile_model=args.compile,
                           gpu_hot_experts_per_layer=args.hot)
    arch = resolve_arch_config(args.model)

    print(f"Loading model (compile={args.compile}, hot={args.hot})...")
    t0 = time.time()
    model = OffloadedGemmaModel.from_pretrained(arch, config, device, dtype)
    print(f"  loaded in {time.time()-t0:.0f}s, "
          f"GPU {torch.cuda.memory_allocated(device)/1024**2:.0f} MB")

    tokenizer = load_tokenizer(args.model)
    if args.hot > 0:
        t0 = time.time()
        model.warmup(tokenizer)
        print(f"  warmup {time.time()-t0:.0f}s, "
              f"GPU {torch.cuda.memory_allocated(device)/1024**2:.0f} MB")

    gpu, wall = time_scaffolding(model, tokenizer)
    print(f"\nScaffolding (experts noop'd): GPU {gpu:.1f} ms/step, wall {wall:.1f} ms/step")

    if not args.scaffold_only:
        tps, n, dt, stats, sample = time_decode_static(model, tokenizer, args.max_tokens)
        print(f"Decode (StaticCache loop, real experts): {tps:.1f} tok/s "
              f"({n} tok in {dt:.1f}s), GPU expert frac {stats['gpu_fraction']*100:.0f}%")
        print(f"  sample: {sample[:100]!r}")


if __name__ == "__main__":
    main()
