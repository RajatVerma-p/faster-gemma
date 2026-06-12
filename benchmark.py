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

"""
Benchmark tool for measuring offloaded inference performance.

Measures:
- PCIe transfer bandwidth for a single expert
- Prefill latency (full prompt forward)
- Decode throughput (tokens/sec) via end-to-end generation
- Expert GPU-cache hit rate
- Peak GPU memory usage
"""

import argparse
import time
import torch

from config import OffloadConfig
from model_loader import (
    resolve_arch_config,
    load_tokenizer,
    compute_expert_numel,
    compute_ffn_numel,
)
from offloaded_model import OffloadedGemmaModel


def benchmark_transfer_bandwidth(model, device, num_trials=10):
    """Measure actual PCIe transfer bandwidth using one expert's packed tensor."""
    experts_mod = None
    for m in model.model.modules():
        if type(m).__name__ == "Gemma4TextExperts":
            experts_mod = m
            break
    if experts_mod is None:
        return None

    src = experts_mod.gate_up_proj[0]  # one expert's gate_up slice (pinned CPU)
    size_bytes = src.nelement() * src.element_size()
    gpu_buf = torch.empty_like(src, device=device)

    for _ in range(3):
        gpu_buf.copy_(src, non_blocking=False)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(num_trials):
        gpu_buf.copy_(src, non_blocking=False)
    end.record()
    torch.cuda.synchronize()

    elapsed_ms = start.elapsed_time(end)
    bandwidth = (size_bytes * num_trials / (1024**3)) / (elapsed_ms / 1000)
    return {
        "tensor_mb": size_bytes / (1024**2),
        "transfer_time_ms": elapsed_ms / num_trials,
        "bandwidth_gb_s": bandwidth,
    }


def benchmark_generation(model, tokenizer, prompts, max_tokens, device):
    """Measure prefill latency and decode throughput per prompt."""
    results = []

    for prompt in prompts:
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        prefill_len = input_ids.size(1)
        model.reset_expert_caches()

        torch.cuda.synchronize()

        # Prefill throughput: single forward over the whole prompt. Only the
        # last position's logits are needed (logits_to_keep=1), which also
        # avoids OOM on long prompts.
        t0 = time.perf_counter()
        _ = model.forward(input_ids, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        prefill_time = time.perf_counter() - t0

        # Decode throughput: end-to-end generation (greedy)
        model.reset_expert_caches()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        generated = model.generate(
            input_ids, max_new_tokens=max_tokens, temperature=0.0
        )
        torch.cuda.synchronize()
        decode_time = time.perf_counter() - t0

        n_gen = len(generated)
        results.append({
            "prompt_tokens": prefill_len,
            "generated_tokens": n_gen,
            "prefill_time_s": prefill_time,
            "decode_time_s": decode_time,
            "prefill_tok_s": prefill_len / prefill_time if prefill_time else 0,
            "decode_tok_s": n_gen / decode_time if decode_time else 0,
            "expert_stats": model.expert_stats(),
            "sample": tokenizer.decode(generated, skip_special_tokens=True)[:80],
        })

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark Offloaded Gemma")
    parser.add_argument("--model", type=str, default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    dtype = torch.float16
    device = args.device

    config = OffloadConfig(model_name=args.model, device=device)
    arch = resolve_arch_config(args.model)

    print(f"Model: {args.model}")
    print(f"Architecture: {'MoE' if arch.is_moe else 'Dense'}")
    print(f"Layers: {arch.num_layers}, Hidden: {arch.hidden_size}")
    if arch.is_moe:
        print(f"Experts: {arch.num_experts}, Top-K: {arch.top_k_experts}")
        expert_size = compute_expert_numel(arch) * 2
        print(f"Expert size: {expert_size / (1024**2):.2f} MB")
    print()

    print("Loading model (cold experts -> CPU/RAM, rest -> GPU)...")
    t0 = time.time()
    model = OffloadedGemmaModel.from_pretrained(arch, config, device, dtype)
    print(f"  Loaded in {time.time() - t0:.1f}s")
    gpu_mb = torch.cuda.memory_allocated(device) / (1024**2)
    print(f"  GPU memory after load: {gpu_mb:.0f} MB ({gpu_mb/1024:.2f} GB)")
    print()

    tokenizer = load_tokenizer(args.model)

    # Promote hottest experts per layer to GPU.
    print(f"Warmup: promoting top-{config.gpu_hot_experts_per_layer} experts/layer to GPU...")
    t0 = time.time()
    model.warmup(tokenizer)
    print(f"  Warmup done in {time.time() - t0:.1f}s")
    gpu_mb = torch.cuda.memory_allocated(device) / (1024**2)
    print(f"  GPU memory after warmup: {gpu_mb:.0f} MB ({gpu_mb/1024:.2f} GB)")
    print()

    # Benchmark 2: Generation
    prompts = [
        "What is the meaning of life?",
        "Write a Python function to sort a list using quicksort.",
    ]

    print("=== Generation Performance ===")
    torch.cuda.reset_peak_memory_stats(device)
    results = benchmark_generation(model, tokenizer, prompts, args.max_tokens, device)

    for i, r in enumerate(results):
        print(f"  Prompt {i+1} ({r['prompt_tokens']} tokens):")
        print(f"    Prefill: {r['prefill_tok_s']:.1f} tok/s ({r['prefill_time_s']*1000:.0f} ms)")
        print(f"    Decode:  {r['decode_tok_s']:.1f} tok/s, {r['generated_tokens']} tokens")
        es = r["expert_stats"]
        print(f"    Expert compute: {es['gpu_fraction']*100:.1f}% on GPU "
              f"({es['gpu_expert_runs']} GPU / {es['cpu_expert_runs']} CPU runs)")
        print(f"    Sample: {r['sample']!r}")
    print()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    print(f"  Peak GPU memory: {peak_mb:.0f} MB ({peak_mb/1024:.2f} GB)")
    print()

    # Benchmark 3: Prefill throughput scaling. Batched GPU expert compute
    # scales with token count (vs flat per-token decode), but still trails
    # llama.cpp's compiled prefill (~450-880 tok/s) on this hardware.
    print("=== Prefill Throughput Scaling ===")
    for plen in (128, 256, 512, 1024):
        ids = torch.randint(10, 200000, (1, plen), device=device)
        model.reset_expert_caches()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            model.forward(ids, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"  {plen:>4} tokens: {plen/dt:6.0f} tok/s ({dt*1000:.0f} ms)")


if __name__ == "__main__":
    main()
