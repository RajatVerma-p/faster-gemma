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
CLI entry point for offloaded Gemma inference.

Usage:
    python3 run.py --model google/gemma-4-26B-A4B-it --prompt "Hello" --max-tokens 128
    python3 run.py --model google/gemma-4-12b-it --prompt "Hello" --max-tokens 128
"""

import argparse
import time
import torch

from config import OffloadConfig
from model_loader import (
    resolve_arch_config,
    download_model,
    load_experts_to_pinned_memory,
    load_ffn_layers_to_pinned_memory,
    load_gpu_resident_weights,
    load_tokenizer,
)
from offloaded_model import OffloadedGemmaModel


def parse_args():
    parser = argparse.ArgumentParser(description="Offloaded Gemma Inference")
    parser.add_argument("--model", type=str, default="google/gemma-4-26B-A4B-it",
                        help="HuggingFace model name")
    parser.add_argument("--prompt", type=str, default="Explain quantum computing in simple terms.",
                        help="Input prompt")
    parser.add_argument("--max-tokens", type=int, default=128,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--gpu-budget-gb", type=float, default=7.5,
                        help="GPU memory budget in GB")
    parser.add_argument("--quantization", type=str, default="q4_0",
                        choices=["none", "q4_0", "nf4", "int8"])
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Model cache directory")
    parser.add_argument("--max-context", type=int, default=4096,
                        help="Maximum context length")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    dtype = torch.float16

    config = OffloadConfig(
        model_name=args.model,
        quantization=args.quantization,
        gpu_memory_budget_gb=args.gpu_budget_gb,
        max_context_length=args.max_context,
        device=args.device,
    )

    print(f"=== Offloaded Gemma Inference ===")
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"GPU budget: {args.gpu_budget_gb} GB")
    print()

    # Step 1: Resolve architecture
    print("Resolving model architecture...")
    arch = resolve_arch_config(args.model)
    print(f"  Layers: {arch.num_layers}")
    print(f"  Hidden: {arch.hidden_size}")
    print(f"  MoE: {arch.is_moe}")
    if arch.is_moe:
        print(f"  Experts: {arch.num_experts} (top-{arch.top_k_experts})")
    print()

    # Step 2: Download model
    print("Downloading model weights...")
    t0 = time.time()
    model_path = download_model(args.model, cache_dir=args.cache_dir)
    print(f"  Done in {time.time() - t0:.1f}s")
    print()

    # Step 3: Load experts/FFN to pinned RAM
    print("Loading offloaded weights to pinned RAM...")
    t0 = time.time()
    if arch.is_moe:
        expert_store = load_experts_to_pinned_memory(
            model_path, arch, dtype=dtype, pin_memory=config.pin_memory
        )
    else:
        expert_store = load_ffn_layers_to_pinned_memory(
            model_path, arch, dtype=dtype, pin_memory=config.pin_memory
        )
    ram_gb = expert_store.total_memory_bytes / (1024**3)
    print(f"  Loaded {ram_gb:.2f} GB to pinned RAM in {time.time() - t0:.1f}s")
    print()

    # Step 4: Load GPU-resident weights
    print("Loading GPU-resident weights (attention, embeddings, routers)...")
    t0 = time.time()
    gpu_weights = load_gpu_resident_weights(model_path, arch, args.device, dtype=dtype)
    gpu_gb = sum(t.nelement() * t.element_size() for t in gpu_weights.values()) / (1024**3)
    print(f"  Loaded {gpu_gb:.2f} GB to GPU in {time.time() - t0:.1f}s")
    print()

    # Step 5: Build model
    print("Building offloaded model...")
    model = OffloadedGemmaModel(
        config=config,
        arch=arch,
        gpu_weights=gpu_weights,
        expert_store=expert_store,
        device=args.device,
        dtype=dtype,
    )
    print("  Ready.")
    print()

    # Step 6: Tokenize and generate
    print("Loading tokenizer...")
    tokenizer = load_tokenizer(args.model)

    input_ids = tokenizer.encode(args.prompt, return_tensors="pt").to(args.device)
    print(f"Prompt ({input_ids.size(1)} tokens): {args.prompt}")
    print()

    print("Generating...")
    t0 = time.time()
    output_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    elapsed = time.time() - t0

    output_text = tokenizer.decode(output_ids, skip_special_tokens=True)
    tokens_per_sec = len(output_ids) / elapsed

    print(f"\n{'='*60}")
    print(f"Output ({len(output_ids)} tokens, {tokens_per_sec:.1f} tok/s):")
    print(f"{'='*60}")
    print(output_text)
    print(f"\n{'='*60}")
    print(f"Time: {elapsed:.2f}s | Tokens: {len(output_ids)} | Speed: {tokens_per_sec:.1f} tok/s")

    # Memory summary
    allocated = torch.cuda.memory_allocated(args.device) / (1024**3)
    reserved = torch.cuda.memory_reserved(args.device) / (1024**3)
    print(f"GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")


if __name__ == "__main__":
    main()
