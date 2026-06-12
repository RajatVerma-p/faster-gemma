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

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class OffloadConfig:
    model_name: str = "google/gemma-4-26B-A4B-it"
    quantization: Literal["none", "q4_0", "nf4", "int8"] = "q4_0"
    # RTX 2070: 7.78 GB total, ~12 MiB used by Xorg display server
    gpu_memory_budget_gb: float = 7.0
    # GPU-resident expert cache per MoE layer. With 30 layers and ~11 MB/expert,
    # keep this small: 2/layer = ~0.66 GB total. Higher values risk OOM on 8 GB.
    max_experts_cached_per_layer: int = 2
    prefetch_strategy: Literal["per_layer", "look_ahead"] = "per_layer"
    num_prefetch_layers: int = 1
    max_context_length: int = 4096
    pin_memory: bool = True
    double_buffer: bool = True
    device: str = "cuda:0"
    # RTX 2070 (compute 7.5) supports FP16 tensor cores natively; BF16 is emulated
    dtype: str = "float16"
    num_transfer_streams: int = 2
    # PCIe 3.0 x16: ~12 GB/s effective bandwidth
    pcie_bandwidth_gb_s: float = 12.0
    # CPU threads for expert FFN matmuls (i9-7960X: 16 physical cores).
    cpu_threads: int = 16
    # Per-layer torch.compile of the decoder scaffolding (v0.4 Change 1). Fuses
    # attention/norms/router/dense-MLP kernels: ~50 -> ~23 ms scaffolding/token,
    # decode 6.6 -> 7.6 tok/s, bit-exact vs reference. Requires the StaticCache
    # decode loop (see OffloadedGemmaModel._generate_static) — enabling this flag
    # routes generate() through it automatically. Default False to keep the plain
    # HF generate() path available; flip True for the compiled path.
    compile_model: bool = False
    # Hottest experts per layer kept resident on GPU as int8 (computed there,
    # no transfer). int8 ~5.5 MB/expert: 12/layer x 30 x 5.5 MB ~= 2.0 GB,
    # peak ~6.6 GB with activations — safe on 8 GB. Routing is ~58% concentrated
    # in top-8, so 12/layer runs ~half the expert compute on the GPU.
    gpu_hot_experts_per_layer: int = 12
    # v0.4 Change 2: run the cold (CPU) expert matmul in a separate process whose
    # expert weights live in shared memory, so the ~30-48 ms/token CPU matmul can
    # overlap GPU work. Modes (measured tradeoffs noted inline):
    #   "off"      inline v0.3 path (default).
    #   "sync"     worker computes, main waits — bit-exact, validates plumbing.
    #   "overlap"  collect THIS layer's cold before the combine — bit-exact, but
    #              the 1-layer hiding window is too small (~0.91x, not faster).
    #   "pipeline" collect the PREVIOUS layer's cold (one layer late) — ~1.18x,
    #              but lossy (cold goes through a joint nonlinear norm one layer
    #              stale; ~73% argmax parity). Needs a perplexity eval before use.
    # None beats Ollama alone; the throughput lever is Change 3 (shrink the matmul).
    async_experts: Literal["off", "sync", "pipeline", "overlap"] = "off"
    # v0.4 Change 3a: compute the GPU hot experts with a single fused grouped
    # int8-dequant GEMV (Triton) instead of a per-expert dequant+F.linear loop.
    # At single-token decode the loop is launch-bound (the on-the-fly int8->fp16
    # dequant is ~79% of hot cost); the fused kernel dequantizes in registers and
    # does the whole layer's hot experts in 2 launches. Microbench: 84 -> 6 ms/token
    # on the hot branch, bit-close to the int8 loop. Decode-only (prefill falls
    # back to the loop). See fused_expert_kernel.py / bench_fused_kernel.py.
    fused_hot_experts: bool = False


@dataclass
class ModelArchConfig:
    """Resolved architecture config from model inspection."""
    num_layers: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    num_attention_heads: int = 0
    num_kv_heads: int = 0
    num_global_kv_heads: int = 0
    head_dim: int = 0
    global_head_dim: int = 0
    vocab_size: int = 0
    is_moe: bool = False
    num_experts: int = 0
    top_k_experts: int = 0
    moe_intermediate_size: int = 0
    has_shared_expert: bool = False
    hidden_activation: str = "gelu_pytorch_tanh"
    sliding_window: int = 1024
    layer_types: list = field(default_factory=list)
    attention_k_eq_v: bool = False
    final_logit_softcapping: float = 0.0
