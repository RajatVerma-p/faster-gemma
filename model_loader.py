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
Model loader that partitions Gemma weights into GPU-resident
and RAM-resident components for expert offloading.
"""

import gc
import torch
from pathlib import Path
from typing import Optional

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from safetensors import safe_open
from huggingface_hub import snapshot_download

from config import OffloadConfig, ModelArchConfig
from memory_manager import PinnedExpertStore


def resolve_arch_config(model_name: str) -> ModelArchConfig:
    """Load HuggingFace config and extract architecture parameters."""
    hf_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)

    # Gemma4 uses a nested text_config for the language model
    if hasattr(hf_config, "text_config"):
        tc = hf_config.text_config
    else:
        tc = hf_config

    arch = ModelArchConfig(
        num_layers=getattr(tc, "num_hidden_layers", 0),
        hidden_size=getattr(tc, "hidden_size", 0),
        intermediate_size=getattr(tc, "intermediate_size", 0),
        num_attention_heads=getattr(tc, "num_attention_heads", 0),
        num_kv_heads=getattr(tc, "num_key_value_heads", 0),
        num_global_kv_heads=getattr(tc, "num_global_key_value_heads", 0),
        head_dim=getattr(tc, "head_dim", 0),
        global_head_dim=getattr(tc, "global_head_dim", 0),
        vocab_size=getattr(tc, "vocab_size", 0),
        hidden_activation=getattr(tc, "hidden_activation", "gelu_pytorch_tanh"),
        sliding_window=getattr(tc, "sliding_window", 1024),
        layer_types=getattr(tc, "layer_types", []),
        attention_k_eq_v=getattr(tc, "attention_k_eq_v", False),
        final_logit_softcapping=getattr(tc, "final_logit_softcapping", 0.0),
    )

    if getattr(tc, "enable_moe_block", False):
        arch.is_moe = True
        arch.num_experts = getattr(tc, "num_experts", 128)
        arch.top_k_experts = getattr(tc, "top_k_experts", 8)
        arch.moe_intermediate_size = getattr(tc, "moe_intermediate_size", 0)
        arch.has_shared_expert = getattr(tc, "has_shared_expert", False)

    return arch


def compute_expert_numel(arch: ModelArchConfig) -> int:
    """Compute number of elements in one expert's parameters.

    Each expert has: gate_proj, up_proj (hidden -> moe_intermediate)
                     down_proj (moe_intermediate -> hidden)
    """
    intermediate = arch.moe_intermediate_size or arch.intermediate_size
    return arch.hidden_size * intermediate * 3  # gate + up + down


def compute_ffn_numel(arch: ModelArchConfig) -> int:
    """Compute number of elements in one dense FFN layer's parameters."""
    return arch.hidden_size * arch.intermediate_size * 3


def download_model(model_name: str, cache_dir: Optional[str] = None) -> Path:
    """Download model files from HuggingFace Hub."""
    path = snapshot_download(
        model_name,
        cache_dir=cache_dir,
        ignore_patterns=["*.bin", "*.msgpack"],
    )
    return Path(path)


def _expert_keys(layer_idx: int) -> tuple[str, str]:
    """Return the packed expert weight keys for a Gemma 4 layer.

    Gemma 4 stores experts as packed tensors:
      - gate_up_proj: [num_experts, 2*moe_intermediate, hidden]
      - down_proj: [num_experts, hidden, moe_intermediate]
    """
    base = f"model.language_model.layers.{layer_idx}.experts"
    return (f"{base}.gate_up_proj", f"{base}.down_proj")


def _ffn_keys(layer_idx: int) -> list[str]:
    """Return the shared MLP weight keys for a layer."""
    base = f"model.language_model.layers.{layer_idx}.mlp"
    return [
        f"{base}.gate_proj.weight",
        f"{base}.up_proj.weight",
        f"{base}.down_proj.weight",
    ]


def load_experts_to_pinned_memory(
    model_path: Path,
    arch: ModelArchConfig,
    dtype: torch.dtype = torch.float16,
    pin_memory: bool = True,
) -> PinnedExpertStore:
    """Load all expert weights from safetensors into pinned CPU memory.

    Gemma 4 stores all experts packed in two tensors per layer:
      - gate_up_proj: [num_experts, 2*moe_intermediate, hidden_size]
      - down_proj: [num_experts, hidden_size, moe_intermediate]

    We slice these into per-expert contiguous tensors for selective DMA.
    Each expert's storage layout: [gate_up_flat | down_flat]
    """
    expert_numel = compute_expert_numel(arch)
    store = PinnedExpertStore(
        num_layers=arch.num_layers,
        num_experts=arch.num_experts,
        expert_size_bytes=expert_numel * torch.finfo(dtype).bits // 8,
        dtype=dtype,
        pin=pin_memory,
    )

    safetensor_files = sorted(model_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")

    key_to_file: dict[str, Path] = {}
    for sf_path in safetensor_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                key_to_file[key] = sf_path

    intermediate = arch.moe_intermediate_size or arch.intermediate_size

    for layer_idx in range(arch.num_layers):
        gate_up_key, down_key = _expert_keys(layer_idx)

        if gate_up_key not in key_to_file:
            continue

        # Load packed tensors
        sf_path = key_to_file[gate_up_key]
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            # [num_experts, 2*moe_intermediate, hidden_size]
            gate_up_packed = f.get_tensor(gate_up_key).to(dtype)

        sf_path = key_to_file[down_key]
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            # [num_experts, hidden_size, moe_intermediate]
            down_packed = f.get_tensor(down_key).to(dtype)

        # Slice per-expert and store as contiguous flat tensors
        for expert_idx in range(arch.num_experts):
            gate_up_slice = gate_up_packed[expert_idx].contiguous().view(-1)
            down_slice = down_packed[expert_idx].contiguous().view(-1)
            expert_tensor = torch.cat([gate_up_slice, down_slice])

            if pin_memory:
                expert_tensor = expert_tensor.pin_memory()
            store.load_expert(layer_idx, expert_idx, expert_tensor)

        del gate_up_packed, down_packed
        gc.collect()

    return store


def load_ffn_layers_to_pinned_memory(
    model_path: Path,
    arch: ModelArchConfig,
    dtype: torch.dtype = torch.float16,
    pin_memory: bool = True,
) -> PinnedExpertStore:
    """Load dense FFN layers into pinned memory (for non-MoE models like 12B).

    Reuses PinnedExpertStore with expert_idx=0 for each layer's FFN.
    """
    ffn_numel = compute_ffn_numel(arch)
    store = PinnedExpertStore(
        num_layers=arch.num_layers,
        num_experts=1,
        expert_size_bytes=ffn_numel * torch.finfo(dtype).bits // 8,
        dtype=dtype,
        pin=pin_memory,
    )

    safetensor_files = sorted(model_path.glob("*.safetensors"))
    key_to_file: dict[str, Path] = {}
    for sf_path in safetensor_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                key_to_file[key] = sf_path

    for layer_idx in range(arch.num_layers):
        keys = _ffn_keys(layer_idx)
        if keys[0] not in key_to_file:
            continue

        ffn_tensor = torch.empty(ffn_numel, dtype=dtype)
        offset = 0
        for key in keys:
            sf_path = key_to_file[key]
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                weight = f.get_tensor(key).to(dtype)
                numel = weight.numel()
                ffn_tensor[offset:offset + numel].copy_(weight.view(-1))
                offset += numel

        if pin_memory:
            ffn_tensor = ffn_tensor.pin_memory()
        store.load_expert(layer_idx, 0, ffn_tensor)

    return store


def load_gpu_resident_weights(
    model_path: Path,
    arch: ModelArchConfig,
    device: str,
    dtype: torch.dtype = torch.float16,
) -> dict[str, torch.Tensor]:
    """Load GPU-resident weights: embeddings, attention, layer norms, shared MLP, routers.

    For Gemma 4, the key prefix is model.language_model.layers.X.
    GPU-resident includes everything EXCEPT the packed expert tensors
    (experts.gate_up_proj and experts.down_proj).

    Returns a flat dict of key -> GPU tensor.
    """
    gpu_weights: dict[str, torch.Tensor] = {}

    safetensor_files = sorted(model_path.glob("*.safetensors"))

    # Keys to EXCLUDE from GPU (these go to RAM)
    ram_patterns = [
        ".experts.gate_up_proj",
        ".experts.down_proj",
    ]
    # Also exclude vision tower (not needed for text-only inference)
    skip_patterns = [
        "model.vision_tower",
        "model.embed_vision",
        "model.multi_modal_projector",
    ]

    for sf_path in safetensor_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                # Skip vision components
                if any(pat in key for pat in skip_patterns):
                    continue
                # Skip expert bulk tensors (loaded to RAM separately)
                if any(pat in key for pat in ram_patterns):
                    continue
                # Everything else goes to GPU
                tensor = f.get_tensor(key).to(dtype).to(device)
                gpu_weights[key] = tensor

    return gpu_weights


def load_tokenizer(model_name: str):
    """Load the tokenizer for the model."""
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
