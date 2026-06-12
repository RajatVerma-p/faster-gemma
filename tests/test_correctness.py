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
Integration tests for model correctness.

These tests require a GPU and model weights to be available.
Run with: pytest tests/test_correctness.py -v --slow
"""

import pytest
import torch

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ModelArchConfig
from memory_manager import PinnedExpertStore, GPUExpertBuffer, TransferEngine
from expert_cache import ExpertLRUCache
from prefetch import PrefetchScheduler


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


class TestMoEForward:
    """Test MoE routing and computation with synthetic weights."""

    def setup_method(self):
        self.device = "cuda:0"
        self.dtype = torch.float16
        self.hidden_size = 64
        self.intermediate = 128
        self.num_experts = 8
        self.top_k = 2
        self.expert_numel = self.hidden_size * self.intermediate * 3

        self.arch = ModelArchConfig(
            num_layers=2,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate,
            num_attention_heads=4,
            num_kv_heads=2,
            vocab_size=1000,
            is_moe=True,
            num_experts=self.num_experts,
            top_k_experts=self.top_k,
            moe_intermediate_size=self.intermediate,
            has_shared_expert=False,
        )

    def _make_expert_store(self):
        store = PinnedExpertStore(
            num_layers=2, num_experts=self.num_experts,
            expert_size_bytes=self.expert_numel * 2,
            dtype=self.dtype, pin=True,
        )
        for li in range(2):
            for ei in range(self.num_experts):
                tensor = torch.randn(self.expert_numel, dtype=self.dtype).pin_memory()
                store.load_expert(li, ei, tensor)
        return store

    def test_routing_selects_top_k(self):
        """Router selects exactly top_k experts per token."""
        router_weight = torch.randn(
            self.num_experts, self.hidden_size,
            dtype=self.dtype, device=self.device,
        )

        hidden = torch.randn(1, 5, self.hidden_size, dtype=self.dtype, device=self.device)
        flat = hidden.view(-1, self.hidden_size)

        logits = torch.matmul(flat, router_weight.t())
        _, indices = torch.topk(logits, self.top_k, dim=-1)

        assert indices.shape == (5, self.top_k)
        assert indices.min() >= 0
        assert indices.max() < self.num_experts

    def test_expert_transfer_preserves_data(self):
        """Transferred experts match pinned source exactly."""
        store = self._make_expert_store()
        buf = GPUExpertBuffer(
            max_experts=self.top_k, expert_numel=self.expert_numel,
            dtype=self.dtype, device=self.device, double_buffer=True,
        )
        engine = TransferEngine(device=self.device)

        expert_indices = [2, 5]
        event = engine.transfer_experts(store, buf, layer_idx=0, expert_indices=expert_indices)
        event.synchronize()
        buf.swap_buffers()

        for slot, ei in enumerate(expert_indices):
            gpu_data = buf.active_buffer[slot].cpu()
            cpu_data = store.get_expert(0, ei)
            assert torch.equal(gpu_data, cpu_data)

    def test_prefetch_scheduler_determines_needed(self):
        """Scheduler correctly identifies which experts need transfer vs cached."""
        store = self._make_expert_store()
        buf = GPUExpertBuffer(
            max_experts=8, expert_numel=self.expert_numel,
            dtype=self.dtype, device=self.device, double_buffer=True,
        )
        engine = TransferEngine(device=self.device)
        cache = ExpertLRUCache(capacity_per_layer=4, num_layers=2, device=self.device)

        # Pre-cache experts 0, 1
        cache.put(0, 0, torch.zeros(self.expert_numel, dtype=self.dtype, device=self.device))
        cache.put(0, 1, torch.zeros(self.expert_numel, dtype=self.dtype, device=self.device))

        router_weights = {
            0: torch.randn(self.num_experts, self.hidden_size, dtype=self.dtype, device=self.device),
            1: torch.randn(self.num_experts, self.hidden_size, dtype=self.dtype, device=self.device),
        }

        scheduler = PrefetchScheduler(
            arch=self.arch, expert_store=store, gpu_buffer=buf,
            transfer_engine=engine, cache=cache,
            router_weights=router_weights, device=self.device,
        )

        needed = [0, 1, 3, 5]
        to_transfer = scheduler.determine_transfers_needed(0, needed)

        assert 0 not in to_transfer  # already cached
        assert 1 not in to_transfer  # already cached
        assert 3 in to_transfer
        assert 5 in to_transfer
