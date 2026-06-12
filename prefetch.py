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
Expert prefetch strategies.

Determines which experts to load and initiates async transfers
ahead of when they're needed for computation.
"""

import torch
from typing import Optional

from config import ModelArchConfig
from memory_manager import PinnedExpertStore, GPUExpertBuffer, TransferEngine
from expert_cache import ExpertLRUCache


class PrefetchScheduler:
    """Coordinates expert prefetching with different strategies."""

    def __init__(
        self,
        arch: ModelArchConfig,
        expert_store: PinnedExpertStore,
        gpu_buffer: GPUExpertBuffer,
        transfer_engine: TransferEngine,
        cache: ExpertLRUCache,
        router_weights: dict[int, torch.Tensor],
        device: str,
    ):
        self.arch = arch
        self.expert_store = expert_store
        self.gpu_buffer = gpu_buffer
        self.transfer_engine = transfer_engine
        self.cache = cache
        self.router_weights = router_weights
        self.device = device
        self._pending_event: Optional[torch.cuda.Event] = None
        self._pending_experts: list[int] = []
        self._pending_layer: int = -1

    def compute_routing(self, layer_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the router to determine expert assignments.

        Args:
            layer_idx: Which MoE layer's router to use.
            hidden_states: [batch, seq_len, hidden_size] or [batch*seq_len, hidden_size]

        Returns:
            expert_indices: [num_tokens, top_k] tensor of selected expert indices
        """
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.view(-1, hidden_states.size(-1))

        router_weight = self.router_weights[layer_idx]
        router_logits = torch.matmul(hidden_states, router_weight.t())
        _, expert_indices = torch.topk(router_logits, self.arch.top_k_experts, dim=-1)
        return expert_indices

    def get_unique_experts(self, expert_indices: torch.Tensor) -> list[int]:
        """Extract unique expert indices needed across all tokens."""
        return sorted(expert_indices.unique().tolist())

    def determine_transfers_needed(
        self, layer_idx: int, needed_experts: list[int]
    ) -> list[int]:
        """Filter out experts already in GPU cache."""
        cached = self.cache.get_cached_indices(layer_idx)
        return [e for e in needed_experts if e not in cached]

    def prefetch_for_layer(
        self, layer_idx: int, hidden_states: torch.Tensor
    ) -> tuple[list[int], torch.cuda.Event]:
        """Per-layer prefetch: compute routing and start transfer.

        Returns the list of expert indices needed and an event for synchronization.
        If the needed experts exceed the buffer capacity, only the first batch is
        transferred; the MoE layer handles chunked processing.
        """
        expert_indices = self.compute_routing(layer_idx, hidden_states)
        needed = self.get_unique_experts(expert_indices)
        to_transfer = self.determine_transfers_needed(layer_idx, needed)

        # Cap transfer to buffer capacity
        max_slots = self.gpu_buffer.max_experts
        if len(to_transfer) > max_slots:
            to_transfer = to_transfer[:max_slots]

        event = None
        if to_transfer:
            event = self.transfer_engine.transfer_experts(
                self.expert_store, self.gpu_buffer,
                layer_idx, to_transfer,
                use_transfer_buffer=True,
            )

        self._pending_event = event
        self._pending_experts = needed
        self._pending_transfer = to_transfer
        self._pending_layer = layer_idx
        return needed, event

    def prefetch_next_layer(
        self, next_layer_idx: int, hidden_states: torch.Tensor
    ) -> Optional[torch.cuda.Event]:
        """Look-ahead prefetch: start loading next layer's experts during current computation.

        Uses current hidden states to predict next layer's routing.
        This is approximate but hides latency.
        """
        if next_layer_idx >= self.arch.num_layers:
            return None

        expert_indices = self.compute_routing(next_layer_idx, hidden_states)
        needed = self.get_unique_experts(expert_indices)
        to_transfer = self.determine_transfers_needed(next_layer_idx, needed)

        if not to_transfer:
            return None

        event = self.transfer_engine.transfer_experts(
            self.expert_store, self.gpu_buffer,
            next_layer_idx, to_transfer,
            use_transfer_buffer=True,
        )
        self._pending_event = event
        self._pending_experts = needed
        self._pending_layer = next_layer_idx
        return event

    def wait_for_pending(self, compute_stream: Optional[torch.cuda.Stream] = None):
        """Wait for any pending prefetch to complete."""
        if self._pending_event is not None:
            self.transfer_engine.wait_event(self._pending_event, compute_stream)
            self._pending_event = None

    def update_cache_after_layer(self, layer_idx: int, experts_used: list[int]):
        """Update LRU cache with the experts that were just used."""
        for expert_idx in experts_used:
            # The expert tensor is in the active buffer at some slot
            slot_idx = experts_used.index(expert_idx)
            tensor = self.gpu_buffer.get_expert_from_buffer(slot_idx)
            self.cache.put(layer_idx, expert_idx, tensor)


class DensePrefetchScheduler:
    """Simplified scheduler for dense models (12B) — just prefetches FFN layers."""

    def __init__(
        self,
        arch: ModelArchConfig,
        ffn_store: PinnedExpertStore,
        gpu_buffer: GPUExpertBuffer,
        transfer_engine: TransferEngine,
        device: str,
    ):
        self.arch = arch
        self.ffn_store = ffn_store
        self.gpu_buffer = gpu_buffer
        self.transfer_engine = transfer_engine
        self.device = device
        self._pending_event: Optional[torch.cuda.Event] = None

    def prefetch_ffn(self, layer_idx: int) -> Optional[torch.cuda.Event]:
        """Start async transfer of a layer's FFN weights to GPU."""
        if not self.ffn_store.has_expert(layer_idx, 0):
            return None

        event = self.transfer_engine.transfer_experts(
            self.ffn_store, self.gpu_buffer,
            layer_idx, [0],
            use_transfer_buffer=True,
        )
        self._pending_event = event
        return event

    def wait_for_pending(self, compute_stream: Optional[torch.cuda.Stream] = None):
        """Wait for pending FFN transfer."""
        if self._pending_event is not None:
            self.transfer_engine.wait_event(self._pending_event, compute_stream)
            self._pending_event = None
