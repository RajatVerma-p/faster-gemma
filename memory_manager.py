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
Memory manager for expert offloading.

Handles pinned CPU memory allocation for expert weights and async
DMA transfers to GPU via dedicated CUDA streams.
"""

import torch
from dataclasses import dataclass
from typing import Optional

from config import OffloadConfig


@dataclass
class ExpertSlot:
    """A contiguous GPU buffer that holds one expert's weights."""
    buffer: torch.Tensor
    layer_idx: int = -1
    expert_idx: int = -1
    is_occupied: bool = False


class PinnedExpertStore:
    """Stores all expert weights in pinned CPU memory for fast DMA transfer."""

    def __init__(self, num_layers: int, num_experts: int, expert_size_bytes: int,
                 dtype: torch.dtype = torch.float16, pin: bool = True):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.expert_size_bytes = expert_size_bytes
        self.dtype = dtype
        self._store: dict[tuple[int, int], torch.Tensor] = {}
        self.pin = pin

    def load_expert(self, layer_idx: int, expert_idx: int, tensor: torch.Tensor):
        """Store an expert's weights in pinned memory."""
        if self.pin and not tensor.is_pinned():
            tensor = tensor.pin_memory()
        self._store[(layer_idx, expert_idx)] = tensor

    def get_expert(self, layer_idx: int, expert_idx: int) -> Optional[torch.Tensor]:
        """Retrieve an expert's weights from the pinned store."""
        return self._store.get((layer_idx, expert_idx))

    def has_expert(self, layer_idx: int, expert_idx: int) -> bool:
        return (layer_idx, expert_idx) in self._store

    @property
    def total_memory_bytes(self) -> int:
        return sum(t.nelement() * t.element_size() for t in self._store.values())


class GPUExpertBuffer:
    """Double-buffered GPU memory for active experts.

    Enables overlapping computation on one buffer while transferring
    the next layer's experts into the other buffer.
    """

    def __init__(self, max_experts: int, expert_numel: int,
                 dtype: torch.dtype, device: str, double_buffer: bool = True):
        self.max_experts = max_experts
        self.expert_numel = expert_numel
        self.dtype = dtype
        self.device = device
        self.num_buffers = 2 if double_buffer else 1

        self.buffers = [
            torch.empty(max_experts, expert_numel, dtype=dtype, device=device)
            for _ in range(self.num_buffers)
        ]
        self.active_buffer_idx = 0
        self.buffer_contents: list[list[tuple[int, int]]] = [[] for _ in range(self.num_buffers)]

    @property
    def active_buffer(self) -> torch.Tensor:
        return self.buffers[self.active_buffer_idx]

    @property
    def transfer_buffer(self) -> torch.Tensor:
        return self.buffers[(self.active_buffer_idx + 1) % self.num_buffers]

    def swap_buffers(self):
        """Swap active and transfer buffers."""
        self.active_buffer_idx = (self.active_buffer_idx + 1) % self.num_buffers

    def get_expert_from_buffer(self, slot_idx: int) -> torch.Tensor:
        """Get a single expert tensor from the active buffer."""
        return self.active_buffer[slot_idx]


class TransferEngine:
    """Manages async CPU→GPU transfers using dedicated CUDA streams."""

    def __init__(self, device: str, num_streams: int = 2):
        self.device = device
        self.streams = [torch.cuda.Stream(device=device) for _ in range(num_streams)]
        self._current_stream_idx = 0
        self._pending_events: list[torch.cuda.Event] = []

    @property
    def current_stream(self) -> torch.cuda.Stream:
        return self.streams[self._current_stream_idx]

    def next_stream(self) -> torch.cuda.Stream:
        self._current_stream_idx = (self._current_stream_idx + 1) % len(self.streams)
        return self.current_stream

    def transfer_experts(
        self,
        expert_store: PinnedExpertStore,
        gpu_buffer: GPUExpertBuffer,
        layer_idx: int,
        expert_indices: list[int],
        use_transfer_buffer: bool = True,
    ) -> torch.cuda.Event:
        """Async transfer a set of experts from pinned RAM to GPU buffer.

        Returns a CUDA event that signals completion of the transfer.
        """
        stream = self.next_stream()
        target = gpu_buffer.transfer_buffer if use_transfer_buffer else gpu_buffer.active_buffer

        event = torch.cuda.Event()

        with torch.cuda.stream(stream):
            for slot_idx, expert_idx in enumerate(expert_indices):
                src = expert_store.get_expert(layer_idx, expert_idx)
                if src is None:
                    raise ValueError(
                        f"Expert ({layer_idx}, {expert_idx}) not found in store"
                    )
                target[slot_idx].copy_(src, non_blocking=True)
            event.record(stream)

        buf_idx = (gpu_buffer.active_buffer_idx + 1) % gpu_buffer.num_buffers if use_transfer_buffer else gpu_buffer.active_buffer_idx
        gpu_buffer.buffer_contents[buf_idx] = [(layer_idx, ei) for ei in expert_indices]

        self._pending_events.append(event)
        return event

    def synchronize(self):
        """Wait for all pending transfers to complete."""
        for event in self._pending_events:
            event.synchronize()
        self._pending_events.clear()

    def wait_event(self, event: torch.cuda.Event, on_stream: Optional[torch.cuda.Stream] = None):
        """Make a stream wait for a transfer event to complete."""
        if on_stream is None:
            event.synchronize()
        else:
            on_stream.wait_event(event)
