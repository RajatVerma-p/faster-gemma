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
LRU cache for experts already on GPU.

Avoids redundant RAM→GPU transfers when the same experts are
reused across consecutive tokens (common during generation).
"""

import torch
from collections import OrderedDict
from typing import Optional


class ExpertLRUCache:
    """LRU cache tracking which experts are currently on GPU.

    Does NOT own the memory — it tracks positions within GPUExpertBuffer
    and evicts least-recently-used entries when the buffer is full.
    """

    def __init__(self, capacity_per_layer: int, num_layers: int, device: str):
        self.capacity = capacity_per_layer
        self.num_layers = num_layers
        self.device = device
        self._cache: list[OrderedDict[int, CachedExpert]] = [
            OrderedDict() for _ in range(num_layers)
        ]

    def get(self, layer_idx: int, expert_idx: int) -> Optional["CachedExpert"]:
        """Look up a cached expert. Returns None if not cached."""
        layer_cache = self._cache[layer_idx]
        if expert_idx in layer_cache:
            layer_cache.move_to_end(expert_idx)
            return layer_cache[expert_idx]
        return None

    def put(self, layer_idx: int, expert_idx: int, tensor: torch.Tensor) -> Optional[int]:
        """Cache an expert tensor. Returns evicted expert_idx if cache was full."""
        layer_cache = self._cache[layer_idx]
        evicted = None

        if expert_idx in layer_cache:
            layer_cache.move_to_end(expert_idx)
            layer_cache[expert_idx].tensor = tensor
            return None

        if len(layer_cache) >= self.capacity:
            evicted_key, _ = layer_cache.popitem(last=False)
            evicted = evicted_key

        layer_cache[expert_idx] = CachedExpert(
            layer_idx=layer_idx,
            expert_idx=expert_idx,
            tensor=tensor,
        )
        return evicted

    def get_cached_indices(self, layer_idx: int) -> set[int]:
        """Return set of expert indices currently cached for a layer."""
        return set(self._cache[layer_idx].keys())

    def invalidate_layer(self, layer_idx: int):
        """Clear all cached experts for a layer."""
        self._cache[layer_idx].clear()

    def invalidate_all(self):
        """Clear entire cache."""
        for layer_cache in self._cache:
            layer_cache.clear()

    def stats(self) -> dict:
        """Return cache occupancy stats."""
        total = sum(len(lc) for lc in self._cache)
        return {
            "total_cached": total,
            "capacity": self.capacity * self.num_layers,
            "occupancy": total / (self.capacity * self.num_layers) if self.num_layers > 0 else 0,
        }


class CachedExpert:
    """Represents a cached expert on GPU."""
    __slots__ = ("layer_idx", "expert_idx", "tensor")

    def __init__(self, layer_idx: int, expert_idx: int, tensor: torch.Tensor):
        self.layer_idx = layer_idx
        self.expert_idx = expert_idx
        self.tensor = tensor
