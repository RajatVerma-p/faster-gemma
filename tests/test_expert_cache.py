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

"""Property-based tests for expert LRU cache."""

import pytest
import torch
from hypothesis import given, strategies as st, settings

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from expert_cache import ExpertLRUCache


@given(
    capacity=st.integers(min_value=2, max_value=16),
    num_layers=st.integers(min_value=1, max_value=4),
    accesses=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=3),
            st.integers(min_value=0, max_value=31),
        ),
        min_size=1, max_size=50,
    ),
)
@settings(max_examples=50, deadline=None)
def test_cache_never_exceeds_capacity(capacity, num_layers, accesses):
    """Cache never holds more than capacity items per layer."""
    cache = ExpertLRUCache(capacity_per_layer=capacity, num_layers=num_layers, device="cpu")

    for layer_idx, expert_idx in accesses:
        layer_idx = layer_idx % num_layers
        tensor = torch.zeros(16)
        cache.put(layer_idx, expert_idx, tensor)

    for li in range(num_layers):
        cached = cache.get_cached_indices(li)
        assert len(cached) <= capacity


@given(
    capacity=st.integers(min_value=2, max_value=8),
    inserts=st.lists(st.integers(min_value=0, max_value=31), min_size=1, max_size=30),
)
@settings(max_examples=50, deadline=None)
def test_lru_eviction_order(capacity, inserts):
    """Least recently used expert is evicted when cache is full."""
    cache = ExpertLRUCache(capacity_per_layer=capacity, num_layers=1, device="cpu")

    for expert_idx in inserts:
        tensor = torch.zeros(16)
        cache.put(0, expert_idx, tensor)

    # The most recently inserted/accessed items should be cached
    unique_recent = []
    seen = set()
    for ei in reversed(inserts):
        if ei not in seen:
            unique_recent.append(ei)
            seen.add(ei)
        if len(unique_recent) >= capacity:
            break

    cached = cache.get_cached_indices(0)
    for ei in unique_recent:
        assert ei in cached, f"Expert {ei} should be cached (recent access)"


def test_cache_get_promotes():
    """Accessing a cached expert moves it to most-recently-used."""
    cache = ExpertLRUCache(capacity_per_layer=3, num_layers=1, device="cpu")

    # Insert 0, 1, 2
    for i in range(3):
        cache.put(0, i, torch.zeros(16))

    # Access expert 0 (now most recent)
    cache.get(0, 0)

    # Insert expert 3 — should evict expert 1 (LRU), not 0
    cache.put(0, 3, torch.zeros(16))

    assert cache.get(0, 0) is not None  # 0 was promoted
    assert cache.get(0, 1) is None      # 1 was evicted (LRU)
    assert cache.get(0, 2) is not None
    assert cache.get(0, 3) is not None


def test_cache_invalidate():
    """Invalidation clears all entries."""
    cache = ExpertLRUCache(capacity_per_layer=8, num_layers=3, device="cpu")

    for li in range(3):
        for ei in range(8):
            cache.put(li, ei, torch.zeros(16))

    cache.invalidate_layer(1)
    assert len(cache.get_cached_indices(0)) == 8
    assert len(cache.get_cached_indices(1)) == 0
    assert len(cache.get_cached_indices(2)) == 8

    cache.invalidate_all()
    for li in range(3):
        assert len(cache.get_cached_indices(li)) == 0


def test_cache_put_returns_evicted():
    """put() returns the evicted expert index when cache is full."""
    cache = ExpertLRUCache(capacity_per_layer=2, num_layers=1, device="cpu")

    assert cache.put(0, 10, torch.zeros(16)) is None
    assert cache.put(0, 20, torch.zeros(16)) is None
    evicted = cache.put(0, 30, torch.zeros(16))
    assert evicted == 10  # Oldest entry evicted
