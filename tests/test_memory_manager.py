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

"""Property-based tests for the memory manager."""

import pytest
import torch
from hypothesis import given, strategies as st, settings, assume

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_manager import PinnedExpertStore, GPUExpertBuffer, TransferEngine


# Skip all tests if CUDA is not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


@given(
    num_layers=st.integers(min_value=1, max_value=4),
    num_experts=st.integers(min_value=1, max_value=8),
    expert_numel=st.integers(min_value=64, max_value=512),
)
@settings(max_examples=20, deadline=None)
def test_pinned_store_roundtrip(num_layers, num_experts, expert_numel):
    """Storing and retrieving experts preserves data."""
    store = PinnedExpertStore(
        num_layers=num_layers,
        num_experts=num_experts,
        expert_size_bytes=expert_numel * 2,
        dtype=torch.float16,
        pin=False,  # Don't pin in tests (avoids CUDA requirement for store)
    )

    for li in range(num_layers):
        for ei in range(num_experts):
            tensor = torch.randn(expert_numel, dtype=torch.float16)
            store.load_expert(li, ei, tensor)
            retrieved = store.get_expert(li, ei)
            assert retrieved is not None
            assert torch.equal(retrieved, tensor)


@given(
    num_layers=st.integers(min_value=1, max_value=4),
    num_experts=st.integers(min_value=1, max_value=8),
    expert_numel=st.integers(min_value=64, max_value=256),
)
@settings(max_examples=10, deadline=None)
def test_pinned_store_missing_expert(num_layers, num_experts, expert_numel):
    """Querying a non-existent expert returns None."""
    store = PinnedExpertStore(
        num_layers=num_layers,
        num_experts=num_experts,
        expert_size_bytes=expert_numel * 2,
        dtype=torch.float16,
        pin=False,
    )
    assert store.get_expert(0, 0) is None
    assert not store.has_expert(0, 0)


def test_gpu_buffer_double_buffer():
    """Double-buffer swap alternates correctly."""
    buf = GPUExpertBuffer(
        max_experts=4,
        expert_numel=128,
        dtype=torch.float16,
        device="cuda:0",
        double_buffer=True,
    )

    assert buf.active_buffer_idx == 0
    active0 = buf.active_buffer
    transfer0 = buf.transfer_buffer

    buf.swap_buffers()
    assert buf.active_buffer_idx == 1
    assert buf.active_buffer.data_ptr() == transfer0.data_ptr()
    assert buf.transfer_buffer.data_ptr() == active0.data_ptr()

    buf.swap_buffers()
    assert buf.active_buffer_idx == 0


def test_transfer_engine_basic():
    """Transfer engine moves data from CPU to GPU correctly."""
    expert_numel = 256
    store = PinnedExpertStore(
        num_layers=1, num_experts=4,
        expert_size_bytes=expert_numel * 2,
        dtype=torch.float16, pin=True,
    )

    # Load experts with known values
    for ei in range(4):
        tensor = torch.full((expert_numel,), float(ei), dtype=torch.float16).pin_memory()
        store.load_expert(0, ei, tensor)

    buf = GPUExpertBuffer(
        max_experts=4, expert_numel=expert_numel,
        dtype=torch.float16, device="cuda:0", double_buffer=True,
    )
    engine = TransferEngine(device="cuda:0", num_streams=2)

    event = engine.transfer_experts(store, buf, layer_idx=0, expert_indices=[0, 2, 3])
    event.synchronize()
    buf.swap_buffers()

    # Verify transfer
    slot0 = buf.active_buffer[0].cpu()
    slot1 = buf.active_buffer[1].cpu()
    slot2 = buf.active_buffer[2].cpu()

    assert torch.allclose(slot0, torch.full((expert_numel,), 0.0, dtype=torch.float16))
    assert torch.allclose(slot1, torch.full((expert_numel,), 2.0, dtype=torch.float16))
    assert torch.allclose(slot2, torch.full((expert_numel,), 3.0, dtype=torch.float16))
