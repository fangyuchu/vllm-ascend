# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.sentinel.hbm_uce import clear_kv_repair_plan, get_kv_repair_plan


@pytest.fixture
def npu(monkeypatch):
    npu = SimpleNamespace(
        check_uce_in_memory=Mock(return_value=3),
        _get_uce_addr=Mock(),
        _recovery=SimpleNamespace(update_npu_storage_to_safe=Mock()),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    return npu


def test_aligned_shared_slab_and_strided_kv_views(npu):
    backing = torch.full((64,), 0xAB, dtype=torch.uint8)
    # An aligned suballocation exposes two non-contiguous K/V planes in one storage.
    pages = backing[8:56].view(3, 2, 8)
    key, value = pages[:, 0], pages[:, 1]
    npu._get_uce_addr.return_value = [
        {"ptr": backing.data_ptr() + 2, "size": 2},
        {"ptr": value[1].data_ptr() + 1, "size": 3},
    ]
    expected = backing.clone()
    expected[2:4] = 0
    expected[33:36] = 0
    plan = get_kv_repair_plan(backing.device, [key, value, key])
    npu._recovery.update_npu_storage_to_safe.assert_called_once_with(backing.untyped_storage())
    assert torch.all(backing == 0xAB)
    clear_kv_repair_plan(plan)
    assert torch.equal(backing, expected)


def test_report_spanning_adjacent_allocations(npu):
    memory = bytearray([7] * 64)
    left = torch.frombuffer(memory, dtype=torch.uint8, count=32)
    right = torch.frombuffer(memory, dtype=torch.uint8, offset=32)
    npu.check_uce_in_memory.return_value = 2
    npu._get_uce_addr.return_value = [{"ptr": left.data_ptr() + 30, "size": 5}]
    clear_kv_repair_plan(get_kv_repair_plan(left.device, [right, left]))
    assert memory == bytes([7] * 30 + [0] * 5 + [7] * 29)
    assert npu._recovery.update_npu_storage_to_safe.call_count == 2


@pytest.mark.parametrize("bad_report", ["gap", "missing", "zero_size", "wrong_type"])
def test_reject_entire_report_before_marking_storage(npu, bad_report):
    memory = bytearray([7] * 64)
    left = torch.frombuffer(memory, dtype=torch.uint8, count=30)
    right = torch.frombuffer(memory, dtype=torch.uint8, offset=32)
    reports = {
        "gap": [{"ptr": left.data_ptr() + 29, "size": 5}],
        "missing": [{"size": 4}],
        "zero_size": [{"ptr": left.data_ptr(), "size": 0}],
        "wrong_type": ["unknown"],
    }
    npu._get_uce_addr.return_value = [{"ptr": left.data_ptr(), "size": 1}, *reports[bad_report]]
    with pytest.raises(RuntimeError, match="HBM UCE"):
        get_kv_repair_plan(left.device, [left, right])
    npu._recovery.update_npu_storage_to_safe.assert_not_called()
    assert memory == bytes([7] * 64)


def test_normal_reset_and_unclassifiable_device_reports(npu):
    device = torch.device("cpu")
    npu.check_uce_in_memory.return_value = 0
    assert not get_kv_repair_plan(device, [])
    npu.check_uce_in_memory.return_value = 1
    with pytest.raises(RuntimeError, match="outside recoverable"):
        get_kv_repair_plan(device, [])
    npu._get_uce_addr.assert_not_called()
    npu.check_uce_in_memory.return_value = 3
    npu._get_uce_addr.return_value = []
    with pytest.raises(RuntimeError, match="Missing HBM UCE"):
        get_kv_repair_plan(device, [])


def test_changed_backing_is_rejected_before_any_write(npu):
    first, second = (torch.full((16,), 7, dtype=torch.uint8) for _ in range(2))
    npu._get_uce_addr.return_value = [
        {"ptr": first.data_ptr(), "size": 1},
        {"ptr": second.data_ptr() + 15, "size": 1},
    ]
    plan = get_kv_repair_plan(first.device, [first, second])
    second.untyped_storage().resize_(8)
    with pytest.raises(RuntimeError, match="KV backing storage changed"):
        clear_kv_repair_plan(plan)
    assert torch.all(first == 7)
