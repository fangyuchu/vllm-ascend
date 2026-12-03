# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable

import torch

# Store the original base address as well as the allocation until device restart.
KvRepairPlan = dict[int, tuple[torch.UntypedStorage, list[tuple[int, int]]]]


def get_kv_repair_plan(device: torch.device, kv_caches: Iterable[torch.Tensor]) -> KvRepairPlan:
    """Classify the stopped device's entire UCE report before marking any storage safe."""
    import torch_npu

    # torch_npu reports 0 for no UCE, 1 for non-PTA memory, 2/3 for PTA memory.
    status = torch_npu.npu.check_uce_in_memory(device.index)
    if status == 0:
        return {}
    if status not in (2, 3):
        raise RuntimeError(f"HBM UCE outside recoverable KV storage (memory status {status})")
    entries = torch_npu.npu._get_uce_addr()
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Missing HBM UCE address ranges")

    # MRv2's flat kv_caches list contains views of dedicated KV allocations.
    # K/V planes and layers can alias one aligned backing, with arbitrary strides.
    storages = {}
    for tensor in kv_caches:
        if tensor.device == device and tensor.numel():
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage
    allocations = sorted(storages.items())
    plan: KvRepairPlan = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise RuntimeError("Invalid HBM UCE address range")
        start, size = entry.get("ptr"), entry.get("size")
        if type(start) is not int or type(size) is not int or start <= 0 or size <= 0:
            raise RuntimeError("Invalid HBM UCE address range")
        end = start + size
        cursor = start
        for base, storage in allocations:
            if base > cursor:
                break
            stop = min(end, base + storage.nbytes())
            if cursor < stop:
                _, ranges = plan.setdefault(base, (storage, []))
                ranges.append((cursor - base, stop - cursor))
                cursor = stop
                if cursor == end:
                    break
        if cursor != end:
            raise RuntimeError(f"HBM UCE range {start:#x}+{size} includes memory outside the worker KV cache")

    for storage, _ in plan.values():
        torch_npu.npu._recovery.update_npu_storage_to_safe(storage)
    return plan


def clear_kv_repair_plan(plan: KvRepairPlan) -> None:
    """Overwrite only the reported bytes after restart, including reports spanning allocations."""
    slices = []
    for base, (storage, ranges) in plan.items():
        if storage.data_ptr() != base or any(offset + size > storage.nbytes() for offset, size in ranges):
            raise RuntimeError("KV backing storage changed during HBM recovery")
        buf = torch.empty(0, dtype=torch.uint8, device=storage.device)
        buf.set_(storage, 0, (storage.nbytes(),), (1,))
        slices.extend(buf.narrow(0, offset, size) for offset, size in ranges)
    for span in slices:
        span.zero_()
