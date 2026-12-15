# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Worker-owned serving progress, shared with EngineCore without executor changes."""

from contextvars import ContextVar
from functools import partial, wraps
from multiprocessing.reduction import ForkingPickler

import torch
from vllm.distributed import get_dp_group
from vllm.v1.worker.dp_utils import should_skip_dp_coordination

_CURRENT_STATE: ContextVar[torch.Tensor | None] = ContextVar("ascend_dp_collective_state", default=None)


def needs_worker_progress(config) -> bool:
    parallel = config.parallel_config
    return bool(
        parallel.enable_elastic_ep
        and parallel.enable_fault_tolerance
        and parallel.pipeline_parallel_size == parallel.prefill_context_parallel_size == 1
    )


class WorkerDPCollectiveState:
    def __init__(self) -> None:
        self.tensor = torch.zeros(2, dtype=torch.int64).share_memory_()

    def share(self) -> bytes:
        # Normal RPC tensor serialization copies bytes. Preserve multiprocessing
        # storage handles inside an opaque payload instead.
        return bytes(ForkingPickler.dumps(self.tensor))


def open_worker_state(metadata: bytes) -> torch.Tensor:
    return ForkingPickler.loads(metadata)


def track_dp_collectives(execute_model):
    @wraps(execute_model)
    def wrapped(self, *args, **kwargs):
        state = getattr(self, "_elastic_ep_dp_state", None)
        if state is None or should_skip_dp_coordination():
            return execute_model(self, *args, **kwargs)
        # A commit replaces the DP group. Bind only once per serving group,
        # leaving TP, standby groups and the coordinator class untouched.
        group = get_dp_group()
        if not getattr(group, "_ascend_tracks_progress", False):
            group.cpu_all_reduce_ = partial(
                _tracked_cpu_all_reduce, group.cpu_all_reduce_, group.rank_in_group, group.world_size
            )
            group._ascend_tracks_progress = True
        token = _CURRENT_STATE.set(state.tensor)
        try:
            return execute_model(self, *args, **kwargs)
        finally:
            _CURRENT_STATE.reset(token)

    return wrapped


def _tracked_cpu_all_reduce(reduce, rank, size, tensor):
    state = _CURRENT_STATE.get()
    # Only sync_cudagraph_and_dp_padding publishes serving progress.
    if state is None or tensor.shape != (7, size) or tensor.dtype != torch.int32:
        return reduce(tensor)
    entered = int(state[0].item()) + 1
    state[0] = entered
    metadata = torch.cat((tensor, torch.zeros_like(tensor[:1])))
    metadata[-1, rank] = entered
    reduce(metadata)
    tensor.copy_(metadata[:-1])
    completed = int(metadata[-1].max().item())
    state[0] = completed
    state[1] = completed
    return tensor
