# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Restore target-model execution after the repaired KV bytes have been cleared."""

from datetime import timedelta

import torch
from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform

from vllm_ascend.compilation.acl_graph import _acl_graph_wrappers
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager, HcclSleepWakeupManager
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.utils import is_moe_model
from vllm_ascend.worker.device_metadata import TargetDeviceMetadata


def _rebuild_mc2(timeout: timedelta) -> None:
    # Graphs on all participants must release the interrupted communicator
    # before it is replaced. The retry preflight excludes scaled-down groups.
    group = get_mc2_group()
    if not HcclSleepWakeupManager.prepare_moe_hccl_teardown():
        raise RuntimeError("Failed to retire MC2 runtime state during HBM recovery")
    torch.distributed.monitored_barrier(group=group.cpu_group, timeout=timeout)
    if not group.destroy_hccl() or not group.restore_hccl():
        raise RuntimeError("Failed to rebuild the MC2 communicator during HBM recovery")
    HcclSleepWakeupManager.refresh_moe_hccl_groups()
    HcclSleepWakeupManager.refresh_moe_hccl_runtime_state()
    torch.distributed.monitored_barrier(group=group.cpu_group, timeout=timeout)


@torch.inference_mode()
def recover_hbm_runtime(worker) -> None:
    runner = worker.model_runner
    config = worker.vllm_config
    if config.is_mm_encoder_only:
        raise RuntimeError("HBM recovery requires a target-model runner")
    state = runner.model_state
    if runner.speculator is not None or (state.supports_mm_inputs and state.encoder_runner.has_cudagraph()):
        raise RuntimeError("HBM recovery does not support draft or encoder graphs")

    manager = runner.cudagraph_manager
    with set_current_vllm_config(config):
        recapture = manager is not None and manager.needs_capture()
        if recapture:
            full_shapes = set(manager.graphs)
            manager.release_graphs()
            AclGraphSleepWakeupManager.clear_all_attention_workspaces()
            AclGraphSleepWakeupManager.reset_all_graph_params()
            manager.hidden_states = manager.intermediate_tensors = None
            manager.aux_hidden_states = []
            # The retired pool can still own graph outputs. Use a fresh pool
            # for the manager and both types of PIECEWISE wrapper.
            current_platform.reset_global_graph_pool()
            manager.pool = current_platform.get_global_graph_pool()
            for wrapper in (*_acl_graph_wrappers, *BreakableACLGraphWrapper._all_instances):
                wrapper.graph_pool = manager.pool

        if getattr(state, "device_metadata", None) is not None:
            # Capture binds the producer's stream and events; start from the
            # same state as normal KV initialization after dropping the graphs.
            state.device_metadata = TargetDeviceMetadata()
        if config.parallel_config.enable_expert_parallel and is_moe_model(config):
            _rebuild_mc2(timedelta(seconds=config.parallel_config.fault_tolerance_config.engine_recovery_timeout_sec))
        if recapture:
            runner.capture_model()
            if not full_shapes.issubset(manager.graphs):
                raise RuntimeError("HBM recovery failed to recapture all previous FULL graphs")
            runner._dummy_run(runner.decode_query_len, uniform_decode=True, skip_eplb=True, skip_gdn_state_update=True)
        torch.npu.synchronize()
