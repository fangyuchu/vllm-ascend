# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.elastic_ep.external_elastic_ep import ExternalElasticEPScaleCoordinator
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import sync_cudagraph_and_dp_padding

from vllm_ascend.distributed.elastic_ep import SUPPORTS_FAULT_SCALE_UP, capture_enabled_key
from vllm_ascend.distributed.elastic_ep.dp_collective import (
    WorkerDPCollectiveState,
    needs_worker_progress,
    open_worker_state,
    track_dp_collectives,
)
from vllm_ascend.distributed.elastic_ep.prepare_drain import AscendPrepareDrain


@pytest.mark.asyncio
@pytest.mark.skipif(not SUPPORTS_FAULT_SCALE_UP, reason="Requires the vLLM fault scale-up protocol")
async def test_ascend_fault_restore_requires_full_refill(monkeypatch):
    from vllm_ascend.patch.platform import patch_elastic_ep  # noqa: F401

    parallel = SimpleNamespace(
        all2all_backend="flashinfer_all2allv",
        data_parallel_external_lb=True,
        data_parallel_size=4,
        data_parallel_rank=1,
        elastic_ep_max_dp_size=4,
        enable_elastic_ep=True,
        enable_fault_tolerance=True,
    )
    client = SimpleNamespace(live_dp_ranks=[1, 3], vllm_config=SimpleNamespace(parallel_config=parallel))
    coordinator = ExternalElasticEPScaleCoordinator(client)

    def check_capacity(old_size, target_size):
        assert parallel.all2all_backend == "flashinfer_all2allv"
        assert (old_size, target_size) == (4, 4)
        raise RuntimeError("Reached expert capacity check")

    monkeypatch.setattr(coordinator, "_calculate_num_redundant_experts", check_capacity)
    with pytest.raises(RuntimeError, match="Reached expert capacity check"):
        await coordinator.prepare(4)
    with pytest.raises(ValueError, match="Restore at least 4 DP ranks"):
        await coordinator.prepare(3)


@pytest.mark.parametrize("phase", ["restore", "fallback", "missing", "scale-down", "unprepared", "internal"])
@pytest.mark.skipif(not SUPPORTS_FAULT_SCALE_UP, reason="Requires the vLLM fault scale-up protocol")
def test_commit_keeps_requests_only_for_prepared_mega_restore(monkeypatch, phase):
    from vllm.distributed.elastic_ep.external_elastic_ep import _PreparedExternalElasticEPScale
    from vllm.v1.engine import ReconfigureDistributedRequest, ReconfigureRankType

    from vllm_ascend.patch.platform import patch_elastic_ep

    store = torch.distributed.HashStore()
    store.set(capture_enabled_key("previous"), b"1")
    if phase != "missing":
        store.set(capture_enabled_key("current"), b"0" if phase == "fallback" else b"1")
    scale_down = phase == "scale-down"
    bootstrap = ReconfigureDistributedRequest(
        new_data_parallel_size=3 if scale_down else 4,
        new_data_parallel_rank=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_rank_local=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_master_ip="127.0.0.1",
        new_data_parallel_master_port=29500,
        new_data_parallel_master_port_list=[],
        coord_store_port=29501,
        operation_id="current",
        existing_dp_ranks=[0, 1, 2, 3] if scale_down else [1, 2, 3],
    )
    prepared = _PreparedExternalElasticEPScale(
        control_store=store,
        reconfig_store=store,
        epoch="current",
        bootstrap=bootstrap,
        dp_rank=1,
        num_redundant_experts=128,
        handshake_server=None,
    )
    coordinator = SimpleNamespace(prepared_scale=None if phase == "unprepared" else prepared)
    client = SimpleNamespace(external_eep_coordinator=None if phase == "internal" else coordinator)
    original = MagicMock(return_value="wait")
    monkeypatch.setattr(patch_elastic_ep, "_original_eep_commit_pause_mode", original)
    assert patch_elastic_ep._eep_commit_pause_mode(client) == ("keep" if phase == "restore" else "wait")
    assert original.call_count == int(phase != "restore")


@pytest.mark.parametrize(
    "ready,counts,running,ft_paused",
    [
        (None, [0, 0, 2], True, False),
        (True, [0, 0, 3], True, False),
        (False, [0, 1, 0], True, False),
        (False, [0, 3, 0], False, False),
        (False, [1, 0, 0], True, False),
        (None, [0, 0, 0], True, False),  # FT survivors normally keep stepping.
        (None, [1, 0, 0], True, True),  # A peer still has requests after pause consensus.
        (None, [0, 0, 0], False, True),  # Paused FT survivors stop when requests drain.
    ],
)
def test_prepare_consensus_and_ft_pause_use_normal_dp_sync(monkeypatch, ready, counts, running, ft_paused):
    from vllm_ascend.patch.platform import patch_elastic_ep

    controller = None if ready is None else SimpleNamespace(draining=False, is_ready=lambda: ready, begin=MagicMock())
    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_elastic_ep=True, cpu_distributed_timeout=None)
        ),
        eep_scaling_state=SimpleNamespace(prepare_controller=controller),
        step_counter=0,
        dp_sync_interval=16,
        dp_group=SimpleNamespace(size=lambda: 3),
        pending_pause=counts[1] > 0,
        ignore_start_dp_wave=bool(ft_paused),
        enable_fault_tolerance=True,
        ft_sentinel=SimpleNamespace(coordinator_disabled=True),
    )

    def reduce(tensor, group, timeout=None):
        assert tensor.tolist() == [0, int(engine.pending_pause), int(bool(ready))]
        assert group is engine.dp_group
        tensor.copy_(torch.tensor(counts))

    monkeypatch.setattr(patch_elastic_ep, "cpu_all_reduce_", reduce)
    assert patch_elastic_ep.AscendElasticDPEngineCoreProc._has_global_unfinished_reqs(engine, False) is running
    assert engine.ignore_start_dp_wave is (bool(ft_paused) or counts[1] == 3)
    if controller is not None:
        assert controller.begin.call_count == int(counts[2] == 3)


def test_prepare_waits_for_worker_startup_without_rechecking_a_busy_store(monkeypatch):
    state = SimpleNamespace(
        _ensure_new_dp_group=MagicMock(return_value=False),
        _prepare_workers=MagicMock(side_effect=[False, True]),
        _prepare_future=None,
        _collective_rpc=MagicMock(return_value=[False]),
        reconfig_request=SimpleNamespace(operation_id="restore", existing_dp_ranks=[1, 2, 3]),
        old_dp_group=SimpleNamespace(size=lambda: 3),
        new_parallel_config=SimpleNamespace(
            data_parallel_size=4,
            world_size=2,
            data_parallel_master_ip="127.0.0.1",
            _coord_store_port=1234,
        ),
    )
    store = MagicMock()
    store.check.return_value = False
    monkeypatch.setattr(
        "vllm_ascend.distributed.elastic_ep.prepare_drain.get_cached_tcp_store_client", lambda *args: store
    )
    drain = AscendPrepareDrain(state)
    assert not state._prepare_workers()
    store.check.assert_not_called()
    state._ensure_new_dp_group.return_value = True
    assert not state._prepare_workers()
    drain._prepare_workers.assert_not_called()
    store.check.assert_called_once()
    assert store.check.call_args.args[0] == [
        "eep_new_worker_dist_init_ready/1234/0",
        "eep_new_worker_dist_init_ready/1234/1",
    ]
    store.check.return_value = True
    assert not state._prepare_workers()
    state._collective_rpc.assert_not_called()
    state._prepare_future = Future()
    store.check.side_effect = AssertionError("background wait owns the connection")
    assert state._prepare_workers()
    assert drain._prepare_workers.call_count == 2
    state._collective_rpc.assert_called_once()


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_local_capture_skips_dp_sync_but_preserves_required_tp_barrier(rank, tp_size):
    descriptor = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=8, num_reqs=2)
    manager = MagicMock()
    manager.dispatch.return_value = descriptor
    progress = WorkerDPCollectiveState()
    progress.tensor.fill_(17)
    runner = SimpleNamespace(_elastic_ep_dp_state=progress)
    run = track_dp_collectives(lambda self, **kwargs: sync_cudagraph_and_dp_padding(**kwargs))
    tp_group = object()
    with (
        skip_dp_coordination(),
        patch(
            "vllm.v1.worker.gpu.dp_utils.get_dp_group",
            return_value=SimpleNamespace(cpu_group=object(), dead_dp_ranks=set()),
        ),
        patch(
            "vllm.v1.worker.gpu.dp_utils.get_tp_group",
            return_value=SimpleNamespace(cpu_group=tp_group),
        ),
        patch("vllm.v1.worker.gpu.dp_utils.dist.barrier") as tp_barrier,
        patch(
            "vllm.v1.worker.gpu.dp_utils.dist.all_reduce",
            side_effect=AssertionError("DP all-reduce called"),
        ),
    ):
        _, sync = run(
            runner,
            cudagraph_manager=manager,
            desired_batch_desc=descriptor,
            num_tokens=7,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=4,
            dp_rank=rank,
            parallel_config=SimpleNamespace(enable_fault_tolerance=True, tensor_parallel_size=tp_size),
        )
        assert sync.num_tokens_across_dp.tolist() == [8, 8, 8, 8]
        assert progress.tensor.tolist() == [17, 17]
        assert tp_barrier.call_args_list == ([call(group=tp_group)] if tp_size > 1 else [])


def test_worker_progress_storage_is_shared_without_executor_tensor_serialization():
    import pickle

    owner = WorkerDPCollectiveState()
    observer = open_worker_state(pickle.loads(pickle.dumps(owner.share())))
    owner.tensor[0] = 7
    assert observer.tolist() == [7, 0]
    owner.tensor[1] = 7
    assert observer.tolist() == [7, 7]


@pytest.mark.parametrize("tp_size", [1, 2])
def test_fast_restore_tracks_each_tp_worker(tp_size):
    parallel = SimpleNamespace(
        enable_elastic_ep=True,
        enable_fault_tolerance=True,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    assert needs_worker_progress(SimpleNamespace(parallel_config=parallel, use_v2_model_runner=True))


def test_serving_collective_aligns_joiner_epoch_and_preserves_failed_progress(monkeypatch):
    from vllm_ascend.distributed.elastic_ep import dp_collective

    progress = WorkerDPCollectiveState()
    runner = SimpleNamespace(_elastic_ep_dp_state=progress)
    group = object.__new__(GroupCoordinator)
    group.rank_in_group = 0
    group.world_size = 2
    group.cpu_group = object()
    group.cpu_timeout = None
    monkeypatch.setattr(dp_collective, "get_dp_group", lambda: group)

    def reduce(tensor, *args):
        assert tensor.shape == (8, 2)
        assert progress.tensor.tolist() == [1, 0]
        tensor[-1, 1] = 50

    monkeypatch.setattr("vllm.distributed.parallel_state.cpu_all_reduce_", reduce)

    @track_dp_collectives
    def run(self):
        tensor = torch.zeros((7, 2), dtype=torch.int32)
        group.cpu_all_reduce_(tensor)
        return tensor

    assert run(runner).shape == (7, 2)
    assert progress.tensor.tolist() == [50, 50]
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.cpu_all_reduce_", MagicMock(side_effect=RuntimeError("collective failed"))
    )
    with pytest.raises(RuntimeError, match="collective failed"):
        run(runner)
    assert progress.tensor.tolist() == [51, 50]


@pytest.fixture
def drain_state(monkeypatch):
    from vllm.distributed.elastic_ep.elastic_state import ScaleUpExistingEngineState

    with ThreadPoolExecutor(max_workers=1) as pool:
        progress = torch.tensor([5, 5], dtype=torch.int64)
        engine = SimpleNamespace(
            batch_queue=deque(),
            deferred_step=None,
            _ascend_dp_collective_states=[progress],
            model_executor=SimpleNamespace(is_sleeping=False, execute_dummy_batch=MagicMock()),
            engines_running=False,
            step_counter=16,
        )
        state = SimpleNamespace(
            engine_core=engine,
            scale_type="scale_up",
            worker_type="existing",
            state=ScaleUpExistingEngineState.PREPARE,
            _prepare_workers=MagicMock(return_value=True),
            _ensure_new_dp_group=MagicMock(return_value=True),
            _prepare_future=None,
            _prepare_executor=pool,
            reconfig_request=SimpleNamespace(operation_id="restore"),
            old_dp_group=SimpleNamespace(size=lambda: 2),
            _collective_rpc=MagicMock(return_value=[True]),
        )
        drain = AscendPrepareDrain(state)
        monkeypatch.setattr(drain, "_new_workers_dist_init_ready", lambda: True)
        assert not state._prepare_workers()
        state._collective_rpc.reset_mock()
        yield drain, state, progress


def test_pending_result_wait_keeps_engine_available_for_boundary_exchange(drain_state, monkeypatch):
    from vllm_ascend.patch.platform import patch_elastic_ep

    drain, state, _ = drain_state
    engine = state.engine_core
    engine.eep_scaling_state = SimpleNamespace(prepare_controller=drain)
    engine._untimed_iteration_details = MagicMock(return_value=None)
    engine.log_error_detail = lambda output: nullcontext()
    engine._process_aborts_queue = MagicMock()
    engine._attach_iteration_details = MagicMock()
    engine._attach_weight_version = MagicMock()
    engine.scheduler = MagicMock()
    pending = Future()
    scheduled = object()
    engine.batch_queue.append((pending, scheduled, Future()))
    exchanges = []

    def reduce(local, op, group):
        assert op == torch.distributed.ReduceOp.MAX and group is state.old_dp_group
        exchanges.append(local.tolist())

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert not drain.progress()  # Wait for old-rank consensus before draining.
    drain.begin()
    try:
        assert patch_elastic_ep.AscendElasticDPEngineCoreProc.step_with_batch_queue(engine) == (None, False)
        assert len(engine.batch_queue) == 1
        assert not state._prepare_workers()  # Keep exchanging while result() waits.
        assert exchanges == [[5, -5, 1]]
        state._collective_rpc.assert_not_called()
    finally:
        pending.set_result({})
        drain._result_future.result(timeout=2)
    assert patch_elastic_ep.AscendElasticDPEngineCoreProc.step_with_batch_queue(engine) == (
        engine.scheduler.update_from_output.return_value,
        False,
    )
    engine._attach_weight_version.assert_called_once_with(engine.scheduler.update_from_output.return_value)
    engine.scheduler.schedule.assert_not_called()
    engine.scheduler.update_from_output.assert_called_once_with(scheduled, {})
    engine._untimed_iteration_details.assert_called_once_with(scheduled)
    assert not engine.batch_queue
    assert state._prepare_workers()
    state._collective_rpc.assert_called_once()
    assert not drain.draining and state.engine_core.engines_running
    assert state.engine_core.step_counter == 0


@pytest.mark.skipif(not SUPPORTS_FAULT_SCALE_UP, reason="Requires the vLLM fault scale-up protocol")
def test_catch_up_dummy_wait_does_not_block_or_submit_twice(drain_state, monkeypatch):
    from vllm_ascend.patch.platform import patch_elastic_ep

    drain, state, progress = drain_state
    state.engine_core.eep_scaling_state = SimpleNamespace(prepare_controller=drain)
    release = Event()
    state.engine_core.model_executor.execute_dummy_batch = MagicMock(side_effect=lambda: release.wait(2))
    local_states = []

    def reduce(local, op, group):
        assert op == torch.distributed.ReduceOp.MAX and group is state.old_dp_group
        local_states.append(local.tolist())
        torch.maximum(local, torch.tensor([6, -6, 0]), out=local)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    drain.begin()
    assert not drain.progress()
    patch_elastic_ep.AscendElasticDPEngineCoreProc.execute_dummy_batch(state.engine_core)
    submitted = drain._dummy_future
    try:
        assert not drain.progress()
        patch_elastic_ep.AscendElasticDPEngineCoreProc.execute_dummy_batch(state.engine_core)
        assert drain._dummy_future is submitted
        assert local_states[-1] == [5, -5, 1]
        state._collective_rpc.assert_not_called()
    finally:
        release.set()
        submitted.result(timeout=2)
    progress.fill_(6)
    assert drain.progress()
    state.engine_core.model_executor.execute_dummy_batch.assert_called_once()
    state._collective_rpc.assert_called_once()


def test_drain_waits_for_every_tp_worker_before_context_update(drain_state, monkeypatch):
    drain, state, progress = drain_state
    sibling = torch.tensor([6, 5], dtype=torch.int64)
    state.engine_core._ascend_dp_collective_states.append(sibling)

    def reduce(local, op, group):
        assert op == torch.distributed.ReduceOp.MAX and group is state.old_dp_group
        torch.maximum(local, torch.tensor([6, -6, 0]), out=local)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    drain.begin()
    assert not drain.progress()
    assert not drain._catch_up
    state._collective_rpc.assert_not_called()
    progress.fill_(6)
    sibling.fill_(6)
    assert drain.progress()
    state._collective_rpc.assert_called_once()
