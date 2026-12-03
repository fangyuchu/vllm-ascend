# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest

from vllm_ascend.core.uce_recovery import AscendEngineCoreSentinel


@pytest.fixture
def engine():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(1)
    pool.cache_full_blocks(SimpleNamespace(block_hashes=[b"warm"]), blocks, 0, 1, 16, 0)
    pool.free_blocks(blocks)
    assert pool.get_cached_block(b"warm", [0]) == blocks
    scheduler = SimpleNamespace(reset_prefix_cache=Mock(wraps=pool.reset_prefix_cache))
    core = SimpleNamespace(
        engine_index=0,
        model_executor=SimpleNamespace(collective_rpc=Mock()),
        scheduler=scheduler,
        batch_queue=None,
        dp_group=object(),
    )
    config = SimpleNamespace(
        data_parallel_size=1, fault_tolerance_config=SimpleNamespace(engine_recovery_timeout_sec=5)
    )
    return AscendEngineCoreSentinel(core, config), pool


@pytest.mark.parametrize("instruction", ["retry", "scale_down"])
def test_ordinary_fault_preserves_cached_prefix(engine, instruction):
    sentinel, pool = engine
    request = FaultToleranceRequest(instruction, params={"dead_dp_ranks": [1] if instruction == "scale_down" else []})
    rpc = sentinel.engine.model_executor.collective_rpc
    rpc.side_effect = [[(False, False)], None]
    sentinel._recover_and_vote(request, terminal=instruction == "scale_down")
    assert [c.args[0] for c in rpc.call_args_list] == ["prepare_hbm_retry", "handle_ft_command"]
    assert request.params["ascend_kv_uce"] is False
    assert pool.get_cached_block(b"warm", [0])
    sentinel.engine.scheduler.reset_prefix_cache.assert_not_called()


def test_outstanding_kv_reference_blocks_repair_until_released(engine):
    sentinel, pool = engine
    held = pool.get_new_blocks(1)
    request = FaultToleranceRequest("retry", params={"dead_dp_ranks": [], "abort": True})
    rpc = sentinel.engine.model_executor.collective_rpc
    rpc.side_effect = [[(True, True)], [(True, True)], None]
    with pytest.raises(RuntimeError, match="preflight failed"):
        sentinel._recover_and_vote(request, terminal=False)
    assert pool.get_cached_block(b"warm", [0])
    assert [call.args[0] for call in rpc.call_args_list] == ["prepare_hbm_retry"]

    pool.free_blocks(held)
    sentinel._recover_and_vote(request, terminal=False)
    assert pool.get_cached_block(b"warm", [0]) is None
    assert rpc.call_args.args[0] == "handle_ft_command"


@pytest.mark.parametrize("remote_failed", [False, True])
def test_remote_dp_uce_votes_before_any_worker_restart(engine, monkeypatch, remote_failed):
    sentinel, pool = engine
    sentinel._initial_dp_size = 2
    monkeypatch.setattr(EngineCoreSentinel, "_reinit_groups", Mock())
    rpc = sentinel.engine.model_executor.collective_rpc
    rpc.side_effect = [[(False, True)], None]
    request = FaultToleranceRequest("retry", params={"abort": True, "dead_dp_ranks": []})

    def all_reduce(status, op, group):
        assert group is sentinel.engine.dp_group
        if op == dist.ReduceOp.MAX:
            assert status.tolist() == [0, 0, 0]
            status.copy_(torch.tensor([1, 0, int(remote_failed)]))
        else:
            assert op == dist.ReduceOp.MIN
            assert status.item() == int(not remote_failed)

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    if remote_failed:
        with pytest.raises(RuntimeError, match="preflight failed"):
            sentinel._recover_and_vote(request, terminal=False)
        assert [c.args[0] for c in rpc.call_args_list] == ["prepare_hbm_retry"]
    else:
        sentinel._recover_and_vote(request, terminal=False)
        assert request.params["ascend_kv_uce"] is True
        assert rpc.call_args.args[0] == "handle_ft_command"
    assert pool.get_cached_block(b"warm", [0])
    sentinel.engine.scheduler.reset_prefix_cache.assert_not_called()


@pytest.mark.parametrize("repair_fails", [False, True])
def test_corrected_retry_reuses_report_and_invalidates_prefix_before_device_restart(engine, monkeypatch, repair_fails):
    from vllm_ascend.worker.sentinel import graph_recovery, npu_worker_sentinel

    sentinel, pool = engine
    cache = torch.full((16,), 7, dtype=torch.uint8)
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(kv_caches=[cache]),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, fault_tolerance_config=sentinel.parallel_config.fault_tolerance_config
        ),
        vllm_config=SimpleNamespace(kv_transfer_config=None, ec_transfer_config=None),
    )
    monkeypatch.setattr(npu_worker_sentinel, "_sentinel", None)
    worker_sentinel = npu_worker_sentinel.WorkerSentinel(worker, cache.device)
    npu = Mock()
    npu.stop_device.return_value = 0
    npu.check_uce_in_memory.return_value = 3
    npu._get_uce_addr.return_value = [{"ptr": cache.data_ptr() + 4, "size": 3}]
    monkeypatch.setattr(npu_worker_sentinel.torch_npu, "npu", npu)
    monkeypatch.setattr(npu_worker_sentinel.torch_npu, "distributed", Mock(), raising=False)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(npu_worker_sentinel.NPUPlatform, "set_device", Mock())
    monkeypatch.setattr(npu_worker_sentinel.GPUWorkerSentinel, "retry", Mock())
    graph = Mock(side_effect=RuntimeError("graph failed") if repair_fails else None)
    monkeypatch.setattr(graph_recovery, "recover_hbm_runtime", graph)

    def restart(device_index):
        assert pool.get_cached_block(b"warm", [0]) is None
        assert torch.all(cache == 7)
        # Hardware consumes the original address report on the first restart.
        npu.check_uce_in_memory.return_value = 0

    npu.restart_device.side_effect = restart

    def rpc(method, *, args=(), timeout=None):
        if method == "prepare_hbm_retry":
            return [worker_sentinel.prepare_hbm_retry()]
        assert method == "handle_ft_command"
        return [worker_sentinel.retry(args[0])]

    sentinel.engine.model_executor.collective_rpc.side_effect = rpc
    request = FaultToleranceRequest("retry", params={"dead_dp_ranks": [], "abort": False})
    with pytest.raises(RuntimeError, match="abort=true"):
        sentinel._recover_and_vote(request, terminal=False)
    npu.restart_device.assert_not_called()
    assert pool.get_cached_block(b"warm", [0])

    request = FaultToleranceRequest("retry", params={"dead_dp_ranks": [], "abort": True})
    if repair_fails:
        with pytest.raises(RuntimeError, match="graph failed"):
            sentinel._recover_and_vote(request, terminal=False)
        with pytest.raises(RuntimeError, match="preflight failed") as exc:
            sentinel._recover_and_vote(request, terminal=False)
        assert "requires an engine restart" in str(exc.value.__cause__)
    else:
        sentinel._recover_and_vote(request, terminal=False)
        assert not worker_sentinel.worker_faulted
    expected = torch.full_like(cache, 7)
    expected[4:7] = 0
    assert torch.equal(cache, expected)
    npu.stop_device.assert_called_once()
    npu._get_uce_addr.assert_called_once()
    npu.restart_device.assert_called_once()
    graph.assert_called_once_with(worker)
