# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.worker.sentinel import graph_recovery


@pytest.mark.parametrize("complete", [True, False])
def test_recovery_checks_original_full_graphs_before_resuming(monkeypatch, complete):
    mgr = Mock(graphs={1: object(), 4: object()})
    mgr.release_graphs.side_effect = mgr.graphs.clear
    state = SimpleNamespace(supports_mm_inputs=False, device_metadata=None)
    runner = SimpleNamespace(
        cudagraph_manager=mgr,
        model_state=state,
        speculator=None,
        decode_query_len=1,
        capture_model=lambda: mgr.graphs.update({n: object() for n in ([1, 4] if complete else [1])}),
        _dummy_run=Mock(),
    )
    config = SimpleNamespace(is_mm_encoder_only=False, parallel_config=SimpleNamespace(enable_expert_parallel=False))
    worker = SimpleNamespace(model_runner=runner, vllm_config=config)
    monkeypatch.setattr(graph_recovery, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(graph_recovery, "AclGraphSleepWakeupManager", Mock())
    monkeypatch.setattr(graph_recovery, "current_platform", Mock())
    monkeypatch.setattr(graph_recovery.torch, "npu", Mock(), raising=False)
    if complete:
        graph_recovery.recover_hbm_runtime(worker)
        runner._dummy_run.assert_called_once()
        graph_recovery.torch.npu.synchronize.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="recapture"):
            graph_recovery.recover_hbm_runtime(worker)
        runner._dummy_run.assert_not_called()
