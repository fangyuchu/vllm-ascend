# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import LoadConfig

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.sentinel import npu_worker_sentinel as sentinel_module
from vllm_ascend.worker.sentinel.eplb_redistribute import _get_ckpt_name_mapper


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="Core retires communicators asynchronously on main")
def test_shutdown_drains_inherited_device_cleanup(monkeypatch):
    monkeypatch.setattr(sentinel_module, "_sentinel", None)
    worker = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
    sentinel = sentinel_module.WorkerSentinel(worker, torch.device("cpu"))
    cleanup = Mock()
    future = sentinel._device_cleanup_executor.submit(cleanup)
    sentinel.shutdown()
    assert future.done()
    future.result()
    cleanup.assert_called_once_with()
    with pytest.raises(RuntimeError, match="shutdown"):
        sentinel._device_cleanup_executor.submit(cleanup)


@pytest.mark.parametrize(
    ("draft_num_logical", "draft_key", "error"),
    [
        (8, "model.layers.0.mlp.experts.gate_up_proj", "per-expert checkpoints"),
        (11, "model.layers.0.mlp.experts.0.gate_proj.weight", "redundant experts"),
        (8, "model.layers.0.mlp.experts.0.gate_proj.weight", None),
    ],
)
def test_scale_down_validates_draft_before_retry(tmp_path, monkeypatch, draft_num_logical, draft_key, error):
    main_path = tmp_path / "main"
    draft_path = tmp_path / "draft"
    main_path.mkdir()
    draft_path.mkdir()
    save_file({"model.layers.0.mlp.experts.0.gate_proj.weight": torch.ones(1)}, main_path / "model.safetensors")
    save_file({draft_key: torch.ones(1)}, draft_path / "model.safetensors")

    # EP world size 4 with one dead DP rank: every model must keep enough
    # redundancy to re-host its own logical experts on the surviving ranks.
    main_model = torch.nn.Module()
    main_model.moe_layers = []
    main_state = SimpleNamespace(
        model=main_model,
        physical_to_logical_map=torch.empty((2, 16), dtype=torch.long),
        logical_replica_count=torch.empty((2, 12), dtype=torch.long),
    )
    draft_model = torch.nn.Module()
    draft_model.moe_layers = [SimpleNamespace(moe_config=SimpleNamespace(ep_size=4))]
    # The drafter deliberately hosts a different number of experts than the
    # target; MC2 masks each model with its own elastic_info.
    draft_state = SimpleNamespace(
        model=draft_model,
        physical_to_logical_map=torch.empty((1, 12), dtype=torch.long),
        logical_replica_count=torch.empty((1, draft_num_logical), dtype=torch.long),
    )
    parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        eplb_config=SimpleNamespace(num_redundant_experts=4),
        fault_tolerance_config=SimpleNamespace(engine_recovery_timeout_sec=30),
    )
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            eplb_state=SimpleNamespace(model_states={"main": main_state, "draft": draft_state}),
            speculator=SimpleNamespace(model=draft_model),
        ),
        parallel_config=parallel_config,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(model=str(main_path), revision=None),
            load_config=LoadConfig(load_format="safetensors"),
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(model=str(draft_path), revision=None),
                draft_load_config=LoadConfig(load_format="safetensors"),
            ),
        ),
        execute_dummy_batch=Mock(),
    )
    monkeypatch.setattr(sentinel_module, "_sentinel", None)
    monkeypatch.setattr(sentinel_module, "is_950", lambda: False)
    monkeypatch.setattr(sentinel_module, "use_cann_megamoe", lambda config: False)
    # Exercise checkpoint layout and per-model expert capacity with EP size four.
    monkeypatch.setattr(sentinel_module, "validate_expert_reload_methods", Mock())
    monkeypatch.setattr(sentinel_module, "get_mixture_of_experts_model", lambda model: model)
    monkeypatch.setattr(sentinel_module, "get_ep_group", lambda: SimpleNamespace(world_size=4))
    monkeypatch.setattr(
        sentinel_module,
        "get_ep_all2all_manager",
        lambda: SimpleNamespace(has_mega_moe_buffer=False, has_elastic_info=lambda num_local_experts: True),
    )
    monkeypatch.setattr(
        sentinel_module,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_fused_mc2=False, get_mc2_comm_alg=lambda: ""),
    )
    monkeypatch.setattr(sentinel_module.torch_npu, "npu_moe_distribute_dispatch_v2", Mock(), raising=False)
    monkeypatch.setattr(sentinel_module.torch.npu, "synchronize", Mock())

    sentinel = sentinel_module.WorkerSentinel(worker, torch.device("cpu"))
    monkeypatch.setattr(sentinel, "_eplb_model_state", lambda: main_state)
    monkeypatch.setattr(sentinel, "_check_comm_method_supports_scale_down", Mock())
    monkeypatch.setattr(sentinel, "activate_cpu_group_timeouts", Mock())
    recover = Mock()
    monkeypatch.setattr(sentinel_module.GPUWorkerSentinel, "scale_down", recover)
    request = SimpleNamespace(params={"dead_dp_ranks": [0]})

    if error is None:
        sentinel.scale_down(request)
        recover.assert_called_once_with(request)
        worker.execute_dummy_batch.assert_called_once_with()
    else:
        with pytest.raises(ValueError, match=error):
            sentinel.scale_down(request)
        recover.assert_not_called()
        worker.execute_dummy_batch.assert_not_called()


def test_scale_down_rejects_drafter_without_elastic_info(monkeypatch):
    """MC2 needs a per-model elastic_info entry; a missing one fails before recovery."""
    sentinel = object.__new__(sentinel_module.WorkerSentinel)
    state = SimpleNamespace(
        model=SimpleNamespace(moe_layers=[]),
        physical_to_logical_map=torch.empty((2, 16), dtype=torch.long),
        logical_replica_count=torch.empty((2, 12), dtype=torch.long),
    )
    monkeypatch.setattr(sentinel_module, "get_ep_group", lambda: SimpleNamespace(world_size=4))
    monkeypatch.setattr(
        sentinel_module,
        "get_ep_all2all_manager",
        lambda: SimpleNamespace(has_elastic_info=lambda num_local_experts: False),
    )
    with pytest.raises(ValueError, match="elastic_info entry"):
        sentinel._validate_mc2_elastic_info_registered(state, None)


def test_dspark_draft_checkpoint_names_are_mapped_for_reload():
    """DSpark drafters map mtp.* keys in load_weights, not via hf_to_vllm_mapper."""

    class Drafter:
        def _remap_dspark_name(self, name):
            if not name.startswith("mtp.0."):
                return None
            rest = name[len("mtp.0.") :]
            return "model.layers.61." + rest.replace(".ffn.", ".mlp.").replace(".w1.", ".gate_proj.")

    mapper = _get_ckpt_name_mapper(Drafter())
    assert mapper("mtp.0.ffn.experts.3.w1.weight") == "model.layers.61.mlp.experts.3.gate_proj.weight"
    assert mapper("mtp.0.ffn.experts.3.w1.scale") == "model.layers.61.mlp.experts.3.gate_proj.weight_scale"
    # Keys that are not the drafter's own must survive untouched.
    assert mapper("model.layers.0.mlp.experts.0.gate_proj.weight") == "model.layers.0.mlp.experts.0.gate_proj.weight"
