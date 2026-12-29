# Adapted from vLLM's elastic_execute.py with Ascend-specific changes:
# NPU/ACL graphs, quantized weight transfer, MC2 comm groups, PyHccl EPLB.

from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
from vllm.config import set_current_vllm_config
from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor
from vllm.distributed.elastic_ep.standby_state import (
    get_standby_ep_group,
    get_standby_eplb_group,
)
from vllm.distributed.parallel_state import _init_stateless_group
from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator
from vllm.distributed.utils import get_cached_tcp_store_client
from vllm.logger import logger
from vllm.utils import is_moe_layer
from vllm.v1.attention.backend import AttentionImplBase
from vllm.v1.engine import ReconfigureDistributedRequest

from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.distributed.elastic_ep.reconfigure import ElasticEPReconfigureAction
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState, AscendEplbState
from vllm_ascend.distributed.parallel_state import (
    GroupCoordinator,
    _replace_ascend_active_groups,
    get_mc2_group,
)
from vllm_ascend.distributed.stateless_coordinator import (
    register_stateless_coordinator_pgs,
    unregister_stateless_coordinator_pgs,
)
from vllm_ascend.ops.fused_moe.moe_comm_method import setup_moe_comm_method


_ELASTIC_EP_RUNTIME_TENSOR_NAMES = frozenset(
    {
        "ascend_mc2_mask",
        "ascend_pertoken_scale",
        "block_table_buffer",
        "lim_key_scale",
        "lim_query_scale",
        "metadata_buffer",
        "slot_mapping",
        "topk_indices_buffer",
        "valid_mask_buffer",
    }
)
_ELASTIC_EP_WEIGHT_ATTRIBUTE_MARKERS = (
    "bias",
    "dequant",
    "offset",
    "quant",
    "scale",
    "sink",
    "weight",
)
_ELASTIC_EP_WEIGHT_ATTRIBUTE_NAMES = frozenset(
    {
        "W_UK_T",
        "W_UV",
        "engram_rotation",
        "mlapo_W_UK_T",
        "sfa_qsfa_k_nope_clip_alpha",
    }
)
_ELASTIC_EP_ATTENTION_NESTED_WEIGHT_OBJECTS = frozenset({"indexer"})
_ELASTIC_EP_ATTENTION_WEIGHT_CONTAINERS = frozenset(
    {
        "_prolog_v3_weights",
        "_quant_flashmla_writer_scales",
    }
)


def _is_elastic_ep_weight_attribute(name: str) -> bool:
    leaf_name = name.rsplit(".", 1)[-1]
    if leaf_name in _ELASTIC_EP_RUNTIME_TENSOR_NAMES:
        return False
    return leaf_name in _ELASTIC_EP_WEIGHT_ATTRIBUTE_NAMES or any(
        marker in leaf_name.lower() for marker in _ELASTIC_EP_WEIGHT_ATTRIBUTE_MARKERS
    )


class AscendElasticEPScalingExecutor(ElasticEPScalingExecutor):
    def __init__(self, worker):
        super().__init__(worker)
        self._standby_mc2: StatelessGroupCoordinator | None = None

    def _transfer_non_expert_weights(
        self,
        model: nn.Module,
        is_sender: bool,
        peer_rank: int,
        dp_group: StatelessGroupCoordinator,
        expert_weights: Sequence[Iterable[torch.Tensor]],
    ) -> None:
        # Ascend HCCL P2P transfer: gathers params from state_dict and module
        # __dict__/AttentionImplBase (some weights aren't registered), negotiates
        # names over the TCP store, and sends non-contiguous params as flat copies.
        device_comm = dp_group.device_communicator
        tcp_store_group = dp_group.tcp_store_group
        if device_comm is None:
            raise ValueError("No device communicator found")

        expert_weights_set = set()
        for weight_group in expert_weights:
            for weight in weight_group:
                if isinstance(weight, torch.Tensor):
                    expert_weights_set.add(weight.data_ptr())
                else:
                    expert_weights_set.update(w.data_ptr() for w in weight)

        state_dict = model.state_dict()
        all_params = []
        all_params_ptrs = set()
        all_params_name = []

        for name, param in state_dict.items():
            if name.endswith("expert_map") or name.rsplit(".", 1)[-1] in _ELASTIC_EP_RUNTIME_TENSOR_NAMES:
                continue
            ptr = param.data_ptr()
            if ptr not in all_params_ptrs and ptr not in expert_weights_set:
                if param.device.type == "npu":
                    all_params.append(param.data)
                    all_params_ptrs.add(ptr)
                    all_params_name.append(name)

        def add_param(param, param_name):
            data_ptr = param.data_ptr()
            if data_ptr not in all_params_ptrs and data_ptr not in expert_weights_set:
                if param.device.type == "npu":
                    all_params.append(param)
                    all_params_ptrs.add(data_ptr)
                    all_params_name.append(param_name)

        def handle_weight_container(container, container_name):
            if isinstance(container, torch.Tensor):
                add_param(container, container_name)
            elif isinstance(container, dict):
                for key, value in container.items():
                    handle_weight_container(value, f"{container_name}.{key}")
            elif isinstance(container, (list, tuple)):
                for index, value in enumerate(container):
                    handle_weight_container(value, f"{container_name}.{index}")

        def handle_sub_module(submodule, submodule_name, *, attention_impl=False):
            for attr_name, attr_value in submodule.__dict__.items():
                attr_full_name = f"{submodule_name}.{attr_name}"
                if isinstance(attr_value, torch.Tensor):
                    if _is_elastic_ep_weight_attribute(attr_name):
                        add_param(attr_value, attr_full_name)
                if isinstance(attr_value, AttentionImplBase) or (
                    attention_impl
                    and attr_name in _ELASTIC_EP_ATTENTION_NESTED_WEIGHT_OBJECTS
                    and isinstance(attr_value, nn.Module)
                ):
                    handle_sub_module(attr_value, attr_full_name, attention_impl=True)
                elif attention_impl and attr_name in _ELASTIC_EP_ATTENTION_WEIGHT_CONTAINERS:
                    handle_weight_container(attr_value, attr_full_name)

        for module_name, module in model.named_modules():
            handle_sub_module(module, module_name)

        if is_sender:
            tcp_store_group.send_obj(all_params_name, dst=peer_rank)
            peer_rank_all_params_name = tcp_store_group.recv_obj(src=peer_rank)
        else:
            peer_rank_all_params_name = tcp_store_group.recv_obj(src=peer_rank)
            tcp_store_group.send_obj(all_params_name, dst=peer_rank)

        if len(all_params_name) == len(peer_rank_all_params_name):
            assert all_params_name == peer_rank_all_params_name, (
                "Elastic EP weight transfer: sender/receiver parameter lists differ"
            )
            common_names = all_params_name
        else:
            common_names = sorted(set(all_params_name) & set(peer_rank_all_params_name))
            assert common_names, "Elastic EP weight transfer: sender/receiver parameter lists have no names in common"

        name_to_param = dict(zip(all_params_name, all_params))
        all_params = [name_to_param[name] for name in common_names]

        assert len(all_params) > 0
        device_comm.transfer_tensors(all_params, peer_rank, is_sender)

    def _prepare_standby_groups(
        self,
        reconfig_request: ReconfigureDistributedRequest,
        use_all2all: bool,
    ) -> None:
        super()._prepare_standby_groups(reconfig_request, use_all2all)
        standby_eplb_group = get_standby_eplb_group()
        if standby_eplb_group is not None:
            register_stateless_coordinator_pgs(standby_eplb_group)
        standby_ep_group = get_standby_ep_group()
        assert standby_ep_group is not None
        coord_store = get_cached_tcp_store_client(
            reconfig_request.new_data_parallel_master_ip,
            reconfig_request.coord_store_port,
        )
        self._standby_mc2 = _init_stateless_group(
            [standby_ep_group.ranks],
            "mc2",
            reconfig_request.new_data_parallel_master_ip,
            standby_ep_group.backend,
            coord_store=coord_store,
        )

    def _release_cuda_graphs(self) -> None:
        if getattr(self.worker.model_runner, "ubatch_runner", None) is not None:
            raise RuntimeError("DBO is not yet supported in elastic EP")

        super()._release_cuda_graphs()
        ACLGraphWrapper.clear_all_graphs()

    def _destroy_retired_groups(self, groups: tuple[GroupCoordinator | None, ...]) -> None:
        # Drop retired stateless groups from torch's _world before their PGs
        # are destroyed; unregistration must never skip the actual destroy.
        try:
            for group in groups:
                if isinstance(group, StatelessGroupCoordinator):
                    unregister_stateless_coordinator_pgs(group)
        finally:
            super()._destroy_retired_groups(groups)

    def switch_and_remove(self) -> None:
        # HIXL registrations pin the old expert weights. Release them while the
        # old process groups are still alive and before upstream frees them.
        self._close_hixl_session()
        super().switch_and_remove()
        retired_mc2 = _replace_ascend_active_groups(mc2=None)
        if retired_mc2 is not None:
            retired_mc2.destroy()

    def switch_and_prepare(self) -> tuple[GroupCoordinator | None, ...]:
        # The old weights and their HIXL registrations must be released before
        # upstream replaces the model tensors, but while the old groups exist.
        self._close_hixl_session()
        retired_groups = super().switch_and_prepare()
        # Swap in the MC2 standby group; dp_size/dp_rank are read-only V2
        # properties, so no manual refresh is needed here.
        standby_mc2 = self._standby_mc2
        self._standby_mc2 = None
        retired_mc2 = _replace_ascend_active_groups(mc2=standby_mc2)
        moe_modules = [module for module in self.worker.model_runner.model.modules() if is_moe_layer(module)]
        with set_current_vllm_config(self.worker.vllm_config):
            for module in moe_modules:
                module.moe_config.tp_group = get_tp_group()
                module.moe_config.dp_group = get_dp_group()
                module.moe_config.ep_group = get_ep_group()
                module.moe_config.mc2_group = get_mc2_group()
                layer_state = module.eplb_state
                if isinstance(layer_state, AscendEplbLayerState):
                    layer_state.set_local_expert_count(module.moe_config.num_local_experts)
                setup_moe_comm_method(module.moe_config)
        eplb_state = self.worker.model_runner.eplb_state
        if isinstance(eplb_state, AscendEplbState):
            eplb_state.activate_hixl_session(self.worker.model_runner.model_config)
        if retired_mc2 is not None:
            # Hand off to the executor's async cleanup thread.
            return (*retired_groups, retired_mc2)
        return retired_groups

    def _close_hixl_session(self) -> None:
        """Deregister HIXL segments before EEP frees or replaces model weights.

        HIXL register_mem pins the NPU segments, so releasing them while
        registered fails; deregister right after their last use.
        """
        eplb_state = self.worker.model_runner.eplb_state
        if isinstance(eplb_state, AscendEplbState):
            eplb_state.close_hixl_session()

    def _perform_eplb_reshuffle(
        self,
        rank_mapping: dict[int, int] | None = None,
        async_op: bool = False,
    ) -> None:
        """Run an EEP topology placement instead of a load-driven policy pass."""
        if get_ep_group().rank == 0:
            logger.info("[Elastic EP] Starting expert resharding...")

        eplb_state = self.worker.model_runner.eplb_state
        assert eplb_state is not None
        action = (
            ElasticEPReconfigureAction.SCALE_DOWN if rank_mapping is not None else ElasticEPReconfigureAction.SCALE_UP
        )

        is_async_enabled = eplb_state.is_async
        run_async = async_op and is_async_enabled
        eplb_state.is_async = run_async
        eplb_state.rearrange_for_elastic_ep(action=action, rank_mapping=rank_mapping)
        if not run_async:
            torch.accelerator.synchronize()

        eplb_state.expert_rearrangement_step = 0
        eplb_state.is_async = is_async_enabled
        eplb_state.start_async_loop()
        if get_ep_group().rank == 0:
            logger.info(
                "[Elastic EP] Expert resharding %s",
                "scheduled" if run_async else "completed",
            )

    def receive_expert_mapping(self) -> torch.Tensor:
        mapping = super().receive_expert_mapping()
        moe_modules = [module for module in self.worker.get_model().modules() if is_moe_layer(module)]
        with set_current_vllm_config(self.worker.vllm_config):
            for module in moe_modules:
                setup_moe_comm_method(module.moe_config)
        return mapping

    def _warm_target_groups(self, dp_group, ep_group) -> None:
        # No-op: the dp/ep device_group carries no HCCL traffic on Ascend.
        return

    def warmup_new_worker(self) -> None:
        # Ascend skips the upstream kernel warmup.
        pass
