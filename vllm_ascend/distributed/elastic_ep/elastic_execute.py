# Adapted from vLLM's elastic_execute.py with Ascend-specific changes:
# NPU/ACL graphs, quantized weight transfer, MC2 comm groups, PyHccl EPLB.

from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
from torch.distributed import P2POp
from vllm.config import set_current_vllm_config
from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor
from vllm.distributed.elastic_ep.standby_state import get_standby_ep_group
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
from vllm_ascend.ops.fused_moe.moe_comm_method import setup_moe_comm_method
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod


def setup_moe_comm_and_quant_method(module: nn.Module) -> None:
    if isinstance(
        quant_method := getattr(module.routed_experts.quant_method, "quant_method", None),
        AscendW8A8DynamicFusedMoEMethod,
    ):
        try:
            device_group = get_mc2_group().device_group
            local_rank = get_mc2_group().rank_in_group
            backend = device_group._get_backend(torch.device("npu"))
            quant_method.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
        except AttributeError:
            quant_method.moe_all_to_all_group_name = ""
    setup_moe_comm_method(module.moe_config)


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
            if name.endswith("expert_map"):
                continue
            ptr = param.data_ptr()
            if ptr not in all_params_ptrs and ptr not in expert_weights_set:
                if param.device.type == "npu":
                    all_params.append(param.data)
                    all_params_ptrs.add(ptr)
                    all_params_name.append(name)

        def handle_sub_module(submodule, submodule_name):
            for attr_name, attr_value in submodule.__dict__.items():
                if isinstance(attr_value, torch.Tensor):
                    data_ptr = attr_value.data_ptr()
                    if data_ptr not in all_params_ptrs and data_ptr not in expert_weights_set:
                        if attr_value.device.type == "npu":
                            all_params.append(attr_value)
                            all_params_ptrs.add(data_ptr)
                            all_params_name.append(submodule_name + "." + attr_name)
                if isinstance(attr_value, AttentionImplBase):
                    handle_sub_module(attr_value, submodule_name + "." + attr_name)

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
        p2p_ops = []
        for param in all_params:
            transfer_param = param.contiguous()
            op = object.__new__(P2POp)
            op.op = torch.distributed.isend if is_sender else torch.distributed.irecv
            op.tensor = transfer_param
            op.group_peer = peer_rank
            p2p_ops.append(op)
            if transfer_param is not param:
                device_comm.batch_isend_irecv(p2p_ops)
                p2p_ops.clear()
                if not is_sender:
                    param.copy_(transfer_param)
        if p2p_ops:
            device_comm.batch_isend_irecv(p2p_ops)

    def _prepare_standby_groups(
        self,
        reconfig_request: ReconfigureDistributedRequest,
        use_all2all: bool,
    ) -> None:
        super()._prepare_standby_groups(reconfig_request, use_all2all)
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

    def switch_and_remove(self) -> None:
        super().switch_and_remove()
        retired_mc2 = _replace_ascend_active_groups(mc2=None)
        if retired_mc2 is not None:
            retired_mc2.destroy()

    def switch_and_prepare(self) -> tuple[GroupCoordinator | None, ...]:
        retired_groups = super().switch_and_prepare()
        # Swap in the MC2 standby group; dp_size/dp_rank are read-only V2
        # properties, so no manual refresh is needed here.
        standby_mc2 = self._standby_mc2
        self._standby_mc2 = None
        retired_mc2 = _replace_ascend_active_groups(mc2=standby_mc2)
        moe_modules = [module for module in self.worker.model_runner.model.modules() if is_moe_layer(module)]
        for module in moe_modules:
            module.moe_config.tp_group = get_tp_group()
            module.moe_config.dp_group = get_dp_group()
            module.moe_config.ep_group = get_ep_group()
            module.moe_config.mc2_group = get_mc2_group()
            layer_state = module.eplb_state
            if isinstance(layer_state, AscendEplbLayerState):
                layer_state.set_local_expert_count(module.moe_config.num_local_experts)
        self._setup_moe_comm_and_quant_method()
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

    def broadcast_expert_mapping(self) -> None:
        super().broadcast_expert_mapping()
        self._close_hixl_session()

    def commit_scale_up(self, is_existing_worker: bool) -> None:
        if not is_existing_worker:
            self._close_hixl_session()
        super().commit_scale_up(is_existing_worker)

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

    def commit_scale_down(self, new_dp_size: int, removing: bool) -> None:
        self.perform_scale_down_eplb_reshuffle(new_dp_size)
        # EPLB transfers are complete; release the HIXL-pinned segments before
        # the topology switch frees or replaces their backing weights.
        self._close_hixl_session()
        if removing:
            self.switch_and_remove()
        else:
            retired_groups = self.switch_and_prepare()
            self.warm_and_capture()
            self._start_group_cleanup(retired_groups)

    def receive_expert_mapping(self) -> torch.Tensor:
        mapping = super().receive_expert_mapping()
        self._setup_moe_comm_and_quant_method()
        return mapping

    def _warm_target_groups(self, dp_group, ep_group) -> None:
        # No-op: the dp/ep device_group carries no HCCL traffic on Ascend.
        return

    def warmup_new_worker(self) -> None:
        # Ascend skips the upstream kernel warmup.
        pass

    def _setup_moe_comm_and_quant_method(self) -> None:
        moe_modules = [module for module in self.worker.get_model().modules() if is_moe_layer(module)]
        for module in moe_modules:
            with set_current_vllm_config(self.worker.vllm_config):
                setup_moe_comm_and_quant_method(module)
