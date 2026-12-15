# Adapted from vLLM's elastic_execute.py with Ascend-specific changes:
# NPU/ACL graphs, quantized weight transfer, MC2 groups, and torch-gloo EPLB.

import gc
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from functools import partial

import msgspec
import torch
import torch.nn as nn
import vllm.distributed.elastic_ep.elastic_execute as upstream_elastic_execute
from torch.distributed import P2POp
from vllm.compilation.wrapper import reset_compile_wrapper
from vllm.config import set_current_vllm_config
from vllm.config.utils import hash_config_cached
from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor
from vllm.distributed.elastic_ep.external_elastic_ep import ExternalElasticEPScaleCoordinator
from vllm.distributed.elastic_ep.standby_state import (
    get_standby_dp_group,
    get_standby_ep_group,
    get_standby_eplb_group,
    get_standby_world_group,
    pop_standby_groups,
)
from vllm.distributed.parallel_state import _replace_active_groups
from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator
from vllm.distributed.utils import get_cached_tcp_store_client
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.platforms import current_platform
from vllm.utils import is_moe_layer
from vllm.v1.attention.backend import AttentionImplBase
from vllm.v1.engine import ReconfigureDistributedRequest, ReconfigureRankType
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.workspace import lock_workspace, unlock_workspace

from vllm_ascend.ascend_forward_context import MoECommType, _is_decode_only_node
from vllm_ascend.compilation.acl_graph import (
    ACLGraphWrapper,
    reset_graph_params,
    set_draft_graph_params,
    set_graph_params,
)
from vllm_ascend.distributed.elastic_ep import SUPPORTS_FAULT_SCALE_UP, capture_enabled_key
from vllm_ascend.distributed.elastic_ep.mega_moe_capture import MegaMoeCaptureState, ep_to_mc2_ranks
from vllm_ascend.distributed.elastic_ep.standby_state import (
    create_ascend_standby_groups,
    get_standby_mc2_group,
    pop_ascend_standby_groups,
)
from vllm_ascend.distributed.eplb.eplb_communicator import AscendHixlEplbCommunicator
from vllm_ascend.distributed.parallel_state import (
    _replace_ascend_active_groups,
    get_mc2_group,
)
from vllm_ascend.distributed.stateless_coordinator import (
    register_stateless_coordinator_pgs,
    unregister_stateless_coordinator_pgs,
)
from vllm_ascend.ops.fused_moe.moe_comm_method import (
    get_moe_comm_method,
    setup_moe_comm_method,
)
from vllm_ascend.ops.fused_moe.moe_utils import _get_cann_mega_moe_quant_settings
from vllm_ascend.quantization.quant_type import QuantType


def _transfer_parameters(model, expert_weights, include_expert_weights):
    # EPLB may expose one tensor per expert instead of a single layer tensor.
    experts = {}
    for layer in expert_weights:
        for weight in layer:
            for tensor in (weight,) if isinstance(weight, torch.Tensor) else weight:
                experts.setdefault(tensor.data_ptr(), tensor)

    seen = set(experts)
    params = {}

    def add(name, tensor):
        if tensor.device.type != "npu" or name.endswith("expert_map") or tensor.data_ptr() in seen:
            return
        params[name] = tensor.data
        seen.add(tensor.data_ptr())

    def collect_attributes(module, prefix):
        # Static quantization keeps some scales and offsets outside state_dict.
        for name, value in vars(module).items():
            if isinstance(value, torch.Tensor):
                add(f"{prefix}.{name}", value)
            elif isinstance(value, AttentionImplBase):
                collect_attributes(value, f"{prefix}.{name}")

    for name, tensor in model.state_dict().items():
        add(name, tensor)
    if include_expert_weights:
        for index, tensor in enumerate(experts.values()):
            # EPLB registers one-byte weights as uint8 views on survivors.
            # Joiners still expose the original dtype until set_eplb_state.
            weight = tensor.data
            if weight.element_size() == 1:
                weight = weight.view(torch.uint8)
            params[f"__elastic_bootstrap_expert__.{index:08d}"] = weight
    required = set(params)
    for name, module in model.named_modules():
        collect_attributes(module, name)
    return params, required


def _transfer_order(local, peer, is_sender):
    # Only unregistered, rank-local attributes may be absent on the peer.
    sender, receiver = (local, peer) if is_sender else (peer, local)
    for name in sender.keys() ^ receiver.keys():
        _, _, required = sender[name] if name in sender else receiver[name]
        if required:
            raise ValueError(f"Missing Elastic EP weight {name}")
    names = [name for name in sender if name in receiver]
    for name in names:
        if sender[name][:2] != receiver[name][:2]:
            raise ValueError(
                f"Incompatible Elastic EP weight {name}: sender={sender[name][:2]}, receiver={receiver[name][:2]}"
            )
    if not names:
        raise ValueError("No common Elastic EP weights")
    return names


def ascend_batch_transfer_weights(
    model: nn.Module,
    is_sender: bool,
    peer_rank: int,
    dp_group: StatelessGroupCoordinator,
    expert_weights: Sequence[Iterable[torch.Tensor]],
    stream=None,
    include_expert_weights: bool = False,
) -> None:
    device_comm = dp_group.device_communicator
    if device_comm is None:
        raise ValueError("No device communicator found")
    params, required = _transfer_parameters(model, expert_weights, include_expert_weights)
    manifest = {name: (tuple(t.shape), t.dtype, name in required) for name, t in params.items()}
    store = dp_group.tcp_store_group
    if is_sender:
        store.send_obj(manifest, dst=peer_rank)
        peer = store.recv_obj(src=peer_rank)
    else:
        peer = store.recv_obj(src=peer_rank)
        store.send_obj(manifest, dst=peer_rank)

    stream = stream or torch.npu.current_stream()
    ops = []
    # PyHCCL sends flat memory. Stage strided views and copy them back on
    # the transfer stream, keeping the staging tensors alive through enqueue.
    with torch.npu.stream(stream):
        for name in _transfer_order(manifest, peer, is_sender):
            param = params[name]
            op = object.__new__(P2POp)
            op.op = torch.distributed.isend if is_sender else torch.distributed.irecv
            op.tensor = param.contiguous()
            op.group_peer = peer_rank
            ops.append(op)
            if op.tensor is not param:
                device_comm.batch_isend_irecv(ops, stream=stream)
                ops.clear()
                if not is_sender:
                    param.copy_(op.tensor)
        if ops:
            device_comm.batch_isend_irecv(ops, stream=stream)


def setup_moe_comm_and_quant_method(module: nn.Module) -> None:
    # Initialize EP and MC2 in the same order on existing and new ranks;
    # scale-up quant methods may not have a cached MC2 group name yet.
    setup_moe_comm_method(module.moe_config)
    quant_method = getattr(module.routed_experts.quant_method, "quant_method", None)
    if hasattr(quant_method, "moe_all_to_all_group_name"):
        try:
            device_group = get_mc2_group().device_group
            local_rank = get_mc2_group().rank_in_group
            backend = device_group._get_backend(torch.device("npu"))
            quant_method.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
        except AttributeError:
            quant_method.moe_all_to_all_group_name = ""


class AscendElasticEPScalingExecutor(ElasticEPScalingExecutor):
    _mega_moe_precommit_capture = False
    _mega_moe_precommit_capture_done = False
    _capture_bootstrap_mapping: torch.Tensor | None = None

    def _is_mega_moe_restore(self, request: ReconfigureDistributedRequest) -> bool:
        if not getattr(request, "operation_id", ""):
            return False
        config = self.worker.vllm_config
        parallel = config.parallel_config
        comm = self._get_fused_mc2_comm()
        state = getattr(comm, "mega_moe_capture_state", None)
        if not isinstance(state, MegaMoeCaptureState):
            return False
        dp_group = get_dp_group()
        return bool(
            parallel.enable_fault_tolerance
            and parallel.pipeline_parallel_size == parallel.prefill_context_parallel_size == 1
            and config.lora_config is None
            and getattr(config, "speculative_config", None) is None
            and comm.mega_moe_quant_type in (QuantType.NONE, QuantType.W8A8)
            and request.new_data_parallel_size == dp_group.world_size
            and request.new_data_parallel_size * parallel.tensor_parallel_size
            == state.buffer.ep_world_size
            == get_mc2_group().world_size
            and bool(getattr(dp_group, "dead_dp_ranks", ()))
            and callable(getattr(state.buffer, "update_group", None))
        )

    def _get_fused_mc2_comm(self):
        model = self.worker.get_model()
        module = next(module for module in model.modules() if is_moe_layer(module))
        return get_moe_comm_method(MoECommType.FUSED_MC2, module.moe_config)

    def _mega_moe_comm(self):
        comm = self._get_fused_mc2_comm()
        if not isinstance(getattr(comm, "mega_moe_capture_state", None), MegaMoeCaptureState):
            raise RuntimeError("MegaMoe restore requires graph-stable routing and a live symmetric buffer")
        return comm

    def _publish_capture_decision(self, request: ReconfigureDistributedRequest) -> bool:
        self._capture_bootstrap_mapping = None
        self._mega_moe_precommit_capture = self._is_mega_moe_restore(request)
        if self._mega_moe_precommit_capture:
            # WorkerSentinel.scale_down suppresses EPLB until commit succeeds.
            if not self.worker.model_runner.eep_eplb_suppressed:
                raise RuntimeError("MegaMoe restore requires EPLB suppressed by fault recovery")
            dp_group = get_dp_group()
            live = set(range(dp_group.world_size)) - dp_group.dead_dp_ranks
            if sorted(live) != sorted(request.existing_dp_ranks or []):
                raise ValueError("MegaMoe restore membership differs from the surviving DP ranks")
        if getattr(request, "operation_id", ""):
            store = get_cached_tcp_store_client(request.new_data_parallel_master_ip, request.coord_store_port)
            store.set(capture_enabled_key(request.operation_id), b"1" if self._mega_moe_precommit_capture else b"0")
        return self._mega_moe_precommit_capture

    @contextmanager
    def _weight_transfer(self):
        stream = torch.npu.Stream()
        try:
            yield partial(
                ascend_batch_transfer_weights,
                stream=stream,
                include_expert_weights=self._mega_moe_precommit_capture,
            )
        finally:
            # Preparation can overlap serving on other streams.
            stream.synchronize()

    def supports_precommit_graph_capture(self, operation_id: str) -> bool:
        request = self.reconfig_request
        return bool(self._mega_moe_precommit_capture and request is not None and request.operation_id == operation_id)

    @staticmethod
    def _materialize_hccl_group(
        group: StatelessGroupCoordinator,
        group_name: str,
    ) -> None:
        """Initialize a lazy HCCL communicator with every group rank present."""
        torch.distributed.barrier(group=group.cpu_group)
        device_group = group.device_group
        backend = device_group._get_backend(torch.device("npu"))
        comm_name = backend.get_hccl_comm_name(group.rank_in_group)
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        logger.info(
            "[Elastic EP] Materialized %s HCCL communicator: rank=%s/%s, comm_name=%s",
            group_name,
            group.rank_in_group,
            group.world_size,
            comm_name,
        )

    def _create_standby_mc2(self, request: ReconfigureDistributedRequest | None = None):
        parallel = self.worker.vllm_config.parallel_config
        size = request.new_data_parallel_size if request else parallel.data_parallel_size
        create_ascend_standby_groups(
            new_dp_size=size,
            new_world_size_across_dp=parallel.world_size * size,
            master_ip=request.new_data_parallel_master_ip if request else parallel.data_parallel_master_ip,
            coord_store_port=request.coord_store_port if request else parallel._coord_store_port,
        )
        return get_standby_mc2_group()

    def _set_eplb_suppressed(self, suppressed: bool) -> None:
        """Pause the complete EPLB controller during MegaMoe reconfiguration."""
        self.worker.model_runner.eep_eplb_suppressed = suppressed
        ep_group = get_ep_group()
        if ep_group.rank_in_group == 0:
            logger.info(
                "[Elastic EP] EPLB %s MegaMoe elastic scaling transition",
                "disabled during" if suppressed else "re-enabled after",
            )

    @staticmethod
    def _synchronize_capture_context_rendezvous(
        mc2_group: StatelessGroupCoordinator,
        role: str,
    ) -> None:
        """Confirm every target rank completed MegaMoe context creation/update."""
        torch.npu.synchronize()
        torch.distributed.barrier(group=mc2_group.cpu_group)
        logger.info(
            "[Elastic EP] MegaMoe context rendezvous completed: role=%s, rank=%s/%s",
            role,
            mc2_group.rank_in_group,
            mc2_group.world_size,
        )

    def broadcast_expert_mapping(self) -> None:
        if not self._mega_moe_precommit_capture:
            super().broadcast_expert_mapping()
            return

        group = get_standby_dp_group()
        request = self.reconfig_request
        assert group is not None and request is not None and request.existing_dp_ranks
        mapping = None
        if group.rank_in_group == self._mapping_source_rank:
            runner = self.worker.model_runner
            state = runner.eplb_state.model_states[hash_config_cached(runner.model_config)]
            # Fill only the holes with the sender's placement. Serving keeps
            # its original mapping until the target groups have been activated.
            mapping = state.physical_to_logical_map.clone()
            slots = mapping.view(mapping.shape[0], group.world_size, -1)
            for rank, source in upstream_elastic_execute._weight_senders(
                request.existing_dp_ranks, group.world_size
            ).items():
                slots[:, rank].copy_(slots[:, source])
        self._capture_bootstrap_mapping = upstream_elastic_execute.broadcast_expert_mapping(
            physical_to_logical=mapping, dp_group=group, src_rank=self._mapping_source_rank, device=self.worker.device
        )

    def prepare_reconfiguration(self, reconfig_request: ReconfigureDistributedRequest, use_all2all: bool) -> None:
        capture = self._publish_capture_decision(reconfig_request)
        super().prepare_reconfiguration(reconfig_request, use_all2all)
        # For graph reuse, delay MC2 until every serving rank has drained.
        if not capture:
            self._create_standby_mc2(reconfig_request)

    def _prepare_standby_groups(self, reconfig_request: ReconfigureDistributedRequest, use_all2all: bool) -> None:
        super()._prepare_standby_groups(reconfig_request, use_all2all)
        for group in (
            get_standby_world_group(),
            get_standby_dp_group(),
            get_standby_ep_group(),
            get_standby_eplb_group(),
        ):
            register_stateless_coordinator_pgs(group)

    def _destroy_retired_groups(self, groups) -> None:
        try:
            for group in groups:
                unregister_stateless_coordinator_pgs(group)
        finally:
            super()._destroy_retired_groups(groups)

    def stage_standby_moe_quant_methods(self, all2all_manager) -> None:
        # MegaMoe keeps the quant methods referenced by the existing graphs.
        if not self._mega_moe_precommit_capture:
            super().stage_standby_moe_quant_methods(all2all_manager)

    def finalize_precommit_prepare(self, operation_id: str) -> None:
        """Finalize MegaMoe target collectives while old-rank inference is drained."""
        reconfig_request = self.reconfig_request
        if reconfig_request is None:
            raise RuntimeError("Missing MegaMoe pre-commit reconfiguration request")
        if reconfig_request.operation_id != operation_id:
            raise RuntimeError(
                f"MegaMoe pre-commit operation mismatch: expected={reconfig_request.operation_id}, got={operation_id}"
            )
        if not self._mega_moe_precommit_capture:
            raise RuntimeError("MegaMoe pre-commit finalization was not prepared")

        self.worker.model_runner.eplb_state.drain_async()
        self.broadcast_expert_mapping()
        group = self._prepare_capture_mc2(get_standby_ep_group(), reconfig_request)
        comm = self._mega_moe_comm()
        comm.mega_moe_capture_state.update_context(group)
        self._synchronize_capture_context_rendezvous(group, "existing MegaMoe")

    def transfer_weights(self, old_dp_size: int, new_dp_size: int) -> None:
        group = get_standby_dp_group()
        assert group is not None and self.reconfig_request is not None
        existing = getattr(self.reconfig_request, "existing_dp_ranks", None)
        if existing is None:
            existing = list(range(old_dp_size))
        self._mapping_source_rank = existing[0]
        if group.rank_in_group == self._mapping_source_rank:
            group.tcp_store_group.store.set(
                upstream_elastic_execute._EXISTING_DP_RANKS_KEY, msgspec.msgpack.encode(existing)
            )
        senders = upstream_elastic_execute._weight_senders(existing, new_dp_size)
        model = self.worker.model_runner.get_model()
        with self._weight_transfer() as transfer:
            for rank, sender in senders.items():
                if sender == group.rank_in_group:
                    transfer(model, True, rank, group, model.expert_weights)

    def _receive_scale_up_weights(self) -> None:
        group = get_dp_group()
        assert isinstance(group, StatelessGroupCoordinator)
        existing = msgspec.msgpack.decode(
            group.tcp_store_group.store.get(upstream_elastic_execute._EXISTING_DP_RANKS_KEY),
            type=list[int],
        )
        self._mapping_source_rank = existing[0]
        sender = upstream_elastic_execute._weight_senders(existing, group.world_size)[group.rank_in_group]
        model = self.worker.model_runner.get_model()
        expert_weights = [module.get_expert_weights() for module in model.modules() if is_moe_layer(module)]
        with self._weight_transfer() as transfer:
            transfer(model, False, sender, group, expert_weights)
        self._warm_target_groups(group, get_ep_group())

    def _release_cuda_graphs(self) -> None:
        if self.worker.vllm_config.parallel_config.enable_dbo:
            raise RuntimeError("DBO is not yet supported in elastic EP")

        ACLGraphWrapper.clear_all_graphs()

        torch.compiler.reset()
        with set_current_vllm_config(self.worker.vllm_config):
            reset_compile_wrapper(self.worker.model_runner.get_model())

        reset_graph_params()

        mgr = self.worker.model_runner.cudagraph_manager
        if mgr is not None:
            mgr.graphs.clear()
            mgr._graphs_captured = False
            # NPU graph pools cache old allocations; a fresh pool is
            # required before re-capture (NPUCachingAllocator.cpp:2106).
            mgr.pool = current_platform.graph_pool_handle()
            if hasattr(mgr, "capture_sizes"):
                capture_sizes = mgr.capture_sizes
                if self.worker.model_runner.use_aclgraph:
                    set_graph_params(capture_sizes)
                    if self.worker.model_runner.speculative_config:
                        set_draft_graph_params(capture_sizes)

        gc.collect()
        torch.npu.synchronize()
        torch.npu.empty_cache()

    def _close_hixl_communicator(self) -> None:
        """Release HIXL registrations before Elastic EP replaces expert weights."""
        model_runner = self.worker.model_runner
        eplb_state = model_runner.eplb_state
        if eplb_state is None:
            return
        model_state = eplb_state.model_states.get(hash_config_cached(model_runner.model_config))
        if model_state is not None and isinstance(model_state.communicator, AscendHixlEplbCommunicator):
            eplb_state.drain_async()
            model_state.communicator._close()

    def switch_and_remove(self) -> None:
        self._close_hixl_communicator()
        super().switch_and_remove()
        retired_mc2 = _replace_ascend_active_groups(mc2=None)
        if retired_mc2 is not None:
            unregister_stateless_coordinator_pgs(retired_mc2)
            retired_mc2.destroy()

    def _activate_ascend_standby_groups(self):
        retired_mc2 = _replace_ascend_active_groups(mc2=pop_ascend_standby_groups())
        moe_modules = [module for module in self.worker.model_runner.model.modules() if is_moe_layer(module)]
        for module in moe_modules:
            module.moe_config.tp_group = get_tp_group()
            module.moe_config.dp_group = get_dp_group()
            module.moe_config.ep_group = get_ep_group()
            module.moe_config.mc2_group = get_mc2_group()
        return retired_mc2

    def switch_and_prepare(self):
        self._close_hixl_communicator()
        retired_groups = super().switch_and_prepare()
        retired_mc2 = self._activate_ascend_standby_groups()
        self._setup_moe_comm_and_quant_method()
        return (*retired_groups, retired_mc2) if retired_mc2 is not None else retired_groups

    @staticmethod
    def _get_capture_num_local_experts(moe_modules: list[nn.Module]) -> int:
        if not moe_modules:
            raise RuntimeError("MegaMoe Elastic EP requires at least one MoE layer")
        num_local_experts = int(moe_modules[0].moe_config.num_local_experts)
        if num_local_experts <= 0:
            raise RuntimeError(f"MegaMoe restore requires a positive local expert capacity, got {num_local_experts}")
        if any(int(module.moe_config.num_local_experts) != num_local_experts for module in moe_modules[1:]):
            raise RuntimeError(
                "MegaMoe restore requires every MoE layer to preserve the same number of local physical expert slots"
            )
        return num_local_experts

    def _restore_capture_scale_up_model_state(self, target_ep_size: int) -> None:
        """Restore the original physical EPLB capacity on existing ranks."""
        model_runner = self.worker.model_runner
        eplb_state = model_runner.eplb_state
        if eplb_state is None:
            raise RuntimeError("MegaMoe Elastic EP scale-up requires EPLB state")

        model = model_runner.get_model()
        moe_modules = [module for module in model.modules() if is_moe_layer(module)]
        num_local_experts = self._get_capture_num_local_experts(moe_modules)
        num_physical_experts = num_local_experts * target_ep_size
        for module in moe_modules:
            if int(module.moe_config.num_experts) != num_physical_experts:
                raise RuntimeError(
                    "MegaMoe restore requires the captured MoE physical capacity "
                    "to remain unchanged: "
                    f"captured={module.moe_config.num_experts}, "
                    f"target={num_physical_experts}"
                )

        model_config = model_runner.model_config
        model_state = eplb_state.model_states[hash_config_cached(model_config)]
        assert model_state.physical_to_logical_map.shape[1] == num_physical_experts
        bootstrap_mapping = self._capture_bootstrap_mapping
        if bootstrap_mapping is None:
            raise RuntimeError("MegaMoe scale-up cannot commit without a bootstrap expert mapping")
        if bootstrap_mapping.shape != model_state.physical_to_logical_map.shape:
            raise RuntimeError(
                "MegaMoe bootstrap mapping shape does not match restored capacity: "
                f"bootstrap={tuple(bootstrap_mapping.shape)}, "
                f"restored={tuple(model_state.physical_to_logical_map.shape)}"
            )

        # MegaMoe FT preserves the full physical width, including load history.
        # Restoring the same topology requires no storage expansion.
        assert model_state.expert_load_window.shape[-1] == num_physical_experts
        assert model_state.expert_load_pass.shape[1] == num_physical_experts

        num_logical_experts = model_state.logical_replica_count.shape[1]
        parallel_config = self.worker.vllm_config.parallel_config
        parallel_config.eplb_config.num_redundant_experts = num_physical_experts - num_logical_experts
        # The target groups are active. update_mapping refreshes captured
        # routing tables in place to match the copies sent to joining ranks.
        eplb_state.update_mapping(model_config, bootstrap_mapping)

        if self._prepared_eplb_communicator is None:
            raise RuntimeError("Standby EPLB communicator was not prepared")
        eplb_state.update_communicator(
            model_config,
            self._prepared_eplb_communicator,
        )
        self._prepared_eplb_communicator = None
        logger.info(
            "[Elastic EP] Restored MegaMoe model state without graph recapture: "
            "ep_size=%s, local_physical_experts=%s, "
            "physical_experts=%s",
            target_ep_size,
            num_local_experts,
            num_physical_experts,
        )

    def _switch_and_prepare_capture_restore_scale_up(self):
        """Commit target groups while preserving existing MegaMoe ACL graphs."""
        reconfig_request = self.reconfig_request
        if reconfig_request is None:
            raise RuntimeError("Missing Elastic EP reconfiguration request")

        retired_groups = _replace_active_groups(**pop_standby_groups())
        self._update_parallel_config_from_request()
        target_ep_size = get_ep_group().world_size
        self._restore_capture_scale_up_model_state(target_ep_size)
        return retired_groups

    def _resume_async_eplb_from_bootstrap(self) -> None:
        """Resume periodic async EPLB after installing a valid topology.

        Calling ``rearrange()`` here would still perform load aggregation and
        snapshot creation on the serving thread, even in async mode.  The
        bootstrap weights and mapping already form a correct target topology,
        so only restart the common EPLB cadence.  A later regular serving step
        will trigger the next rearrangement and hand its per-layer transfers to
        the async worker outside the Elastic EP pause window.
        """
        eplb_state = self.worker.model_runner.eplb_state
        if eplb_state is None:
            raise RuntimeError("MegaMoe Elastic EP scale-up requires EPLB state")
        eplb_state.expert_rearrangement_step = 0
        if eplb_state.is_async:
            eplb_state.start_async_loop()

    def commit_scale_up(self, is_existing_worker: bool) -> None:
        if self._mega_moe_precommit_capture:
            self._commit_mega_moe_restore(is_existing_worker)
            return

        if not is_existing_worker:
            self._close_hixl_communicator()
            # New workers already use the new upstream DP/EP groups and do not
            # run switch_and_prepare. Install the MC2 group they created in
            # prepare_new_worker before expert mapping initializes MoE comms.
            self._activate_ascend_standby_groups()
        super().commit_scale_up(is_existing_worker)
        sentinel = getattr(self.worker, "worker_sentinel", None)
        if sentinel is not None:
            sentinel.init_num_local_experts()

    def _update_parallel_config_from_request(self) -> None:
        request = self.reconfig_request
        if request is None:
            raise RuntimeError("Missing Elastic EP reconfiguration request")
        parallel_config = self.worker.vllm_config.parallel_config
        parallel_config.data_parallel_size = request.new_data_parallel_size
        if request.new_data_parallel_rank != ReconfigureRankType.KEEP_CURRENT_RANK:
            parallel_config.data_parallel_rank = request.new_data_parallel_rank
        if request.new_data_parallel_rank_local != ReconfigureRankType.KEEP_CURRENT_RANK:
            parallel_config.data_parallel_rank_local = request.new_data_parallel_rank_local
        parallel_config.data_parallel_master_ip = request.new_data_parallel_master_ip
        parallel_config.data_parallel_master_port = request.new_data_parallel_master_port
        parallel_config._data_parallel_master_port_list = request.new_data_parallel_master_port_list
        parallel_config._coord_store_port = request.coord_store_port

    def receive_expert_mapping(self) -> torch.Tensor:
        mapping = super().receive_expert_mapping()
        self._setup_moe_comm_and_quant_method()
        return mapping

    def _warm_target_groups(self, dp_group, ep_group) -> None:
        # MoE setup constructs the AlltoAll dispatcher even on the MegaMoe path.
        # Its get_hccl_comm_name() lazily initializes the target EP group.
        # Pair that initialization on old and new ranks here, before old
        # ranks enter MC2 update_ctx while new ranks construct their buffers.
        # DP synchronization uses the CPU group and needs no device warmup.
        assert ep_group is not None
        self._materialize_hccl_group(ep_group, "EP")

    def _prepare_capture_mc2(self, target_ep, request: ReconfigureDistributedRequest | None = None):
        # The freshly prepared EP group spans all target DP x TP workers.
        # Old ranks use standby EP, joiners already have it as their active EP.
        torch.distributed.barrier(group=target_ep.cpu_group)
        group = self._create_standby_mc2(request)
        if request is None:
            self._activate_ascend_standby_groups()
        self._materialize_hccl_group(group, "MC2")
        return group

    def prepare_new_worker(self) -> None:
        parallel_config = self.worker.vllm_config.parallel_config
        self._mega_moe_precommit_capture = False
        self._mega_moe_precommit_capture_done = False
        if SUPPORTS_FAULT_SCALE_UP and parallel_config.data_parallel_external_lb:
            store = get_cached_tcp_store_client(
                parallel_config.data_parallel_master_ip, parallel_config._coord_store_port
            )
            operation_id = store.get(ExternalElasticEPScaleCoordinator.key("current_epoch")).decode()
            self._mega_moe_precommit_capture = store.get(capture_enabled_key(operation_id)) == b"1"
        self._receive_scale_up_weights()
        if not self._mega_moe_precommit_capture:
            self._create_standby_mc2()
            return

        # Install the mapping before MoE setup can lazily initialize MC2.
        mapping = super().receive_expert_mapping()
        self.worker.model_runner.setup_eplb_from_mapping(mapping)
        self._set_eplb_suppressed(True)
        self._prepare_capture_mc2(get_ep_group())
        moe_modules = [module for module in self.worker.get_model().modules() if is_moe_layer(module)]
        if not moe_modules:
            raise RuntimeError("MegaMoe pre-commit capture requires at least one MoE layer")
        self._prepare_new_mega_moe_capture(moe_modules)

    def warmup_new_worker(self) -> None:
        if not self._mega_moe_precommit_capture:
            return
        # Remote ranks stay masked while new ranks capture without serving DP sync.
        with skip_dp_coordination():
            self.warm_and_capture(release_graphs=False)
        self._mega_moe_precommit_capture_done = True

    def _prepare_new_mega_moe_capture(self, moe_modules: list[nn.Module]) -> None:
        self._setup_moe_comm_and_quant_method()
        comm = self._get_fused_mc2_comm()
        method = moe_modules[0].routed_experts.quant_method
        scheme = getattr(method, "quant_method", method)
        if scheme.quant_type not in (QuantType.NONE, QuantType.W8A8):
            raise RuntimeError("MegaMoe restore capture requires unquantized or W8A8 weights")
        mode, dtype, _ = _get_cann_mega_moe_quant_settings(scheme.quant_type)
        comm.mega_moe_quant_type = scheme.quant_type
        comm.mega_moe_symm_buffer = comm._init_mega_moe_symm_buffer(
            mode, dtype, is_decode_only_node=_is_decode_only_node(self.worker.vllm_config)
        )
        group = get_mc2_group()
        comm.mega_moe_capture_state.prepare_capture(moe_modules[0].moe_config.experts_per_token)
        comm.mega_moe_symm_buffer.get_local_buffer_tensor(torch.uint8).zero_()
        self._synchronize_capture_context_rendezvous(group, "new MegaMoe")

    def _commit_mega_moe_restore(self, is_existing_worker: bool) -> None:
        completed = False
        try:
            comm = self._mega_moe_comm()
            if is_existing_worker:
                retired = self._switch_and_prepare_capture_restore_scale_up()
                retired_mc2 = self._activate_ascend_standby_groups()
                retired = (*retired, retired_mc2) if retired_mc2 is not None else retired
            else:
                if not self._mega_moe_precommit_capture_done:
                    raise RuntimeError("New-rank MegaMoe capture has not completed")
                retired = None

            group = get_mc2_group()
            state = comm.mega_moe_capture_state
            rank_map = ep_to_mc2_ranks(get_ep_group().ranks, group.ranks)
            state.set_rank_map(rank_map)
            # Keep the original FusedMC2CommImpl, weights and graphs alive.
            comm.token_dispatcher.refresh_hccl_group()
            get_ep_all2all_manager().bind_mega_moe_buffer(state.buffer, rank_map)
            state.buffer.get_local_buffer_tensor(torch.uint8).zero_()
            self._synchronize_capture_context_rendezvous(group, "MegaMoe clear flags")
            state.finish_capture()
            sentinel = getattr(self.worker, "worker_sentinel", None)
            if sentinel is not None:
                sentinel.init_num_local_experts()
            self._synchronize_capture_context_rendezvous(group, "MegaMoe commit")
            self._resume_async_eplb_from_bootstrap()
            self._set_eplb_suppressed(False)
            self._capture_bootstrap_mapping = None
            if retired is not None:
                self._start_group_cleanup(retired)
            completed = True
            logger.info(
                "[Elastic EP] MegaMoe restore committed; existing graphs preserved, ep_size=%s", group.world_size
            )
        finally:
            if not completed:
                logger.warning("[Elastic EP] Keeping EPLB suppressed because MegaMoe restore did not complete")

    def warm_and_capture(self, *, release_graphs: bool = True) -> None:
        # No need to save/clear/restore the KV-cache block tables like the
        # upstream warm_and_capture: the V2 runner's dummy attention uses
        # all-zero block tables (reserved null block) and PAD_SLOT_ID slot
        # mappings, so real KV-cache blocks are never written during the
        # dummy run.
        runner = self.worker.model_runner
        if release_graphs:
            self._release_cuda_graphs()
        unlock_workspace()
        try:
            runner._dummy_run(
                runner.max_num_tokens,
                is_profile=True,
                skip_eplb=True,
            )
            self.worker.compile_or_warm_up_model()
        finally:
            lock_workspace()

    def _setup_moe_comm_and_quant_method(self) -> None:
        moe_modules = [module for module in self.worker.get_model().modules() if is_moe_layer(module)]
        for module in moe_modules:
            with set_current_vllm_config(self.worker.vllm_config):
                setup_moe_comm_and_quant_method(module)
