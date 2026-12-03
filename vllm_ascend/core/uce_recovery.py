# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.distributed as dist
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest


class AscendEngineCoreSentinel(EngineCoreSentinel):
    def _reinit_groups(self, ft_request: FaultToleranceRequest) -> None:
        """Agree on KV UCE recovery over Core's rebuilt CPU group before device restart."""
        super()._reinit_groups(ft_request)
        params = ft_request.params
        can_repair = ft_request.instruction == "retry" and params.get("abort") is True and not params["dead_dp_ranks"]
        local_uce = False
        error = None
        try:
            reports = self.engine.model_executor.collective_rpc(
                "prepare_hbm_retry", timeout=self.engine_recovery_timeout_sec
            )
            if not reports:
                raise RuntimeError("Missing worker UCE reports")
            local_uce = any(hit for hit, _ in reports)
            can_repair = can_repair and all(supported for _, supported in reports)
            if local_uce and can_repair:
                # Core already aborted the requests. Deliver pending transfer completions
                # before checking that no request or connector still owns local KV pages.
                self._drain_batch_queue()
                if not self.engine.scheduler.reset_prefix_cache():
                    raise RuntimeError("Cannot release all KV blocks before HBM UCE repair")
        except Exception as exc:
            error = exc

        status = torch.tensor([local_uce, not can_repair, error is not None], dtype=torch.int32)
        if self._initial_dp_size > 1:
            dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.engine.dp_group)
        has_uce, unsupported, failed = status.tolist()
        if failed:
            reason = str(error) if error is not None else "a peer could not prepare for recovery"
            raise RuntimeError(f"HBM UCE preflight failed: {reason}") from error
        if has_uce and unsupported:
            raise RuntimeError("KV HBM UCE requires retry with abort=true, intact ranks and a supported KV transport")
        params["ascend_kv_uce"] = bool(has_uce)
