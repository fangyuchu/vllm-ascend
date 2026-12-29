# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Deterministic expert placement changes for Elastic EP topology events."""

from enum import Enum

import numpy as np

from vllm_ascend.distributed.eplb.initial_layout import build_distributed_initial_expert_map


class ElasticEPReconfigureAction(str, Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"


def plan_elastic_ep_initial_layout(
    action: ElasticEPReconfigureAction,
    *,
    num_layers: int,
    num_experts: int,
    current_num_ranks: int,
    current_num_physical_experts: int,
    rank_mapping: dict[int, int] | None = None,
) -> np.ndarray:
    """Regenerate the startup expert layout for the target EEP topology."""
    action = ElasticEPReconfigureAction(action)
    if num_layers < 1 or num_experts < 1 or current_num_ranks < 1 or current_num_physical_experts < num_experts:
        raise ValueError("EEP layout dimensions must be positive and cover every logical expert")
    if current_num_physical_experts % current_num_ranks:
        raise ValueError("physical experts must be divisible by the current EP size")

    if action is ElasticEPReconfigureAction.SCALE_UP:
        if rank_mapping is not None:
            raise ValueError("scale-up must not provide a rank_mapping")
        target_num_ranks = current_num_ranks
        target_num_physical_experts = current_num_physical_experts
    else:
        if rank_mapping is None or len(rank_mapping) != current_num_ranks:
            raise ValueError("scale-down requires a complete rank_mapping")
        if set(rank_mapping) != set(range(current_num_ranks)):
            raise ValueError("rank_mapping must contain every source rank")
        target_ranks = [new_rank for new_rank in rank_mapping.values() if new_rank >= 0]
        target_num_ranks = len(target_ranks)
        if target_num_ranks >= current_num_ranks or sorted(target_ranks) != list(range(target_num_ranks)):
            raise ValueError("scale-down destination ranks must be contiguous and remove at least one rank")
        slots_per_rank = current_num_physical_experts // current_num_ranks
        target_num_physical_experts = target_num_ranks * slots_per_rank

    if target_num_physical_experts < num_experts:
        raise ValueError("the target topology cannot preserve every logical expert")
    slots_per_rank = target_num_physical_experts // target_num_ranks
    if slots_per_rank > num_experts:
        raise ValueError("each rank has more physical slots than logical experts")

    initial_layout = build_distributed_initial_expert_map(
        num_experts,
        target_num_physical_experts - num_experts,
        target_num_ranks,
    )
    return np.tile(np.asarray(initial_layout, dtype=np.int64), (num_layers, 1))


__all__ = [
    "ElasticEPReconfigureAction",
    "plan_elastic_ep_initial_layout",
]
