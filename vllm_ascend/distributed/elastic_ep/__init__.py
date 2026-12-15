# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.v1.engine import ReconfigureDistributedRequest

SUPPORTS_FAULT_SCALE_UP = hasattr(ReconfigureDistributedRequest, "existing_dp_ranks")


def capture_enabled_key(operation_id: str) -> str:
    return f"elastic_capture/{operation_id}/bootstrap/enabled"
