# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Checkpoint-name mappers for the DeepSeek-V4 model and its draft models."""

import regex as re
from vllm.model_executor.models.utils import WeightsMapper

_COMMON_SUBSTR = {
    ".w1.": ".gate_proj.",
    ".w2.": ".down_proj.",
    ".w3.": ".up_proj.",
    "embed.": "embed_tokens.",
    ".attn.": ".self_attn.",
    ".ffn.": ".mlp.",
    ".ffn_norm.": ".post_attention_layernorm.",
    ".attn_norm.": ".input_layernorm.",
}


def make_deepseek_v4_weights_mapper(extra_substr: dict[str, str] | None = None) -> WeightsMapper:
    """Build the mapper for one DeepSeek-V4 checkpoint reader (target or drafter)."""
    return WeightsMapper(
        orig_to_new_regex={re.compile(r"^(?!model)"): "model."},
        orig_to_new_substr={**_COMMON_SUBSTR, **(extra_substr or {})},
        orig_to_new_prefix={
            "model.head.": "lm_head.",
            "model.lm_head.": "lm_head.",
        },
        orig_to_new_suffix={".scale": ".weight_scale"},
    )
