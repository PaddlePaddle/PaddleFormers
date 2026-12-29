# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Copyright 2025 TII and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Configuration for Falcon-H1's parallel attention and Mamba2 decoder."""

from copy import deepcopy

from ..configuration_utils import PretrainedConfig
from ..modeling_rope_utils import rope_config_validation, standardize_rope_params

__all__ = ["FalconH1Config"]


class FalconH1Config(PretrainedConfig):
    """Falcon-H1 configuration; defaults describe Falcon-H1-0.5B-Base.

    ``head_dim`` describes the attention branch, independently of the hidden
    width. ``mamba_d_ssm`` and ``mamba_d_head`` describe the Mamba2 branch.
    The MuP multipliers are part of the checkpoint architecture.
    """

    model_type = "falcon_h1"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=32784,
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=36,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        hidden_act="silu",
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        max_position_embeddings=16384,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
        projectors_bias=False,
        rope_theta=100000000000.0,
        rope_scaling=None,
        mamba_d_ssm=1536,
        mamba_n_heads=24,
        mamba_d_head=64,
        mamba_n_groups=1,
        mamba_d_state=128,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_chunk_size=128,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        mamba_rms_norm=False,
        mamba_norm_before_gate=False,
        embedding_multiplier=5.656854249492381,
        lm_head_multiplier=0.0390625,
        key_multiplier=0.39062499999999994,
        attention_in_multiplier=1.0,
        attention_out_multiplier=0.9375,
        mlp_multipliers=None,
        ssm_in_multiplier=1.25,
        ssm_out_multiplier=0.23570226039551587,
        ssm_multipliers=None,
        use_cache=True,
        num_logits_to_keep=1,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=11,
        **kwargs,
    ):
        if (
            min(
                num_attention_heads,
                mamba_n_heads,
                mamba_n_groups,
                mamba_d_state,
                mamba_d_conv,
                mamba_chunk_size,
                num_hidden_layers,
            )
            <= 0
        ):
            raise ValueError("Layer counts and attention/Mamba2 dimensions must be positive")
        if num_key_value_heads is not None and num_key_value_heads <= 0:
            raise ValueError("num_key_value_heads must be positive")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_attention_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.attention_dropout = attention_dropout
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.projectors_bias = projectors_bias
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.layer_types = ["full_attention"] * num_hidden_layers

        self.mamba_d_ssm = mamba_d_ssm
        self.mamba_n_heads = mamba_n_heads
        ssm_width = int(mamba_expand * hidden_size) if mamba_d_ssm is None else mamba_d_ssm
        self.mamba_d_head = ssm_width // mamba_n_heads if mamba_d_head == "auto" else mamba_d_head
        self.mamba_n_groups = mamba_n_groups
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_expand = mamba_expand
        self.mamba_chunk_size = mamba_chunk_size
        self.mamba_conv_bias = mamba_conv_bias
        self.mamba_proj_bias = mamba_proj_bias
        self.mamba_rms_norm = mamba_rms_norm
        self.mamba_norm_before_gate = mamba_norm_before_gate

        self.embedding_multiplier = embedding_multiplier
        self.lm_head_multiplier = lm_head_multiplier
        self.key_multiplier = key_multiplier
        self.attention_in_multiplier = attention_in_multiplier
        self.attention_out_multiplier = attention_out_multiplier
        self.mlp_multipliers = (
            list(mlp_multipliers) if mlp_multipliers is not None else [0.8838834764831844, 0.5859375]
        )
        self.ssm_in_multiplier = ssm_in_multiplier
        self.ssm_out_multiplier = ssm_out_multiplier
        self.ssm_multipliers = (
            list(ssm_multipliers)
            if ssm_multipliers is not None
            else [0.3535533905932738, 0.25, 0.3535533905932738, 0.5, 0.3535533905932738]
        )
        self.use_cache = use_cache
        self.num_logits_to_keep = num_logits_to_keep

        if (
            min(
                num_attention_heads,
                self.num_key_value_heads,
                mamba_n_heads,
                mamba_n_groups,
                self.head_dim,
                self.mamba_d_head,
                mamba_d_state,
                mamba_d_conv,
                mamba_chunk_size,
            )
            <= 0
        ):
            raise ValueError("Attention and Mamba2 dimensions must be positive")
        if num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        if self.mamba_d_head * mamba_n_heads != ssm_width:
            raise ValueError("mamba_d_head * mamba_n_heads must equal the Mamba2 intermediate width")
        if mamba_n_heads % mamba_n_groups:
            raise ValueError("mamba_n_heads must be divisible by mamba_n_groups")
        if len(self.mlp_multipliers) != 2 or len(self.ssm_multipliers) != 5:
            raise ValueError("mlp_multipliers and ssm_multipliers require 2 and 5 values, respectively")

        self.rope_parameters = deepcopy(kwargs.pop("rope_parameters", None) or rope_scaling)
        standardize_rope_params(self, rope_theta=rope_theta)
        rope_config_validation(self)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
