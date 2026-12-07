# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

from ..configuration_utils import PretrainedConfig
from ..modeling_rope_utils import rope_config_validation, standardize_rope_params


class GraniteMoeHybridConfig(PretrainedConfig):
    """Configuration for Granite 4.0 hybrid models.

    Only attention-only checkpoints are supported. The ``mamba_*`` fields and the MoE
    fields (``num_local_experts``, ``num_experts_per_tok``, ``output_router_logits``,
    ``router_aux_loss_coef``) are kept for Hugging Face config compatibility and are
    not used by this implementation.
    """

    model_type = "granitemoehybrid"
    attribute_map = {
        "layers_block_type": "layer_types",
    }

    def __init__(
        self,
        vocab_size=100352,
        hidden_size=1024,
        intermediate_size=2048,
        shared_intermediate_size=2048,
        max_position_embeddings=32768,
        max_sequence_length=None,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=4,
        initializer_range=0.1,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=100256,
        bos_token_id=100257,
        eos_token_id=100257,
        hidden_act="silu",
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        head_dim=None,
        tie_word_embeddings=True,
        # MuP scaling factors
        embedding_multiplier=1.0,
        attention_multiplier=1.0,
        residual_multiplier=1.0,
        logits_scaling=1.0,
        # MoE (unused for 350m-base, all zero)
        num_local_experts=0,
        num_experts_per_tok=0,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
        # Mamba (unused for 350m-base, all attention layers)
        mamba_n_heads=128,
        mamba_n_groups=1,
        mamba_d_state=256,
        mamba_d_head="auto",
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_chunk_size=256,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        layer_types=None,
        position_embedding_type="rope",
        rope_parameters=None,
        rope_theta=10000000.0,
        rope_scaling=None,
        **kwargs,
    ):
        legacy_layer_types = kwargs.pop("layers_block_type", None)
        if legacy_layer_types is not None:
            if layer_types is not None and layer_types != legacy_layer_types:
                raise ValueError("layer_types and layers_block_type must be the same when both are provided.")
            layer_types = legacy_layer_types

        if position_embedding_type not in ("rope", None):
            raise ValueError("position_embedding_type must be 'rope' or None.")

        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.max_sequence_length = max_sequence_length if max_sequence_length is not None else max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.head_dim = head_dim if head_dim is not None else self.hidden_size // self.num_attention_heads

        # MuP scaling factors
        self.embedding_multiplier = embedding_multiplier
        self.attention_multiplier = attention_multiplier
        self.residual_multiplier = residual_multiplier
        self.logits_scaling = logits_scaling

        # MoE params
        self.num_local_experts = num_local_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.output_router_logits = output_router_logits

        # Mamba params (for architecture compatibility, unused in 350m-base)
        self.mamba_n_heads = mamba_n_heads
        self.mamba_n_groups = mamba_n_groups
        self.mamba_d_state = mamba_d_state
        self.mamba_d_head = mamba_d_head
        self.mamba_d_conv = mamba_d_conv
        self.mamba_expand = mamba_expand
        self.mamba_chunk_size = mamba_chunk_size
        self.mamba_conv_bias = mamba_conv_bias
        self.mamba_proj_bias = mamba_proj_bias

        # Layer types
        if layer_types is None:
            layer_types = ["attention"] * num_hidden_layers
        if len(layer_types) != num_hidden_layers:
            raise ValueError(f"layer_types must have length {num_hidden_layers}, but got {len(layer_types)}.")
        if any(layer_type != "attention" for layer_type in layer_types):
            raise ValueError("GraniteMoeHybridForCausalLM supports attention-only Granite configurations.")
        if num_local_experts:
            raise ValueError("GraniteMoeHybridForCausalLM does not support MoE configurations.")
        if mlp_bias:
            raise ValueError("GraniteMoeHybrid does not support mlp_bias=True.")
        self.layer_types = layer_types

        # RoPE
        self.rope_theta = rope_theta
        self.rope_scaling = dict(rope_scaling) if rope_scaling is not None else None
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        if rope_parameters is None:
            rope_parameters = self.rope_scaling
        else:
            rope_parameters = dict(rope_parameters)
            if "rope_theta" not in rope_parameters:
                rope_parameters["rope_theta"] = rope_theta
        self.rope_parameters = rope_parameters

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # The parent re-applies every LlmMetaConfig default, so restore the model values afterwards.
        self.position_embedding_type = position_embedding_type
        self.router_aux_loss_coef = router_aux_loss_coef
        self._unsavable_keys.discard("position_embedding_type")

        standardize_rope_params(self, rope_theta=self.rope_theta)
        rope_config_validation(self)

    def __setattr__(self, key, value):
        # ``LlmMetaConfig.set_llm_config`` assigns onto an existing config, so the
        # check in ``__init__`` alone would not cover CLI overrides.
        if key == "position_embedding_type" and value not in ("rope", None):
            raise ValueError("position_embedding_type must be 'rope' or None.")
        super().__setattr__(key, value)
