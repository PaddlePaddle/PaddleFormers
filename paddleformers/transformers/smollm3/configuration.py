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

__all__ = ["SmolLM3Config"]


class SmolLM3Config(PretrainedConfig):
    """Configuration for SmolLM3 (GQA with interleaved RoPE and NoPE layers).

    ``no_rope_layers[i] == 1`` enables RoPE and ``0`` selects NoPE, following
    Transformers despite the field's name. Checkpoint values override defaults;
    SmolLM3-3B uses rope_theta=5e6, max_position_embeddings=65536, eos_token_id=128012.
    """

    model_type = "smollm3"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=128256,
        hidden_size=2048,
        intermediate_size=11008,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=4,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=128004,
        bos_token_id=128000,
        eos_token_id=128001,
        rope_theta=2000000.0,
        rope_scaling=None,
        use_sliding_window=False,
        sliding_window=None,
        no_rope_layers=None,
        no_rope_layer_interval=4,
        layer_types=None,
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        head_dim=None,
        tie_word_embeddings=True,
        **kwargs,
    ):
        if num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        if num_attention_heads <= 0 or hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if num_key_value_heads <= 0 or num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        expected_head_dim = hidden_size // num_attention_heads
        if head_dim is not None and head_dim != expected_head_dim:
            raise ValueError("head_dim must equal hidden_size // num_attention_heads")
        if expected_head_dim % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        if no_rope_layers is None:
            if not isinstance(no_rope_layer_interval, int) or no_rope_layer_interval <= 0:
                raise ValueError("no_rope_layer_interval must be a positive integer")
            no_rope_layers = [int((i + 1) % no_rope_layer_interval != 0) for i in range(num_hidden_layers)]
        if len(no_rope_layers) < num_hidden_layers or any(value not in (0, 1) for value in no_rope_layers):
            raise ValueError("no_rope_layers must contain at least num_hidden_layers entries, each 0 or 1")
        self.no_rope_layers = list(no_rope_layers)
        self.no_rope_layer_interval = no_rope_layer_interval
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window
        if layer_types is None:
            layer_types = [
                "sliding_attention"
                if use_sliding_window and sliding_window is not None and not has_rope
                else "full_attention"
                for has_rope in self.no_rope_layers[:num_hidden_layers]
            ]
        if len(layer_types) != num_hidden_layers or any(
            value not in ("full_attention", "sliding_attention") for value in layer_types
        ):
            raise ValueError("layer_types must contain one full_attention or sliding_attention entry per layer")
        if "sliding_attention" in layer_types and (sliding_window is None or sliding_window <= 0):
            raise ValueError("sliding_attention requires a positive sliding_window")
        self.layer_types = list(layer_types)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = expected_head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling.copy() if rope_scaling is not None else None
        # Accept both the original HF rope_scaling and the standardized Paddle format.
        self.rope_parameters = kwargs.pop("rope_parameters", None) or self.rope_scaling
        standardize_rope_params(self, rope_theta=rope_theta)
        rope_config_validation(self)
        if kwargs.get("architectures") is None:
            kwargs["architectures"] = ["SmolLM3ForCausalLM"]
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
