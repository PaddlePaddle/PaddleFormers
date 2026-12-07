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

from functools import partial
from typing import Callable, Optional, cast

import paddle
from paddle import nn
from paddle.distributed.fleet.meta_parallel import VocabParallelEmbedding
from paddle.distributed.fleet.recompute.recompute import recompute
from paddle.distributed.fleet.utils.sequence_parallel_utils import ScatterOp
from paddle.nn.functional.flash_attention import flashmask_attention

from ...nn.attention.interface import ALL_ATTENTION_FUNCTIONS
from ...nn.criterion.interface import CriterionLayer
from ...nn.linear import Linear as GeneralLinear
from ...nn.lm_head import LMHead as GeneralLMHead
from ...nn.mlp import MLP
from ...nn.norm import Norm as GeneralNorm
from ...nn.pp_model import GeneralModelForCausalLMPipe, LMHeadPipe
from ...utils.log import logger
from ..cache_utils import Cache, DynamicCache
from ..masking_utils import create_causal_mask_and_row_indices
from ..model_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ..model_utils import PretrainedModel, register_base_model
from ..modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from .configuration import GraniteMoeHybridConfig


def rotate_half(x: paddle.Tensor) -> paddle.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return paddle.cat((-x2, x1), axis=-1)


def repeat_kv(hidden_states: paddle.Tensor, n_rep: int) -> paddle.Tensor:
    """Repeats the key/value heads n_rep times for grouped-query attention."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand([batch, num_key_value_heads, n_rep, slen, head_dim])
    return hidden_states.reshape([batch, num_key_value_heads * n_rep, slen, head_dim])


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.astype(q.dtype), k_embed.astype(k.dtype)


class GraniteMoeHybridAttention(nn.Layer):
    def __init__(self, config: GraniteMoeHybridConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.tensor_parallel = config.tensor_model_parallel_size > 1
        self.sequence_parallel = config.sequence_parallel
        if self.tensor_parallel:
            assert (
                self.num_heads % config.tensor_model_parallel_size == 0
            ), f"num_attention_heads ({self.num_heads}) must be divisible by tensor_model_parallel_size"
            assert (
                self.num_key_value_heads % config.tensor_model_parallel_size == 0
            ), f"num_key_value_heads ({self.num_key_value_heads}) must be divisible by tensor_model_parallel_size"
            self.num_heads //= config.tensor_model_parallel_size
            self.num_key_value_heads //= config.tensor_model_parallel_size

        assert (
            config.num_attention_heads % config.num_key_value_heads == 0
        ), "num_attention_heads must be divisible by num_key_value_heads"
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = config.attention_multiplier
        self.attention_dropout = config.attention_dropout

        q_hidden_size = self.head_dim * config.num_attention_heads
        kv_hidden_size = self.head_dim * config.num_key_value_heads

        self.q_proj = GeneralLinear.create(
            config.hidden_size,
            q_hidden_size,
            has_bias=config.attention_bias,
            config=config,
            tp_plan="colwise",
        )
        self.k_proj = GeneralLinear.create(
            config.hidden_size,
            kv_hidden_size,
            has_bias=config.attention_bias,
            config=config,
            tp_plan="colwise",
        )
        self.v_proj = GeneralLinear.create(
            config.hidden_size,
            kv_hidden_size,
            has_bias=config.attention_bias,
            config=config,
            tp_plan="colwise",
        )
        self.o_proj = GeneralLinear.create(
            q_hidden_size,
            config.hidden_size,
            has_bias=config.attention_bias,
            config=config,
            tp_plan="rowwise",
        )

    def forward(
        self,
        hidden_states: paddle.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: paddle.Tensor | None = None,
        attn_mask_startend_row_indices: paddle.Tensor | None = None,
        position_embeddings: tuple[paddle.Tensor, paddle.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[paddle.Tensor, list[paddle.Tensor] | None]:
        if self.sequence_parallel:
            max_sequence_length = self.config.max_sequence_length
            batch_size = hidden_states.shape[0] * self.config.tensor_model_parallel_size // max_sequence_length
            seq_len = max_sequence_length
        else:
            batch_size, seq_len = hidden_states.shape[:2]

        query_states = paddle.reshape(
            self.q_proj(hidden_states), [batch_size, seq_len, self.num_heads, self.head_dim]
        ).transpose([0, 2, 1, 3])
        key_states = paddle.reshape(
            self.k_proj(hidden_states), [batch_size, seq_len, self.num_key_value_heads, self.head_dim]
        ).transpose([0, 2, 1, 3])
        value_states = paddle.reshape(
            self.v_proj(hidden_states), [batch_size, seq_len, self.num_key_value_heads, self.head_dim]
        ).transpose([0, 2, 1, 3])

        if position_embeddings is not None and self.config.position_embedding_type == "rope":
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        dropout = 0.0 if not self.training else self.attention_dropout
        if self.config._attn_implementation == "flashmask":
            attn_output, attn_weights = self._flashmask_attention_forward(
                query=query_states,
                key=key_states,
                value=value_states,
                attn_mask_startend_row_indices=attn_mask_startend_row_indices,
                dropout=dropout,
                scaling=self.scaling,
            )
        else:
            attention_interface: Callable = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
            scaling = self.scaling
            if self.config._attn_implementation == "sdpa":
                # The shared SDPA backend ignores `scaling` and always applies head_dim**-0.5.
                query_states = query_states * (scaling / self.head_dim**-0.5)
                scaling = None
            attn_output, attn_weights = attention_interface(
                self,
                query=query_states,
                key=key_states,
                value=value_states,
                attention_mask=attention_mask,
                attn_mask_startend_row_indices=attn_mask_startend_row_indices,
                dropout=dropout,
                scaling=scaling,
            )
        if self.sequence_parallel:
            attn_output = attn_output.reshape([-1, attn_output.shape[-1]])
        else:
            attn_output = attn_output.reshape([batch_size, seq_len, -1])
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    def _flashmask_attention_forward(
        self,
        query: paddle.Tensor,
        key: paddle.Tensor,
        value: paddle.Tensor,
        attn_mask_startend_row_indices: paddle.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
    ) -> tuple[paddle.Tensor, None]:
        # flashmask_attention always applies head_dim**-0.5, so pre-scale the query.
        if scaling is not None:
            head_dim = query.shape[-1]
            default_fa_scale = head_dim**-0.5
            query = query * (scaling / default_fa_scale)
        if self.num_key_value_groups > 1:
            key = repeat_kv(key, self.num_key_value_groups)
            value = repeat_kv(value, self.num_key_value_groups)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        if attn_mask_startend_row_indices is not None and attn_mask_startend_row_indices.ndim == 3:
            attn_mask_startend_row_indices = attn_mask_startend_row_indices.unsqueeze(-1)

        is_causal = query.shape[1] > 1
        if attn_mask_startend_row_indices is not None and attn_mask_startend_row_indices.shape[-1] == 1:
            is_causal = True
        if attn_mask_startend_row_indices is not None and attn_mask_startend_row_indices.shape[-1] == 4:
            is_causal = False

        attn_output = flashmask_attention(
            query,
            key,
            value,
            startend_row_indices=attn_mask_startend_row_indices,
            dropout=dropout,
            training=self.training,
            causal=is_causal,
        )
        attn_output = paddle.reshape(
            x=attn_output,
            shape=[0, 0, attn_output.shape[2] * attn_output.shape[3]],
        )
        return attn_output, None


class GraniteMoeHybridDecoderLayer(nn.Layer):
    def __init__(self, config: GraniteMoeHybridConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.self_attn = GraniteMoeHybridAttention(config=config, layer_idx=layer_idx)
        self.shared_mlp = MLP(
            config,
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_intermediate_size,
            has_bias=False,
            fuse_up_gate=True,
        )
        self.input_layernorm = GeneralNorm.create(
            config=config,
            norm_type="rms_norm",
            hidden_size=config.hidden_size,
            has_bias=False,
            norm_eps=config.rms_norm_eps,
            input_is_parallel=config.sequence_parallel,
        )
        self.post_attention_layernorm = GeneralNorm.create(
            config=config,
            norm_type="rms_norm",
            hidden_size=config.hidden_size,
            has_bias=False,
            norm_eps=config.rms_norm_eps,
            input_is_parallel=config.sequence_parallel,
        )
        self.residual_multiplier = config.residual_multiplier

        if config.sequence_parallel:
            if not hasattr(config, "disable_ffn_model_parallel"):
                self.input_layernorm.enable_sequence_parallel()

    def forward(
        self,
        hidden_states: paddle.Tensor,
        attention_mask: paddle.Tensor | None = None,
        attn_mask_startend_row_indices: paddle.Tensor | None = None,
        position_ids: paddle.Tensor | None = None,
        position_embeddings: tuple[paddle.Tensor, paddle.Tensor] | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
    ) -> paddle.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.shared_mlp(hidden_states)
        hidden_states = residual + hidden_states * self.residual_multiplier
        return hidden_states


class GraniteMoeHybridRotaryEmbedding(nn.Layer):
    def __init__(self, config):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)

        self.rope_type = "default"
        if config.position_embedding_type == "rope" and isinstance(config.rope_parameters, dict):
            self.rope_type = config.rope_parameters.get("rope_type", "default")

        rope_init_fn = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.register_buffer("inv_freq", inv_freq, persistable=False)
        self.original_inv_freq = inv_freq

    @staticmethod
    def compute_default_rope_parameters(
        config: Optional[GraniteMoeHybridConfig] = None,
        seq_len: Optional[int] = None,
    ) -> tuple["paddle.Tensor", float]:
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0
        inv_freq = 1.0 / (base ** (paddle.arange(0, dim, 2, dtype=paddle.int64).astype(dtype=paddle.float32) / dim))
        return inv_freq, attention_factor

    @dynamic_rope_update
    def forward(self, x, position_ids):
        if self.config.position_embedding_type != "rope":
            # EmbeddingPipe always packs a position embedding tuple, so emit an identity rotation.
            cos = paddle.ones([1, 1, self.head_dim], dtype=x.dtype)
            sin = paddle.zeros([1, 1, self.head_dim], dtype=x.dtype)
            return cos, sin
        with paddle.amp.auto_cast(enable=False):
            inv_freq = self.inv_freq.astype("float32")
            freqs = paddle.multiply(
                inv_freq.reshape([1, 1, -1]), position_ids.astype("float32").unsqueeze(-1)
            )  # [batch, seq, head_dim/2]
            emb = paddle.concat((freqs, freqs), axis=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class GraniteMoeHybridEmbedding(nn.Embedding):
    def __init__(self, config: GraniteMoeHybridConfig):
        super().__init__(config.vocab_size, config.hidden_size, padding_idx=None)
        self.embedding_multiplier = config.embedding_multiplier

    @classmethod
    def from_embedding(cls, embedding: nn.Embedding, embedding_multiplier: float):
        resized = cls.__new__(cls)
        nn.Embedding.__init__(
            resized,
            num_embeddings=embedding.weight.shape[0],
            embedding_dim=embedding.weight.shape[1],
            padding_idx=embedding._padding_idx,
            sparse=embedding._sparse,
        )
        resized.to(dtype=embedding.weight.dtype)
        resized.weight.set_value(embedding.weight)
        resized.embedding_multiplier = embedding_multiplier
        return resized

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embedding_multiplier


class GraniteMoeHybridVocabParallelEmbedding(VocabParallelEmbedding):
    def __init__(self, config: GraniteMoeHybridConfig):
        super().__init__(config.vocab_size, config.hidden_size)
        self.embedding_multiplier = config.embedding_multiplier

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embedding_multiplier


def _create_granite_embedding(config: GraniteMoeHybridConfig):
    if config.tensor_model_parallel_size > 1:
        return GraniteMoeHybridVocabParallelEmbedding(config)
    return GraniteMoeHybridEmbedding(config)


class GraniteMoeHybridPretrainedModel(PretrainedModel):
    config_class = GraniteMoeHybridConfig
    base_model_prefix = "model"
    transpose_weight_keys = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "up_gate_proj",
        "down_proj",
    ]
    _no_split_modules = ["GraniteMoeHybridDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True

    def resize_token_embeddings(self, new_num_tokens: int | None = None):
        embedding = self.get_input_embeddings()
        if isinstance(embedding, GraniteMoeHybridVocabParallelEmbedding):
            if new_num_tokens is not None and new_num_tokens != self.config.vocab_size:
                raise NotImplementedError(
                    "GraniteMoeHybrid does not support resizing a tensor-parallel vocabulary; "
                    f"the checkpoint vocabulary is {self.config.vocab_size} and every rank only holds a shard of it."
                )
            return embedding
        return super().resize_token_embeddings(new_num_tokens)

    def _get_resized_embeddings(self, old_embeddings: nn.Embedding, new_num_tokens: int | None = None):
        if new_num_tokens is None or new_num_tokens == self.config.vocab_size:
            return old_embeddings
        if isinstance(old_embeddings, GraniteMoeHybridVocabParallelEmbedding):
            raise NotImplementedError(
                "GraniteMoeHybrid does not support resizing a tensor-parallel vocabulary; "
                "the shared resize implementation cannot rebuild a vocabulary-parallel embedding."
            )
        resized_embeddings = super()._get_resized_embeddings(old_embeddings, new_num_tokens)
        if isinstance(old_embeddings, GraniteMoeHybridEmbedding) and resized_embeddings is not old_embeddings:
            return GraniteMoeHybridEmbedding.from_embedding(resized_embeddings, old_embeddings.embedding_multiplier)
        return resized_embeddings

    @classmethod
    def _get_tensor_parallel_mappings(cls, config: GraniteMoeHybridConfig, is_split=True):
        from ..conversion_utils import split_or_merge_func

        fn = split_or_merge_func(
            is_split=is_split,
            tensor_model_parallel_size=config.tensor_model_parallel_size,
            tensor_parallel_rank=config.tensor_parallel_rank,
            num_attention_heads=config.num_attention_heads,
        )

        actions = {
            "embed_tokens.weight": partial(fn, is_column=False),
            "lm_head.weight": partial(fn, is_column=False),
        }
        for layer_idx in range(config.num_hidden_layers):
            layer_prefix = f"layers.{layer_idx}"
            actions[f"{layer_prefix}.self_attn.q_proj.weight"] = partial(fn, is_column=True)
            actions[f"{layer_prefix}.self_attn.k_proj.weight"] = partial(fn, is_column=True)
            actions[f"{layer_prefix}.self_attn.v_proj.weight"] = partial(fn, is_column=True)
            actions[f"{layer_prefix}.self_attn.o_proj.weight"] = partial(fn, is_column=False)
            actions[f"{layer_prefix}.shared_mlp.up_gate_proj.weight"] = partial(
                fn, is_column=True, is_naive_2fuse=True
            )
            actions[f"{layer_prefix}.shared_mlp.down_proj.weight"] = partial(fn, is_column=False)

            if config.attention_bias:
                # o_proj uses RowParallelLinear, whose bias is replicated and added after the all-reduce.
                actions[f"{layer_prefix}.self_attn.q_proj.bias"] = partial(fn, is_column=True)
                actions[f"{layer_prefix}.self_attn.k_proj.bias"] = partial(fn, is_column=True)
                actions[f"{layer_prefix}.self_attn.v_proj.bias"] = partial(fn, is_column=True)

        return actions

    @classmethod
    def _gen_aoa_config(cls, config: GraniteMoeHybridConfig):
        model_prefix = cls.base_model_prefix + "." if cls != cls.base_model_class else ""

        aoa_statements = [
            f"model.embed_tokens.weight -> {model_prefix}embed_tokens.weight",
            f"model.norm.weight -> {model_prefix}norm.weight",
            f"model.layers.$LAYER_ID.input_layernorm.weight -> {model_prefix}layers.$LAYER_ID.input_layernorm.weight",
            f"model.layers.$LAYER_ID.post_attention_layernorm.weight -> {model_prefix}layers.$LAYER_ID.post_attention_layernorm.weight",
        ]

        aoa_statements.extend(
            [
                f"model.layers.$LAYER_ID.self_attn.{proj_name}.weight^T -> {model_prefix}layers.$LAYER_ID.self_attn.{proj_name}.weight"
                for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]
            ]
        )

        aoa_statements.extend(
            [
                f"model.layers.$LAYER_ID.shared_mlp.{hf_name}.weight^T -> {model_prefix}layers.$LAYER_ID.shared_mlp.{pf_name}.weight"
                for hf_name, pf_name in [("input_linear", "up_gate_proj"), ("output_linear", "down_proj")]
            ]
        )
        if config.attention_bias:
            aoa_statements.extend(
                [
                    f"model.layers.$LAYER_ID.self_attn.{proj_name}.bias -> {model_prefix}layers.$LAYER_ID.self_attn.{proj_name}.bias"
                    for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]
                ]
            )
        if cls != cls.base_model_class:
            if config.tie_word_embeddings:
                aoa_statements.append("model.embed_tokens.weight -> lm_head.weight")
            else:
                aoa_statements.append("lm_head.weight -> lm_head.weight")

        return {"aoa_statements": aoa_statements}

    @classmethod
    def _gen_inv_aoa_config(cls, config: GraniteMoeHybridConfig):
        model_prefix = cls.base_model_prefix + "." if cls != cls.base_model_class else ""

        aoa_statements = [
            f"{model_prefix}embed_tokens.weight -> model.embed_tokens.weight",
            f"{model_prefix}norm.weight -> model.norm.weight",
            f"{model_prefix}layers.$LAYER_ID.input_layernorm.weight -> model.layers.$LAYER_ID.input_layernorm.weight",
            f"{model_prefix}layers.$LAYER_ID.post_attention_layernorm.weight -> model.layers.$LAYER_ID.post_attention_layernorm.weight",
        ]

        aoa_statements.extend(
            [
                f"{model_prefix}layers.$LAYER_ID.self_attn.{proj_name}.weight^T -> model.layers.$LAYER_ID.self_attn.{proj_name}.weight"
                for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]
            ]
        )

        aoa_statements.extend(
            [
                f"{model_prefix}layers.$LAYER_ID.shared_mlp.{pf_name}.weight^T -> model.layers.$LAYER_ID.shared_mlp.{hf_name}.weight"
                for hf_name, pf_name in [("input_linear", "up_gate_proj"), ("output_linear", "down_proj")]
            ]
        )
        if config.attention_bias:
            aoa_statements.extend(
                [
                    f"{model_prefix}layers.$LAYER_ID.self_attn.{proj_name}.bias -> model.layers.$LAYER_ID.self_attn.{proj_name}.bias"
                    for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]
                ]
            )

        if not config.tie_word_embeddings and cls != cls.base_model_class:
            aoa_statements.append("lm_head.weight -> lm_head.weight")

        return {"aoa_statements": aoa_statements}


@register_base_model
class GraniteMoeHybridModel(GraniteMoeHybridPretrainedModel):
    def __init__(self, config: GraniteMoeHybridConfig):
        super().__init__(config)
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size

        self.embed_tokens = _create_granite_embedding(config)
        self.layers = nn.LayerList(
            [GraniteMoeHybridDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = GeneralNorm.create(
            config=config,
            norm_type="rms_norm",
            hidden_size=config.hidden_size,
            has_bias=False,
            norm_eps=config.rms_norm_eps,
            input_is_parallel=config.sequence_parallel,
        )
        self.rotary_emb = (
            GraniteMoeHybridRotaryEmbedding(config=config) if config.position_embedding_type == "rope" else None
        )
        self.embedding_multiplier = config.embedding_multiplier

    @paddle.jit.not_to_static
    def recompute_training_full(
        self,
        layer_module: nn.Layer,
        hidden_states: paddle.Tensor,
        attention_mask: paddle.Tensor | None,
        attn_mask_startend_row_indices: paddle.Tensor | None,
        position_ids: paddle.Tensor | None,
        position_embeddings: tuple[paddle.Tensor, paddle.Tensor] | None,
        past_key_values: Cache | None,
        use_cache: bool,
    ):
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)

            return custom_forward

        hidden_states = recompute(
            create_custom_forward(layer_module),
            hidden_states,
            attention_mask,
            attn_mask_startend_row_indices,
            position_ids,
            position_embeddings,
            past_key_values,
            use_cache,
        )
        return hidden_states

    def forward(
        self,
        input_ids: paddle.Tensor | None = None,
        attention_mask: paddle.Tensor | None = None,
        position_ids: paddle.Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: paddle.Tensor | None = None,
        attn_mask_startend_row_indices: paddle.Tensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = False,
    ):
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if not ((input_ids is None) ^ (inputs_embeds is None)):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids).astype(self.embed_tokens.weight.dtype)
        else:
            inputs_embeds = inputs_embeds * self.embedding_multiplier
        inputs_embeds = cast(paddle.Tensor, inputs_embeds)
        bsz, seq_length, _ = inputs_embeds.shape

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        kv_seq_len = past_key_values.get_seq_length() if past_key_values is not None else 0

        if position_ids is None:
            position_ids = (
                paddle.arange(kv_seq_len, seq_length + kv_seq_len, dtype=paddle.int64).unsqueeze(0).tile((bsz, 1))
            )

        if self.config.sequence_parallel:
            # [bs, seq_len, hidden] -> [bs * seq_len, hidden] -> [seq_len * bs / n, hidden]
            inputs_embeds = paddle.reshape_(inputs_embeds, [bsz * seq_length, self.hidden_size])
            inputs_embeds = ScatterOp.apply(inputs_embeds)

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "batch_size": bsz,
            "seq_length": seq_length,
            "cache_length": kv_seq_len,
            "attention_mask": attention_mask,
            "attn_mask_startend_row_indices": attn_mask_startend_row_indices,
            "prepare_decoder_attention_mask": self._prepare_decoder_attention_mask,
        }
        causal_mask, attn_mask_startend_row_indices = create_causal_mask_and_row_indices(**mask_kwargs)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids) if self.rotary_emb is not None else None
        all_hidden_states = [] if output_hidden_states else None

        hidden_states = inputs_embeds
        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            has_gradient = not hidden_states.stop_gradient
            if (
                self.config.recompute_granularity == "full"
                and self.config.recompute_method == "uniform"
                and self.config.recompute_num_layers == 1
                and has_gradient
            ):
                hidden_states = self.recompute_training_full(
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    attn_mask_startend_row_indices,
                    position_ids,
                    position_embeddings,
                    past_key_values,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    attn_mask_startend_row_indices=attn_mask_startend_row_indices,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                )
                hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple | list) else layer_outputs

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        all_hidden_states = tuple(all_hidden_states) if all_hidden_states else None

        if not return_dict:
            return tuple(
                output for output in (hidden_states, past_key_values, all_hidden_states) if output is not None
            )

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
        )


class GraniteMoeHybridForCausalLM(GraniteMoeHybridPretrainedModel):
    _keys_to_ignore_on_load_missing = [r"lm_head.weight"]

    def __init__(self, config: GraniteMoeHybridConfig):
        super().__init__(config)
        self.config = config
        self.model = GraniteMoeHybridModel(config)
        self.lm_head = GeneralLMHead(config)
        self.criterion = CriterionLayer(config)
        self.logits_scaling = config.logits_scaling
        self.tie_weights()

    def forward(
        self,
        input_ids: paddle.Tensor,
        position_ids: paddle.Tensor | None = None,
        attention_mask: paddle.Tensor | None = None,
        attn_mask_startend_row_indices: paddle.Tensor | None = None,
        inputs_embeds: paddle.Tensor | None = None,
        labels: paddle.Tensor | None = None,
        loss_mask: paddle.Tensor | None = None,
        use_cache: bool = False,
        past_key_values: Cache | None = None,
        output_hidden_states: bool | None = False,
        return_dict: bool = False,
        **kwargs,
    ):
        if kwargs.get("attn_mask_start_row_indices", None) is not None and attn_mask_startend_row_indices is None:
            attn_mask_startend_row_indices = kwargs.pop("attn_mask_start_row_indices")
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if attention_mask is not None and attention_mask.dtype != paddle.bool:
            attention_mask = paddle.cast(attention_mask, paddle.bool)

        if attn_mask_startend_row_indices is not None and attention_mask is not None:
            logger.warning(
                "You have provided both attn_mask_startend_row_indices and attention_mask. "
                "The attn_mask_startend_row_indices will be used."
            )
            attention_mask = None

        outputs = self.model(
            input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        if isinstance(logits, tuple):
            hidden_states, lm_head_weight, lm_head_bias, transpose_y = logits
            logits = (
                hidden_states / self.logits_scaling,
                lm_head_weight,
                None if lm_head_bias is None else lm_head_bias / self.logits_scaling,
                transpose_y,
            )
        else:
            logits = logits / self.logits_scaling

        loss = None
        if labels is not None:
            loss, _ = self.criterion(logits, labels, loss_mask=loss_mask)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class GraniteMoeHybridLMHeadPipe(LMHeadPipe):
    def forward(self, args):
        logits = super().forward(args)
        scaling = self.config.logits_scaling

        if isinstance(logits, tuple):
            hidden_states, weight, bias, transpose_y = logits
            return (
                hidden_states / scaling,
                weight,
                None if bias is None else bias / scaling,
                transpose_y,
            )

        return logits / scaling


class GraniteMoeHybridForCausalLMPipe(GeneralModelForCausalLMPipe):
    config_class = GraniteMoeHybridConfig
    _decoder_layer_cls = GraniteMoeHybridDecoderLayer
    _rotary_emb_cls = GraniteMoeHybridRotaryEmbedding
    _embed_cls = staticmethod(_create_granite_embedding)
    _lmhead_pipe_cls = GraniteMoeHybridLMHeadPipe
    _get_tensor_parallel_mappings = GraniteMoeHybridModel._get_tensor_parallel_mappings
    _init_weights = GraniteMoeHybridModel._init_weights
    _keep_in_fp32_modules = GraniteMoeHybridModel._keep_in_fp32_modules
    _tied_weights_keys = ["lm_head.weight"]
    transpose_weight_keys = GraniteMoeHybridModel.transpose_weight_keys
    _gen_aoa_config = GraniteMoeHybridForCausalLM._gen_aoa_config
    _gen_inv_aoa_config = GraniteMoeHybridForCausalLM._gen_inv_aoa_config

    def __init__(self, config: GraniteMoeHybridConfig, **kwargs):
        if config.get("apply_rope_fusion", False):
            raise ValueError("GraniteMoeHybridForCausalLMPipe does not support apply_rope_fusion.")
        super().__init__(config, **kwargs)


__all__ = [
    "GraniteMoeHybridDecoderLayer",
    "GraniteMoeHybridModel",
    "GraniteMoeHybridPretrainedModel",
    "GraniteMoeHybridForCausalLM",
    "GraniteMoeHybridForCausalLMPipe",
]
