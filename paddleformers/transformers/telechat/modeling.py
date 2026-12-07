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

import math
from functools import partial
from typing import Callable, Optional, Tuple, Union

import paddle
import paddle.nn.functional as F
from paddle import nn
from paddle.distributed.fleet.utils import recompute
from paddle.distributed.fleet.utils.sequence_parallel_utils import ScatterOp

from ...nn.attention.interface import ALL_ATTENTION_FUNCTIONS
from ...nn.criterion.interface import CriterionLayer
from ...nn.embedding import Embedding as GeneralEmbedding
from ...nn.linear import Linear as GeneralLinear
from ...nn.lm_head import LMHead as GeneralLMHead
from ...nn.mlp import MLP
from ...nn.norm import Norm as GeneralNorm
from ...nn.pp_model import GeneralModelForCausalLMPipe
from ..cache_utils import Cache, DynamicCache
from ..masking_utils import create_causal_mask_and_row_indices
from ..model_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ..model_utils import PretrainedModel, register_base_model
from .configuration import TelechatConfig


def rotate_half(x: paddle.Tensor) -> paddle.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return paddle.concat([-x2, x1], axis=-1)


def apply_rotary_pos_emb(
    q: paddle.Tensor,
    k: paddle.Tensor,
    cos: paddle.Tensor,
    sin: paddle.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[paddle.Tensor, paddle.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class TelechatEmbedding(nn.Layer):
    """Token embedding with the optional TeleChat embedding RMSNorm."""

    def __init__(self, config: TelechatConfig):
        super().__init__()
        self.word_embeddings = GeneralEmbedding.create(
            config=config,
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            padding_idx=config.pad_token_id,
        )
        self.embed_layernorm = (
            GeneralNorm.create(
                config=config,
                norm_type="rms_norm",
                hidden_size=config.hidden_size,
                has_bias=False,
                norm_eps=config.rms_norm_eps,
            )
            if config.embed_layernorm
            else None
        )

    @property
    def weight(self) -> paddle.Tensor:
        return self.word_embeddings.weight

    def forward(self, input_ids: paddle.Tensor) -> paddle.Tensor:
        hidden_states = self.word_embeddings(input_ids).astype(self.word_embeddings.weight.dtype)
        if self.embed_layernorm is not None:
            hidden_states = self.embed_layernorm(hidden_states)
        return hidden_states


class TelechatRotaryEmbedding(nn.Layer):
    """TeleChat NTK-aware RoPE.

    The NTK alpha and mscale depend on the total sequence length (including cached
    tokens), while the rotary angles are always taken from ``position_ids`` so that
    explicit offsets keep their original semantics.
    """

    def __init__(self, config: TelechatConfig):
        super().__init__()
        self.head_dim = config.hidden_size // config.n_head
        self.base = 10000.0
        self.base_seqlen = config.base_seqlen
        self.training_seqlen = config.training_seqlen

    def _get_mscale(self, scale: float = 1.0) -> float:
        if scale <= 1:
            return 1.0
        return 0.1 * math.log(scale) + 1.0

    def _get_ntk_alpha(self, true_seq_len: int) -> int:
        context_value = math.log(true_seq_len / self.base_seqlen, 2) + 1
        ntk_alpha = 2 ** math.ceil(context_value) - 1
        return max(ntk_alpha, 1)

    def forward(
        self,
        x: paddle.Tensor,
        position_ids: paddle.Tensor,
        seq_len: Optional[int] = None,
    ) -> Tuple[paddle.Tensor, paddle.Tensor]:
        # ``seq_len`` is a Python int to avoid a device-to-host synchronization in forward.
        if seq_len is None:
            seq_len = position_ids.shape[-1]
        seq_len = max(seq_len, self.training_seqlen)
        ntk_alpha = self._get_ntk_alpha(seq_len)
        mscale = self._get_mscale(seq_len / self.training_seqlen)
        base = self.base * ntk_alpha ** (self.head_dim / (self.head_dim - 2))
        inv_freq = 1.0 / (base ** (paddle.arange(0, self.head_dim, 2, dtype="float32") / self.head_dim))
        freqs = position_ids.astype("float32").unsqueeze(-1) * inv_freq.reshape([1, 1, -1])
        emb = paddle.concat((freqs, freqs), axis=-1)
        return (mscale * emb.cos()).astype(x.dtype), (mscale * emb.sin()).astype(x.dtype)


class TelechatAttention(nn.Layer):
    def __init__(self, config: TelechatConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if config.get("apply_rope_fusion", False):
            raise ValueError("TeleChat does not support apply_rope_fusion=True")
        self.head_dim = config.hidden_size // config.n_head
        if self.head_dim * config.n_head != config.hidden_size:
            raise ValueError("hidden_size must be divisible by n_head")
        if config.n_head % config.num_key_value_heads != 0:
            raise ValueError("n_head must be divisible by num_key_value_heads")

        self.num_heads = config.n_head
        self.num_key_value_heads = config.num_key_value_heads
        if config.tensor_model_parallel_size > 1:
            if self.num_heads % config.tensor_model_parallel_size != 0:
                raise ValueError("n_head must be divisible by tensor_model_parallel_size")
            if self.num_key_value_heads % config.tensor_model_parallel_size != 0:
                raise ValueError("num_key_value_heads must be divisible by tensor_model_parallel_size")
            self.num_heads = self.num_heads // config.tensor_model_parallel_size
            self.num_key_value_heads = self.num_key_value_heads // config.tensor_model_parallel_size
        self.num_key_value_groups = config.n_head // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout

        q_hidden_size = config.n_head * self.head_dim
        kv_hidden_size = config.num_key_value_heads * self.head_dim
        self.query = GeneralLinear.create(
            config.hidden_size,
            q_hidden_size,
            has_bias=False,
            config=config,
            tp_plan="colwise",
        )
        # TeleChat keeps K and V fused; the checkpoint layout is [kv_head, 2, head_dim].
        self.key_value = GeneralLinear.create(
            config.hidden_size,
            2 * kv_hidden_size,
            has_bias=False,
            config=config,
            tp_plan="colwise",
        )
        self.dense = GeneralLinear.create(
            q_hidden_size,
            config.hidden_size,
            has_bias=True,
            config=config,
            tp_plan="rowwise",
        )

    def forward(
        self,
        hidden_states: paddle.Tensor,
        attention_mask: Optional[paddle.Tensor] = None,
        attn_mask_startend_row_indices: Optional[paddle.Tensor] = None,
        position_ids: Optional[paddle.Tensor] = None,
        position_embeddings: Optional[Tuple[paddle.Tensor, paddle.Tensor]] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
    ) -> Tuple[paddle.Tensor, Optional[paddle.Tensor]]:
        del position_ids, use_cache
        if self.config.sequence_parallel:
            seq_len = self.config.max_sequence_length
            batch_size = hidden_states.shape[0] * self.config.tensor_model_parallel_size // seq_len
        else:
            batch_size, seq_len = hidden_states.shape[:2]

        query_states = (
            self.query(hidden_states)
            .reshape([batch_size, seq_len, self.num_heads, self.head_dim])
            .transpose([0, 2, 1, 3])
        )
        key_value_states = self.key_value(hidden_states).reshape(
            [batch_size, seq_len, self.num_key_value_heads, 2, self.head_dim]
        )
        key_states = key_value_states[:, :, :, 0, :].transpose([0, 2, 1, 3])
        value_states = key_value_states[:, :, :, 1, :].transpose([0, 2, 1, 3])

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        # GQA is handled by the attention backends (repeat_kv in eager, enable_gqa in sdpa).
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query=query_states,
            key=key_states,
            value=value_states,
            attention_mask=attention_mask,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
        )
        if self.config.sequence_parallel:
            attn_output = attn_output.reshape([-1, attn_output.shape[-1]])
        attn_output = self.dense(attn_output)
        return attn_output, attn_weights


class TelechatMLP(MLP):
    """SwiGLU MLP with the TeleChat checkpoint bias on down_proj only."""

    def __init__(self, config: TelechatConfig):
        super().__init__(config, has_bias=False)
        self.down_proj = GeneralLinear.create(
            config.intermediate_size,
            config.hidden_size,
            has_bias=True,
            config=config,
            tp_plan="rowwise",
        )


class TelechatDecoderLayer(nn.Layer):
    def __init__(self, config: TelechatConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.self_attention = TelechatAttention(config, layer_idx)
        self.mlp = TelechatMLP(config)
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
        self.apply_residual_connection_post_layernorm = config.apply_residual_connection_post_layernorm
        self.hidden_dropout = config.hidden_dropout

    def forward(
        self,
        hidden_states: paddle.Tensor,
        attention_mask: Optional[paddle.Tensor] = None,
        attn_mask_startend_row_indices: Optional[paddle.Tensor] = None,
        position_ids: Optional[paddle.Tensor] = None,
        position_embeddings: Optional[Tuple[paddle.Tensor, paddle.Tensor]] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
    ) -> paddle.Tensor:
        residual = hidden_states
        layernorm_output = self.input_layernorm(hidden_states)
        if self.apply_residual_connection_post_layernorm:
            residual = layernorm_output
        attention_output, _ = self.self_attention(
            hidden_states=layernorm_output,
            attention_mask=attention_mask,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        attention_output = F.dropout(attention_output, p=self.hidden_dropout, training=self.training)
        hidden_states = residual + attention_output

        residual = hidden_states
        layernorm_output = self.post_attention_layernorm(hidden_states)
        if self.apply_residual_connection_post_layernorm:
            residual = layernorm_output
        mlp_output = F.dropout(self.mlp(layernorm_output), p=self.hidden_dropout, training=self.training)
        return residual + mlp_output


class TelechatPretrainedModel(PretrainedModel):
    config_class = TelechatConfig
    base_model_prefix = "model"
    _no_split_modules = ["TelechatDecoderLayer"]
    transpose_weight_keys = ["query", "key_value", "dense", "gate_proj", "up_proj", "down_proj"]

    @classmethod
    def _get_tensor_parallel_mappings(cls, config: TelechatConfig, is_split: bool = True):
        from ..conversion_utils import split_or_merge_func

        fn = split_or_merge_func(
            is_split=is_split,
            tensor_model_parallel_size=config.tensor_model_parallel_size,
            tensor_parallel_rank=config.tensor_parallel_rank,
            num_attention_heads=config.n_head,
        )

        actions = {
            "embed_tokens.word_embeddings.weight": partial(fn, is_column=False),
            "lm_head.weight": partial(fn, is_column=False),
        }
        for layer_idx in range(config.n_layer):
            layer_prefix = f"layers.{layer_idx}"
            actions[f"{layer_prefix}.self_attention.query.weight"] = partial(fn, is_column=True)
            actions[f"{layer_prefix}.self_attention.key_value.weight"] = partial(fn, is_column=True)
            actions[f"{layer_prefix}.self_attention.dense.weight"] = partial(fn, is_column=False)
            actions[f"{layer_prefix}.mlp.gate_proj.weight"] = partial(fn, is_column=True)
            actions[f"{layer_prefix}.mlp.up_proj.weight"] = partial(fn, is_column=True)
            actions[f"{layer_prefix}.mlp.down_proj.weight"] = partial(fn, is_column=False)
        return actions

    @classmethod
    def _gen_aoa_config(cls, config: TelechatConfig):
        prefix = "" if cls == cls.base_model_class else "model."
        statements = [
            f"transformer.word_embeddings.weight -> {prefix}embed_tokens.word_embeddings.weight",
            f"transformer.ln_f.weight -> {prefix}norm.weight",
            f"transformer.h.$LAYER_ID.input_layernorm.weight -> {prefix}layers.$LAYER_ID.input_layernorm.weight",
            f"transformer.h.$LAYER_ID.post_attention_layernorm.weight -> {prefix}layers.$LAYER_ID.post_attention_layernorm.weight",
        ]
        if config.embed_layernorm:
            statements.append(
                f"transformer.word_embeddings_layernorm.weight -> {prefix}embed_tokens.embed_layernorm.weight"
            )
        for proj_name in ("query", "key_value", "dense"):
            statements.append(
                f"transformer.h.$LAYER_ID.self_attention.{proj_name}.weight^T -> "
                f"{prefix}layers.$LAYER_ID.self_attention.{proj_name}.weight"
            )
        statements.append(
            f"transformer.h.$LAYER_ID.self_attention.dense.bias -> "
            f"{prefix}layers.$LAYER_ID.self_attention.dense.bias"
        )
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            statements.append(
                f"transformer.h.$LAYER_ID.mlp.{proj_name}.weight^T -> "
                f"{prefix}layers.$LAYER_ID.mlp.{proj_name}.weight"
            )
        statements.append(f"transformer.h.$LAYER_ID.mlp.down_proj.bias -> {prefix}layers.$LAYER_ID.mlp.down_proj.bias")
        if cls != cls.base_model_class:
            if config.tie_word_embeddings:
                statements.append("transformer.word_embeddings.weight -> lm_head.weight")
            else:
                statements.append("lm_head.weight -> lm_head.weight")
        return {"aoa_statements": statements}

    @classmethod
    def _gen_inv_aoa_config(cls, config: TelechatConfig):
        prefix = "" if cls == cls.base_model_class else "model."
        statements = [
            f"{prefix}embed_tokens.word_embeddings.weight -> transformer.word_embeddings.weight",
            f"{prefix}norm.weight -> transformer.ln_f.weight",
            f"{prefix}layers.$LAYER_ID.input_layernorm.weight -> transformer.h.$LAYER_ID.input_layernorm.weight",
            f"{prefix}layers.$LAYER_ID.post_attention_layernorm.weight -> transformer.h.$LAYER_ID.post_attention_layernorm.weight",
        ]
        if config.embed_layernorm:
            statements.append(
                f"{prefix}embed_tokens.embed_layernorm.weight -> transformer.word_embeddings_layernorm.weight"
            )
        for proj_name in ("query", "key_value", "dense"):
            statements.append(
                f"{prefix}layers.$LAYER_ID.self_attention.{proj_name}.weight^T -> "
                f"transformer.h.$LAYER_ID.self_attention.{proj_name}.weight"
            )
        statements.append(
            f"{prefix}layers.$LAYER_ID.self_attention.dense.bias -> "
            f"transformer.h.$LAYER_ID.self_attention.dense.bias"
        )
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            statements.append(
                f"{prefix}layers.$LAYER_ID.mlp.{proj_name}.weight^T -> transformer.h.$LAYER_ID.mlp.{proj_name}.weight"
            )
        statements.append(f"{prefix}layers.$LAYER_ID.mlp.down_proj.bias -> transformer.h.$LAYER_ID.mlp.down_proj.bias")
        if not config.tie_word_embeddings and cls != cls.base_model_class:
            statements.append("lm_head.weight -> lm_head.weight")
        return {"aoa_statements": statements}

    def _init_weights(self, layer):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            layer.weight.set_value(paddle.normal(0.0, self.config.initializer_range, layer.weight.shape))
            if getattr(layer, "bias", None) is not None:
                layer.bias.set_value(paddle.zeros_like(layer.bias))


@register_base_model
class TelechatModel(TelechatPretrainedModel):
    def __init__(self, config: TelechatConfig):
        super().__init__(config)
        self.embed_tokens = TelechatEmbedding(config)
        self.layers = nn.LayerList([TelechatDecoderLayer(config, i) for i in range(config.n_layer)])
        self.norm = GeneralNorm.create(
            config=config,
            norm_type="rms_norm",
            hidden_size=config.hidden_size,
            has_bias=False,
            norm_eps=config.rms_norm_eps,
            input_is_parallel=config.sequence_parallel,
        )
        self.rotary_emb = TelechatRotaryEmbedding(config)

    def get_input_embeddings(self):
        return self.embed_tokens.word_embeddings

    def set_input_embeddings(self, value):
        self.embed_tokens.word_embeddings = value

    def forward(
        self,
        input_ids: Optional[paddle.Tensor] = None,
        attention_mask: Optional[paddle.Tensor] = None,
        position_ids: Optional[paddle.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[paddle.Tensor] = None,
        attn_mask_startend_row_indices: Optional[paddle.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        use_cache = self.config.use_cache if use_cache is None else use_cache
        output_hidden_states = (
            self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        )
        return_dict = self.config.use_return_dict if return_dict is None else return_dict

        if not ((input_ids is None) ^ (inputs_embeds is None)):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            batch_size, seq_length = input_ids.shape
            inputs_embeds = self.embed_tokens(input_ids)
        else:
            batch_size, seq_length = inputs_embeds.shape[:2]
            inputs_embeds = inputs_embeds.astype(self.embed_tokens.weight.dtype)
            if self.embed_tokens.embed_layernorm is not None:
                inputs_embeds = self.embed_tokens.embed_layernorm(inputs_embeds)

        if self.config.sequence_parallel:
            inputs_embeds = inputs_embeds.reshape([-1, inputs_embeds.shape[-1]])
            inputs_embeds = ScatterOp.apply(inputs_embeds)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        cache_length = past_key_values.get_seq_length() if past_key_values is not None else 0

        if position_ids is None:
            position_ids = (
                paddle.arange(cache_length, cache_length + seq_length, dtype="int64")
                .unsqueeze(0)
                .expand([batch_size, seq_length])
            )

        causal_mask, attn_mask_startend_row_indices = create_causal_mask_and_row_indices(
            config=self.config,
            inputs_embeds=inputs_embeds,
            batch_size=batch_size,
            seq_length=seq_length,
            cache_length=cache_length,
            attention_mask=attention_mask,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            prepare_decoder_attention_mask=self._prepare_decoder_attention_mask,
        )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids, seq_len=cache_length + seq_length)

        hidden_states = inputs_embeds
        all_hidden_states = [] if output_hidden_states else None
        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            has_gradient = not hidden_states.stop_gradient
            if (
                self.config.recompute_granularity == "full"
                and self.config.recompute_method == "uniform"
                and self.config.recompute_num_layers == 1
                and has_gradient
            ):
                layer_outputs = self.recompute_training(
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
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, (tuple, list)) else layer_outputs

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
            all_hidden_states = tuple(all_hidden_states)

        if not return_dict:
            outputs = [hidden_states]
            if past_key_values is not None:
                outputs.append(past_key_values)
            if output_hidden_states:
                outputs.append(all_hidden_states)
            return tuple(outputs)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
        )

    @paddle.jit.not_to_static
    def recompute_training(
        self,
        layer_module: nn.Layer,
        hidden_states: paddle.Tensor,
        attention_mask: Optional[paddle.Tensor],
        attn_mask_startend_row_indices: Optional[paddle.Tensor],
        position_ids: paddle.Tensor,
        position_embeddings: Tuple[paddle.Tensor, paddle.Tensor],
        past_key_values: Optional[Cache],
        use_cache: bool,
    ) -> paddle.Tensor:
        cos, sin = position_embeddings
        position_embeddings = (cos.clone(), sin.clone())
        return recompute(
            layer_module,
            hidden_states,
            attention_mask,
            attn_mask_startend_row_indices,
            position_ids,
            position_embeddings,
            past_key_values,
            use_cache,
            use_reentrant=self.config.recompute_use_reentrant,
        )


class TelechatForCausalLM(TelechatPretrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: TelechatConfig):
        super().__init__(config)
        self.model = TelechatModel(config)
        self.lm_head = GeneralLMHead(config)
        self.criterion = CriterionLayer(config)
        self.tie_weights()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def forward(
        self,
        input_ids: Optional[paddle.Tensor] = None,
        position_ids: Optional[paddle.Tensor] = None,
        attention_mask: Optional[paddle.Tensor] = None,
        attn_mask_startend_row_indices: Optional[paddle.Tensor] = None,
        inputs_embeds: Optional[paddle.Tensor] = None,
        labels: Optional[paddle.Tensor] = None,
        loss_mask: Optional[paddle.Tensor] = None,
        use_cache: bool = False,
        past_key_values: Optional[Cache] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        if kwargs.get("attn_mask_start_row_indices", None) is not None and attn_mask_startend_row_indices is None:
            attn_mask_startend_row_indices = kwargs.pop("attn_mask_start_row_indices")
        if attention_mask is not None and attention_mask.dtype != paddle.bool:
            attention_mask = paddle.cast(attention_mask, paddle.bool)
        return_dict = self.config.use_return_dict if return_dict is None else return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        logits = self.lm_head(outputs[0])

        loss = None
        if labels is not None:
            loss, _ = self.criterion(logits, labels, loss_mask)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        model_inputs = (
            {"inputs_embeds": inputs_embeds}
            if inputs_embeds is not None and past_key_values is None
            else {"input_ids": input_ids}
        )
        model_inputs.update(
            {
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs


class TelechatForCausalLMPipe(GeneralModelForCausalLMPipe):
    config_class = TelechatConfig
    _decoder_layer_cls = TelechatDecoderLayer
    _rotary_emb_cls = TelechatRotaryEmbedding
    _embed_cls = TelechatEmbedding
    _get_tensor_parallel_mappings = TelechatModel._get_tensor_parallel_mappings
    _init_weights = TelechatModel._init_weights
    transpose_weight_keys = TelechatModel.transpose_weight_keys
    _gen_aoa_config = TelechatForCausalLM._gen_aoa_config
    _gen_inv_aoa_config = TelechatForCausalLM._gen_inv_aoa_config


__all__ = [
    "TelechatAttention",
    "TelechatDecoderLayer",
    "TelechatEmbedding",
    "TelechatForCausalLM",
    "TelechatForCausalLMPipe",
    "TelechatMLP",
    "TelechatModel",
    "TelechatPretrainedModel",
    "TelechatRotaryEmbedding",
]
