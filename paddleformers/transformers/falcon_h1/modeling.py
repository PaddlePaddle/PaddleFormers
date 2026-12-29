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
"""Paddle Falcon-H1: parallel Mamba2 and grouped-query attention."""

from __future__ import annotations

import paddle
import paddle.nn.functional as F
from paddle import nn
from paddle.distributed.fleet.utils import recompute

from ...nn.activation import ACT2FN
from ...nn.attention.interface import ALL_ATTENTION_FUNCTIONS
from ...nn.criterion.interface import CriterionLayer
from ...nn.embedding import Embedding as GeneralEmbedding
from ...nn.linear import Linear as GeneralLinear
from ...nn.lm_head import LMHead as GeneralLMHead
from ...nn.mlp import MLP
from ...nn.norm import Norm as GeneralNorm
from ...utils.log import logger
from ..cache_utils import DynamicCache
from ..masking_utils import create_causal_mask_and_row_indices
from ..model_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ..model_utils import PretrainedModel, register_base_model
from ..qwen2.modeling import Qwen2RotaryEmbedding, apply_rotary_pos_emb
from .configuration import FalconH1Config

__all__ = ["FalconH1PretrainedModel", "FalconH1Model", "FalconH1ForCausalLM", "FalconH1Cache"]


class FalconH1Cache(DynamicCache):
    """Standard attention cache with per-layer convolution and Mamba2 states."""

    is_compileable = False

    def __init__(self, config):
        super().__init__(config=config)
        self.conv_states = [None] * config.num_hidden_layers
        self.ssm_states = [None] * config.num_hidden_layers

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        for i, conv in enumerate(self.conv_states):
            if conv is not None:
                self.conv_states[i] = conv.index_select(beam_idx, axis=0)
                self.ssm_states[i] = self.ssm_states[i].index_select(beam_idx, axis=0)

    def reset(self):
        self.layers = [type(layer)() for layer in self.layers]
        self.conv_states = [None] * len(self.conv_states)
        self.ssm_states = [None] * len(self.ssm_states)

    def crop(self, max_length):
        raise NotImplementedError("Falcon-H1 recurrent states cannot be cropped; recompute the retained prefix")

    def batch_repeat_interleave(self, repeats):
        super().batch_repeat_interleave(repeats)
        for i, conv in enumerate(self.conv_states):
            if conv is not None:
                self.conv_states[i] = conv.repeat_interleave(repeats, axis=0)
                self.ssm_states[i] = self.ssm_states[i].repeat_interleave(repeats, axis=0)

    def batch_select_indices(self, indices):
        super().batch_select_indices(indices)
        for i, conv in enumerate(self.conv_states):
            if conv is not None:
                self.conv_states[i] = conv[indices]
                self.ssm_states[i] = self.ssm_states[i][indices]


class FalconH1Attention(nn.Layer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        for name, heads in (
            ("q_proj", self.num_heads),
            ("k_proj", self.num_key_value_heads),
            ("v_proj", self.num_key_value_heads),
        ):
            setattr(
                self,
                name,
                GeneralLinear.create(
                    config.hidden_size, heads * self.head_dim, has_bias=config.attention_bias, config=config
                ),
            )
        self.o_proj = GeneralLinear.create(
            self.num_heads * self.head_dim,
            config.hidden_size,
            has_bias=config.attention_bias,
            config=config,
            tp_plan="rowwise",
        )

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        output_attentions=False,
        attn_mask_startend_row_indices=None,
    ):
        shape = [hidden_states.shape[0], hidden_states.shape[1], -1, self.head_dim]
        query = self.q_proj(hidden_states).reshape(shape).transpose([0, 2, 1, 3])
        key = self.k_proj(hidden_states).reshape(shape).transpose([0, 2, 1, 3]) * self.config.key_multiplier
        value = self.v_proj(hidden_states).reshape(shape).transpose([0, 2, 1, 3])
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, self.layer_idx)
        implementation = self.config._attn_implementation
        if output_attentions:
            implementation = "eager"
        output, weights = ALL_ATTENTION_FUNCTIONS[implementation](
            self,
            query=query,
            key=key,
            value=value,
            attention_mask=attention_mask,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
        )
        return self.o_proj(output), weights if output_attentions else None


def _segment_sum(x):
    """Stable exclusive segment sums, as in the reference Mamba2 SSD algorithm."""
    length = x.shape[-1]
    strict_lower = paddle.tril(paddle.ones([length, length], dtype="bool"), diagonal=-1)
    x = paddle.where(strict_lower, x.unsqueeze(-1).expand([*x.shape, length]), paddle.zeros([], x.dtype))
    # Scan the innermost axis: CINN's non-innermost cumsum can produce
    # incorrect segment sums at the checkpoint's 128-token chunk size.
    axes = list(range(x.ndim))
    axes[-2], axes[-1] = axes[-1], axes[-2]
    summed = paddle.cumsum(x.transpose(axes), axis=-1).transpose(axes)
    lower = paddle.tril(paddle.ones([length, length], dtype="bool"))
    return paddle.where(lower, summed, paddle.full([], -float("inf"), x.dtype))


def _ssd_scan(x, dt, a, b, c, chunk_size, initial_state=None):
    """Chunked state-space duality scan, with FP32 states and bounded chunks.

    ``x`` is [batch, time, heads, head_dim]; ``b`` and ``c`` already have
    one entry per head. The scan returns outputs and the final recurrent state.
    Contractions avoid materializing the reference's time x time x state array.
    """
    batch, length, heads, width = x.shape
    state_width = b.shape[-1]
    # Short prompts need no padding to the checkpoint's maximum chunk size.
    chunk_size = min(chunk_size, length)
    padding = (-length) % chunk_size

    def chunks(tensor):
        if padding:
            tensor = paddle.concat([tensor, paddle.zeros([batch, padding, *tensor.shape[2:]], tensor.dtype)], axis=1)
        return tensor.reshape([batch, -1, chunk_size, *tensor.shape[2:]])

    x = chunks(x.float() * dt.float().unsqueeze(-1))
    a = chunks(dt.float() * a).transpose([0, 3, 1, 2])
    b, c = chunks(b.float()), chunks(c.float())
    a_cumsum = paddle.cumsum(a, axis=-1)
    decay = paddle.exp(_segment_sum(a)).transpose([0, 2, 1, 3, 4])
    cb = paddle.einsum("bclhn,bcshn->bchls", c, b)
    diagonal = paddle.einsum("bchls,bcshd->bclhd", cb * decay, x)
    end_decay = paddle.exp(a_cumsum[..., -1:] - a_cumsum).transpose([0, 2, 3, 1])
    states = paddle.einsum("bclhn,bclhd->bchdn", b * end_decay.unsqueeze(-1), x)
    if initial_state is None:
        initial_state = paddle.zeros([batch, heads, width, state_width], dtype="float32")
    states = paddle.concat([initial_state.float().unsqueeze(1), states], axis=1)
    chunk_decay = paddle.exp(_segment_sum(F.pad(a_cumsum[..., -1], [1, 0])))
    states = paddle.einsum("bhij,bjhdn->bihdn", chunk_decay, states)
    off_diagonal = paddle.einsum("bclhn,bchdn->bclhd", c, states[:, :-1])
    off_diagonal = off_diagonal * paddle.exp(a_cumsum).transpose([0, 2, 3, 1]).unsqueeze(-1)
    y = (diagonal + off_diagonal).reshape([batch, -1, heads, width])[:, :length]
    return y, states[:, -1]


class FalconH1RMSNormGated(nn.Layer):
    """Grouped gated RMS normalization for checkpoints enabling Mamba RMSNorm."""

    def __init__(self, config, width):
        super().__init__()
        self.weight = self.create_parameter([width], default_initializer=nn.initializer.Constant(1.0))
        self.groups = config.mamba_n_groups
        self.eps = config.rms_norm_eps
        self.norm_before_gate = config.mamba_norm_before_gate

    def forward(self, x, gate):
        dtype = x.dtype
        x, gate = x.float(), F.silu(gate.float())
        if not self.norm_before_gate:
            x = x * gate
        shape = x.shape
        x = x.reshape([*shape[:-1], self.groups, shape[-1] // self.groups])
        x = x * paddle.rsqrt(x.square().mean(axis=-1, keepdim=True) + self.eps)
        x = x.reshape(shape) * self.weight.float()
        return (x * gate if self.norm_before_gate else x).astype(dtype)


class FalconH1Mixer(nn.Layer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.width = (
            int(config.hidden_size * config.mamba_expand) if config.mamba_d_ssm is None else config.mamba_d_ssm
        )
        self.heads = config.mamba_n_heads
        self.head_dim = config.mamba_d_head
        self.groups = config.mamba_n_groups
        self.state_size = config.mamba_d_state
        self.conv_size = config.mamba_d_conv
        self.conv_dim = self.width + 2 * self.groups * self.state_size
        self.in_proj = GeneralLinear.create(
            config.hidden_size, self.width + self.conv_dim + self.heads, has_bias=config.mamba_proj_bias, config=config
        )
        self.conv1d = nn.Conv1D(
            self.conv_dim, self.conv_dim, self.conv_size, groups=self.conv_dim, bias_attr=config.mamba_conv_bias
        )
        self.out_proj = GeneralLinear.create(
            self.width, config.hidden_size, has_bias=config.projectors_bias, config=config, tp_plan="rowwise"
        )
        self.dt_bias = self.create_parameter([self.heads], default_initializer=nn.initializer.Constant(1.0))
        self.A_log = self.create_parameter(
            [self.heads],
            default_initializer=nn.initializer.Assign(paddle.log(paddle.arange(1, self.heads + 1, dtype="float32"))),
        )
        self.D = self.create_parameter([self.heads], default_initializer=nn.initializer.Constant(1.0))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True
        if config.mamba_rms_norm:
            self.norm = FalconH1RMSNormGated(config, self.width)
        sizes = [self.width, self.width, self.groups * self.state_size, self.groups * self.state_size, self.heads]
        self.register_buffer(
            "mup_vector",
            paddle.concat(
                [
                    paddle.full([size], multiplier, dtype="float32")
                    for size, multiplier in zip(sizes, config.ssm_multipliers)
                ]
            ).reshape([1, 1, -1]),
            persistable=False,
        )

    def forward(self, hidden_states, cache=None, attention_mask=None):
        batch, length, _ = hidden_states.shape
        dtype = hidden_states.dtype
        # Match the reference's padding convention in a multi-example prefill.
        mask = attention_mask if attention_mask is not None and batch > 1 and length > 1 else None
        if mask is not None:
            hidden_states = hidden_states * mask[:, -length:].unsqueeze(-1).astype(dtype)
        projected = self.in_proj(hidden_states * self.config.ssm_in_multiplier)
        projected = projected * self.mup_vector.astype(projected.dtype)
        gate, xbc, dt = paddle.split(projected, [self.width, self.conv_dim, self.heads], axis=-1)
        xbc = xbc.transpose([0, 2, 1])
        previous_conv = cache.conv_states[self.layer_idx] if cache is not None else None
        if previous_conv is None:
            history = paddle.zeros([batch, self.conv_dim, self.conv_size - 1], dtype=dtype)
        else:
            history = previous_conv[..., 1:]
        conv_input = paddle.concat([history, xbc], axis=-1)
        if cache is not None:
            saved_conv = paddle.concat([paddle.zeros([batch, self.conv_dim, 1], dtype=dtype), conv_input], axis=-1)
            cache.conv_states[self.layer_idx] = saved_conv[..., -self.conv_size :]
        xbc = ACT2FN[self.config.hidden_act](self.conv1d(conv_input)).transpose([0, 2, 1])
        if mask is not None:
            xbc = xbc * mask[:, -length:].unsqueeze(-1).astype(dtype)
        x, b, c = paddle.split(
            xbc, [self.width, self.groups * self.state_size, self.groups * self.state_size], axis=-1
        )
        x = x.reshape([batch, length, self.heads, self.head_dim])
        b = b.reshape([batch, length, self.groups, self.state_size]).repeat_interleave(
            self.heads // self.groups, axis=2
        )
        c = c.reshape([batch, length, self.groups, self.state_size]).repeat_interleave(
            self.heads // self.groups, axis=2
        )
        dt = F.softplus(dt + self.dt_bias)
        initial_state = cache.ssm_states[self.layer_idx] if cache is not None else None
        y, state = _ssd_scan(x, dt, -paddle.exp(self.A_log.float()), b, c, self.config.mamba_chunk_size, initial_state)
        if cache is not None:
            cache.ssm_states[self.layer_idx] = state.astype(dtype)
        y = (y + x.float() * self.D.float().reshape([1, 1, -1, 1])).reshape([batch, length, self.width])
        y = self.norm(y, gate) if self.config.mamba_rms_norm else y * F.silu(gate)
        return self.out_proj(y.astype(dtype))


class FalconH1MLP(MLP):
    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x) * self.config.mlp_multipliers[0])
        return self.down_proj(self.up_proj(x) * gate) * self.config.mlp_multipliers[1]

    def __init__(self, config):
        super().__init__(config)
        self.config = config


class FalconH1DecoderLayer(nn.Layer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.self_attn = FalconH1Attention(config, layer_idx)
        self.mamba = FalconH1Mixer(config, layer_idx)
        self.feed_forward = FalconH1MLP(config)
        self.input_layernorm = GeneralNorm.create(config, norm_type="rms_norm")
        self.pre_ff_layernorm = GeneralNorm.create(config, norm_type="rms_norm")

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        mamba_mask=None,
        past_key_values=None,
        output_attentions=False,
        attn_mask_startend_row_indices=None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        ssm_output = self.mamba(hidden_states, past_key_values, mamba_mask)
        attn_output, weights = self.self_attn(
            hidden_states * self.config.attention_in_multiplier,
            position_embeddings,
            attention_mask,
            past_key_values,
            output_attentions,
            attn_mask_startend_row_indices,
        )
        hidden_states = residual + (
            ssm_output * self.config.ssm_out_multiplier + attn_output * self.config.attention_out_multiplier
        )
        return hidden_states + self.feed_forward(self.pre_ff_layernorm(hidden_states)), weights


class FalconH1PretrainedModel(PretrainedModel):
    config_class = FalconH1Config
    base_model_prefix = "model"
    transpose_weight_keys = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    @classmethod
    def _gen_aoa_config(cls, config):
        prefix = "" if cls == cls.base_model_class else "model."
        rules = [f"model.{name}.weight -> {prefix}{name}.weight" for name in ("embed_tokens", "final_layernorm")]
        same = [
            "input_layernorm.weight",
            "pre_ff_layernorm.weight",
            "mamba.conv1d.weight",
            "mamba.A_log",
            "mamba.D",
            "mamba.dt_bias",
        ]
        if config.mamba_conv_bias:
            same.append("mamba.conv1d.bias")
        if config.mamba_rms_norm:
            same.append("mamba.norm.weight")
        linear = [f"self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
        linear += [f"feed_forward.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
        linear += ["mamba.in_proj", "mamba.out_proj"]
        for name in linear:
            rules.append(f"model.layers.$LAYER_ID.{name}.weight^T -> {prefix}layers.$LAYER_ID.{name}.weight")
            bias = (
                (name.startswith("self_attn.") and config.attention_bias)
                or (name.startswith("feed_forward.") and config.mlp_bias)
                or (name == "mamba.in_proj" and config.mamba_proj_bias)
                or (name == "mamba.out_proj" and config.projectors_bias)
            )
            if bias:
                same.append(name + ".bias")
        rules += [f"model.layers.$LAYER_ID.{name} -> {prefix}layers.$LAYER_ID.{name}" for name in same]
        if cls != cls.base_model_class:
            source = "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight"
            rules.append(f"{source} -> lm_head.weight")
        return {"aoa_statements": rules}

    def _init_weights(self, layer):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            nn.initializer.Normal(std=self.config.initializer_range)(layer.weight)
            if getattr(layer, "bias", None) is not None:
                nn.initializer.Constant(0.0)(layer.bias)


@register_base_model
class FalconH1Model(FalconH1PretrainedModel):
    def __init__(self, config):
        super().__init__(config)
        if config.tensor_model_parallel_size > 1 or config.sequence_parallel:
            raise NotImplementedError(
                "Falcon-H1 currently requires tensor_model_parallel_size=1 and sequence_parallel=False"
            )
        self.embed_tokens = GeneralEmbedding.create(
            config=config, num_embeddings=config.vocab_size, embedding_dim=config.hidden_size
        )
        self.layers = nn.LayerList([FalconH1DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.final_layernorm = GeneralNorm.create(config, norm_type="rms_norm")
        self.rotary_emb = Qwen2RotaryEmbedding(config)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        return_dict=None,
        output_hidden_states=None,
        output_attentions=None,
        attn_mask_startend_row_indices=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if attn_mask_startend_row_indices is not None:
            raise NotImplementedError(
                "Packed attention indices do not reset Falcon-H1 recurrent states; "
                "set use_attn_mask_startend_row_indices: false and packing: false"
            )
        if attention_mask is not None and attention_mask.ndim == 4:
            # The standard training collator supplies a binary causal mask.
            # A packed block mask would isolate attention but leak Mamba state.
            if attention_mask.shape[1] != 1 or attention_mask.shape[2] != attention_mask.shape[3]:
                raise ValueError("A 4D Falcon-H1 training mask must have shape [batch, 1, time, time]")
            if past_key_values is not None:
                raise ValueError("Use a 2D padding mask with cached Falcon-H1 decoding")
            allowed = attention_mask.astype("bool")
            padding = paddle.diagonal(allowed[:, 0], axis1=-2, axis2=-1)
            causal = paddle.tril(paddle.ones(attention_mask.shape[-2:], dtype="bool"))
            expected = causal & padding[:, None, :, None] & padding[:, None, None, :]
            if not paddle.all((attention_mask == 0) | (attention_mask == 1)) or not paddle.equal_all(
                allowed, expected
            ):
                raise ValueError(
                    "Falcon-H1 requires an unpacked binary causal mask; packed masks cannot isolate Mamba2 state"
                )
            attention_mask = padding
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError("Falcon-H1 expects a 2D padding mask or an unpacked 4D binary causal mask")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
        output_hidden_states = (
            self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        )
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        if self.training and self.config.recompute_granularity == "full" and use_cache:
            logger.warning_once("Disabling cache while recomputing Falcon-H1 training layers")
            use_cache = False
        if not use_cache and past_key_values is not None:
            raise ValueError("past_key_values requires use_cache=True")
        if use_cache and past_key_values is None:
            past_key_values = FalconH1Cache(self.config)
        if past_key_values is not None and not isinstance(past_key_values, FalconH1Cache):
            raise TypeError("Falcon-H1 requires FalconH1Cache, which stores attention and recurrent states")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids) * self.config.embedding_multiplier
        batch, length, _ = inputs_embeds.shape
        cache_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            position_ids = paddle.arange(cache_length, cache_length + length, dtype="int64").expand([batch, length])
        # Attention probabilities require a dense causal mask even with an SDPA config.
        mask_config = self.config
        if output_attentions and self.config._attn_implementation != "eager":
            from copy import copy

            mask_config = copy(self.config)
            mask_config._attn_implementation = "eager"
        causal_mask, row_indices = create_causal_mask_and_row_indices(
            config=mask_config,
            inputs_embeds=inputs_embeds,
            batch_size=batch,
            seq_length=length,
            cache_length=cache_length,
            attention_mask=attention_mask,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            prepare_decoder_attention_mask=self._prepare_decoder_attention_mask,
        )
        mamba_mask = attention_mask if cache_length == 0 else None
        hidden_states = inputs_embeds
        embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_history = () if output_hidden_states else None
        attentions = () if output_attentions else None
        for layer in self.layers:
            if output_hidden_states:
                hidden_history += (hidden_states,)
            if self.training and self.config.recompute_granularity == "full" and not hidden_states.stop_gradient:
                hidden_states, weights = recompute(
                    layer,
                    hidden_states,
                    embeddings,
                    causal_mask,
                    mamba_mask,
                    past_key_values,
                    output_attentions,
                    row_indices,
                    use_reentrant=False,
                )
            else:
                hidden_states, weights = layer(
                    hidden_states, embeddings, causal_mask, mamba_mask, past_key_values, output_attentions, row_indices
                )
            if output_attentions:
                attentions += (weights,)
        hidden_states = self.final_layernorm(hidden_states)
        if output_hidden_states:
            hidden_history += (hidden_states,)
        output = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=hidden_history,
            attentions=attentions,
        )
        return output if return_dict else output.to_tuple()


class FalconH1ForCausalLM(FalconH1PretrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = FalconH1Model(config)
        self.lm_head = GeneralLMHead(config)
        self.criterion = CriterionLayer(config)
        self.tie_weights()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        loss_mask=None,
        use_cache=None,
        return_dict=None,
        output_hidden_states=None,
        output_attentions=None,
        logits_to_keep=0,
        attn_mask_startend_row_indices=None,
        **kwargs
    ):
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
        if labels is not None and logits_to_keep != 0:
            raise ValueError("Training with labels requires logits_to_keep=0")
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
        )
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(outputs.last_hidden_state[:, indices])
        if isinstance(logits, tuple):
            raise NotImplementedError(
                "Falcon-H1 MuP output scaling currently requires use_fused_head_and_loss_fn=False"
            )
        logits = logits * self.config.lm_head_multiplier
        loss = None
        if labels is not None:
            # PaddleFormers' collator supplies next-token labels, already shifted.
            loss, _ = self.criterion(logits, labels, loss_mask=loss_mask)
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
        return output if return_dict else output.to_tuple()
