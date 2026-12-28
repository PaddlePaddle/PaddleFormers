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

"""Paddle Janus multimodal model (native Hugging Face layout)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import paddle
import paddle.nn as nn

from ...generation import GenerationMixin
from ...nn.criterion.interface import CriterionLayer
from ...nn.lm_head import LMHead as GeneralLMHead
from ...utils.log import logger
from ..activations import ACT2FN
from ..cache_utils import Cache
from ..llama.modeling import LlamaModel
from ..model_outputs import (
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    ModelOutput,
)
from ..model_utils import PretrainedModel, register_base_model
from ..siglip_vision_model.modeling import SiglipVisionModel
from .configuration import JanusConfig, JanusVisionConfig


@dataclass
class JanusBaseModelOutputWithPast(ModelOutput):
    last_hidden_state: Optional[paddle.Tensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[Tuple[paddle.Tensor]] = None
    attentions: Optional[Tuple[paddle.Tensor]] = None
    image_hidden_states: Optional[paddle.Tensor] = None


@dataclass
class JanusCausalLMOutputWithPast(CausalLMOutputWithPast):
    image_hidden_states: Optional[paddle.Tensor] = None


class JanusVisionAlignerMLP(nn.Layer):
    """Aligner between the vision tower and the language model."""

    def __init__(self, config: JanusVisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.projection_dim)
        self.hidden_layers = nn.LayerList(
            [nn.Linear(config.projection_dim, config.projection_dim) for _ in range(1, config.depth)]
        )
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        for layer in self.hidden_layers:
            hidden_states = self.activation_fn(hidden_states)
            hidden_states = layer(hidden_states)
        return hidden_states


class JanusPreTrainedModel(PretrainedModel):
    config_class = JanusConfig
    base_model_prefix = "model"
    input_modalities = ["text", "image"]
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer", "SiglipEncoderLayer"]
    _keys_to_ignore_on_load_unexpected = [
        r"rotary_emb\.inv_freq",
        r"^model\.generation_",
        r"^model\.vqmodel",
        r"^gen_",
    ]
    transpose_weight_keys = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "out_proj",
        "projection_layer",
        "gate_proj",
        "up_proj",
        "down_proj",
        "fc1",
        "fc2",
        "hidden_layers",
    ]

    def _init_weights(self, layer):
        std = getattr(self.config, "initializer_range", 0.02)
        if isinstance(layer, (nn.Linear, nn.Conv2D)):
            layer.weight.set_value(paddle.normal(mean=0.0, std=std, shape=layer.weight.shape))
            if getattr(layer, "bias", None) is not None:
                layer.bias.set_value(paddle.zeros_like(layer.bias))
        elif isinstance(layer, nn.Embedding):
            layer.weight.set_value(paddle.normal(mean=0.0, std=std, shape=layer.weight.shape))

    @classmethod
    def _gen_aoa_config(cls, config: JanusConfig):
        model_prefix = "" if cls.__name__ == "JanusModel" else "model."
        text_prefix = f"{model_prefix}language_model"
        vision_prefix = f"{model_prefix}vision_model"
        aligner_prefix = f"{model_prefix}aligner"

        statements = [
            f"model.language_model.embed_tokens.weight -> {text_prefix}.embed_tokens.weight",
            f"model.language_model.norm.weight -> {text_prefix}.norm.weight",
            f"model.vision_model.embeddings.patch_embedding.weight -> {vision_prefix}.embeddings.patch_embedding.weight",
            f"model.vision_model.embeddings.patch_embedding.bias -> {vision_prefix}.embeddings.patch_embedding.bias",
            f"model.vision_model.embeddings.position_embedding.weight -> {vision_prefix}.embeddings.position_embedding.weight",
            f"model.vision_model.post_layernorm.weight -> {vision_prefix}.post_layernorm.weight",
            f"model.vision_model.post_layernorm.bias -> {vision_prefix}.post_layernorm.bias",
            f"model.aligner.fc1.weight^T -> {aligner_prefix}.fc1.weight",
            f"model.aligner.fc1.bias -> {aligner_prefix}.fc1.bias",
        ]
        for layer_id in range(max(0, int(config.vision_config.depth) - 1)):
            statements.extend(
                [
                    f"model.aligner.hidden_layers.{layer_id}.weight^T -> {aligner_prefix}.hidden_layers.{layer_id}.weight",
                    f"model.aligner.hidden_layers.{layer_id}.bias -> {aligner_prefix}.hidden_layers.{layer_id}.bias",
                ]
            )

        for layer_id in range(config.text_config.num_hidden_layers):
            src = f"model.language_model.layers.{layer_id}"
            dst = f"{text_prefix}.layers.{layer_id}"
            statements.extend(
                [
                    f"{src}.input_layernorm.weight -> {dst}.input_layernorm.weight",
                    f"{src}.post_attention_layernorm.weight -> {dst}.post_attention_layernorm.weight",
                    f"{src}.self_attn.q_proj.weight^T -> {dst}.self_attn.q_proj.weight",
                    f"{src}.self_attn.k_proj.weight^T -> {dst}.self_attn.k_proj.weight",
                    f"{src}.self_attn.v_proj.weight^T -> {dst}.self_attn.v_proj.weight",
                    f"{src}.self_attn.o_proj.weight^T -> {dst}.self_attn.o_proj.weight",
                    f"{src}.mlp.gate_proj.weight^T -> {dst}.mlp.gate_proj.weight",
                    f"{src}.mlp.up_proj.weight^T -> {dst}.mlp.up_proj.weight",
                    f"{src}.mlp.down_proj.weight^T -> {dst}.mlp.down_proj.weight",
                ]
            )
            if getattr(config.text_config, "attention_bias", False):
                statements.extend(
                    [
                        f"{src}.self_attn.{name}.bias -> {dst}.self_attn.{name}.bias"
                        for name in ("q_proj", "k_proj", "v_proj", "o_proj")
                    ]
                )

        for layer_id in range(config.vision_config.num_hidden_layers):
            src = f"model.vision_model.encoder.layers.{layer_id}"
            dst = f"{vision_prefix}.encoder.layers.{layer_id}"
            statements.extend(
                [
                    f"{src}.layer_norm1.weight -> {dst}.layer_norm1.weight",
                    f"{src}.layer_norm1.bias -> {dst}.layer_norm1.bias",
                    f"{src}.layer_norm2.weight -> {dst}.layer_norm2.weight",
                    f"{src}.layer_norm2.bias -> {dst}.layer_norm2.bias",
                    f"{src}.self_attn.q_proj.weight^T -> {dst}.self_attn.q_proj.weight",
                    f"{src}.self_attn.q_proj.bias -> {dst}.self_attn.q_proj.bias",
                    f"{src}.self_attn.k_proj.weight^T -> {dst}.self_attn.k_proj.weight",
                    f"{src}.self_attn.k_proj.bias -> {dst}.self_attn.k_proj.bias",
                    f"{src}.self_attn.v_proj.weight^T -> {dst}.self_attn.v_proj.weight",
                    f"{src}.self_attn.v_proj.bias -> {dst}.self_attn.v_proj.bias",
                    f"{src}.self_attn.projection_layer.weight^T -> {dst}.self_attn.out_proj.weight",
                    f"{src}.self_attn.projection_layer.bias -> {dst}.self_attn.out_proj.bias",
                    f"{src}.mlp.fc1.weight^T -> {dst}.mlp.fc1.weight",
                    f"{src}.mlp.fc1.bias -> {dst}.mlp.fc1.bias",
                    f"{src}.mlp.fc2.weight^T -> {dst}.mlp.fc2.weight",
                    f"{src}.mlp.fc2.bias -> {dst}.mlp.fc2.bias",
                ]
            )

        if cls.__name__ != "JanusModel":
            if config.tie_word_embeddings:
                statements.append("model.language_model.embed_tokens.weight -> lm_head.weight")
            else:
                statements.append("lm_head.weight -> lm_head.weight")
        return {"aoa_statements": statements}

    @classmethod
    def _gen_inv_aoa_config(cls, config: JanusConfig):
        aoa_config = cls._gen_aoa_config(config)
        statements = []
        for statement in aoa_config["aoa_statements"]:
            source, target = [part.strip() for part in statement.split("->")]
            if target == "lm_head.weight" and source == "model.language_model.embed_tokens.weight":
                continue
            transposed = source.endswith("^T")
            source = source.replace("^T", "")
            target = target.replace("^T", "")
            statements.append(f"{target}^T -> {source}" if transposed else f"{target} -> {source}")
        return {"aoa_statements": statements}


@register_base_model
class JanusModel(JanusPreTrainedModel):
    def __init__(self, config: JanusConfig):
        super().__init__(config)
        vision_config = config.vision_config
        if vision_config.use_qk_norm:
            raise NotImplementedError("Janus does not support vision use_qk_norm=True with SiglipVisionModel.")
        if not vision_config.attention_bias:
            raise NotImplementedError("Janus requires attention_bias=True for the SiglipVisionModel vision tower.")
        if vision_config.hidden_dropout_rate > 0 or vision_config.projection_dropout > 0:
            logger.warning(
                "Janus vision dropout settings are ignored by SiglipVisionModel "
                f"(hidden_dropout_rate={vision_config.hidden_dropout_rate}, "
                f"projection_dropout={vision_config.projection_dropout})."
            )
        self.vision_model = SiglipVisionModel(vision_config)
        self.aligner = JanusVisionAlignerMLP(vision_config)
        self.language_model = LlamaModel(config.text_config)

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_image_features(self, pixel_values: paddle.Tensor, **kwargs) -> BaseModelOutputWithPooling:
        vision_outputs = self.vision_model(pixel_values, return_dict=True)
        image_features = self.aligner(vision_outputs.last_hidden_state)
        return BaseModelOutputWithPooling(
            last_hidden_state=vision_outputs.last_hidden_state,
            pooler_output=image_features,
        )

    def _merge_image_features(self, input_ids, inputs_embeds, image_features):
        if input_ids is None:
            image_token_embed = self.get_input_embeddings()(
                paddle.to_tensor([self.config.image_token_id], dtype="int64")
            )[0]
            special_image_mask = (inputs_embeds == image_token_embed).all(axis=-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id

        flat_image_features = image_features.reshape([-1, image_features.shape[-1]])
        if paddle.in_dynamic_mode():
            n_image_tokens = int(special_image_mask.astype("int64").sum().item())
            if n_image_tokens != flat_image_features.shape[0]:
                raise ValueError(
                    f"Image features and image tokens do not match: tokens={n_image_tokens}, "
                    f"features={flat_image_features.shape[0]}"
                )
        indices = paddle.nonzero(special_image_mask)
        scattered = paddle.scatter_nd(
            indices,
            flat_image_features.astype(inputs_embeds.dtype),
            inputs_embeds.shape,
        )
        keep_mask = (~special_image_mask).unsqueeze(-1).astype(inputs_embeds.dtype)
        return inputs_embeds * keep_mask + scattered

    def forward(
        self,
        input_ids: Optional[paddle.Tensor] = None,
        pixel_values: Optional[paddle.Tensor] = None,
        attention_mask: Optional[paddle.Tensor] = None,
        position_ids: Optional[paddle.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[paddle.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        attn_mask_startend_row_indices: Optional[paddle.Tensor] = None,
        **kwargs,
    ) -> Union[Tuple, JanusBaseModelOutputWithPast]:
        del output_attentions
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_embeds = None
        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values).pooler_output
            inputs_embeds = self._merge_image_features(input_ids, inputs_embeds, image_embeds)

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        if not return_dict:
            return (
                outputs.last_hidden_state,
                outputs.past_key_values,
                outputs.hidden_states,
                outputs.attentions,
                image_embeds,
            )
        return JanusBaseModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_embeds,
        )


class JanusForConditionalGeneration(JanusPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config: JanusConfig):
        super().__init__(config)
        self.model = JanusModel(config)
        self.lm_head = GeneralLMHead(config.text_config)
        self.criterion = CriterionLayer(config.text_config)
        self.tie_weights()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values=pixel_values, **kwargs)

    def forward(
        self,
        input_ids: Optional[paddle.Tensor] = None,
        pixel_values: Optional[paddle.Tensor] = None,
        attention_mask: Optional[paddle.Tensor] = None,
        position_ids: Optional[paddle.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[paddle.Tensor] = None,
        labels: Optional[paddle.Tensor] = None,
        loss_mask: Optional[paddle.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        logits_to_keep: Union[int, paddle.Tensor] = 0,
        attn_mask_startend_row_indices: Optional[paddle.Tensor] = None,
        **kwargs,
    ) -> Union[Tuple, JanusCausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            attn_mask_startend_row_indices=attn_mask_startend_row_indices,
        )
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
        elif not isinstance(logits_to_keep, int):
            hidden_states = hidden_states[:, logits_to_keep, :]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss, _ = self.criterion(logits, labels, loss_mask)

        if not return_dict:
            output = (
                logits,
                outputs.past_key_values,
                outputs.hidden_states,
                outputs.attentions,
                outputs.image_hidden_states,
            )
            return ((loss,) + output) if loss is not None else output
        return JanusCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        pixel_values=None,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        cache_length = 0
        if past_key_values is not None:
            if hasattr(past_key_values, "get_seq_length"):
                cache_length = past_key_values.get_seq_length()
            elif isinstance(past_key_values, tuple) and past_key_values and past_key_values[0] is not None:
                cache_length = past_key_values[0][0].shape[-2]
        if cache_length > 0:
            model_inputs["pixel_values"] = None
        else:
            model_inputs["pixel_values"] = pixel_values
        return model_inputs


__all__ = [
    "JanusPreTrainedModel",
    "JanusVisionAlignerMLP",
    "JanusModel",
    "JanusForConditionalGeneration",
]
