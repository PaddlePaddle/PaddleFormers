# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Copyright (c) 2024 OpenGVLab.
#
# This code is based on InternVL (https://github.com/OpenGVLab/InternVL), which is licensed under
# the MIT License. It has been modified for PaddleFormers.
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

import re

from ..configuration_utils import PretrainedConfig
from ..qwen2.configuration import Qwen2Config
from ..qwen3.configuration import Qwen3Config
from ..qwen3_moe.configuration import Qwen3MoeConfig

__all__ = ["InternVisionConfig", "InternVLChatConfig"]

# Language models by `llm_config.model_type`: InternVL3 uses Qwen2.5 (`qwen2`), InternVL3.5 uses Qwen3 (`qwen3`)
# or Qwen3-MoE (`qwen3_moe`). InternLM based checkpoints such as InternVL3-9B (`internlm2`) are not supported yet.
_LLM_CONFIG_CLASSES = {"qwen2": Qwen2Config, "qwen3": Qwen3Config, "qwen3_moe": Qwen3MoeConfig}
_LLM_ARCHITECTURE_PREFIXES = {"Qwen2": Qwen2Config, "Qwen3": Qwen3Config, "Qwen3Moe": Qwen3MoeConfig}
# Used with `fullmatch`: accepts `Qwen2ForCausalLM`, `Qwen3MoeModel`, ... but not the other families sharing a
# prefix, such as `Qwen2VLForConditionalGeneration`, `Qwen2MoeForCausalLM` or `Qwen3NextForCausalLM`.
_LLM_ARCHITECTURE_PATTERN = re.compile(r"(Qwen2|Qwen3|Qwen3Moe)(Model|ForCausalLM[A-Za-z]*)")


def _get_llm_config_class(llm_config):
    if isinstance(llm_config, tuple(_LLM_CONFIG_CLASSES.values())):
        return llm_config.__class__
    if isinstance(llm_config, dict):
        model_type = llm_config.get("model_type")
        architectures = llm_config.get("architectures") or []
    else:
        model_type = getattr(llm_config, "model_type", None)
        architectures = getattr(llm_config, "architectures", None) or []
    if model_type is None and not architectures:
        return Qwen3Config
    if model_type is not None:
        # `model_type` is authoritative; `architectures` only decides when it is missing.
        llm_config_classes = {_LLM_CONFIG_CLASSES.get(model_type)}
    else:
        llm_config_classes = set()
        for architecture in architectures:
            match = _LLM_ARCHITECTURE_PATTERN.fullmatch(architecture)
            llm_config_classes.add(match and _LLM_ARCHITECTURE_PREFIXES[match.group(1)])
    if len(llm_config_classes) == 1 and None not in llm_config_classes:
        return llm_config_classes.pop()
    raise ValueError(
        f"Unsupported InternVL llm_config (model_type={model_type!r}, architectures={architectures}); supported "
        "language models are Qwen2 / Qwen2.5 (model_type 'qwen2', InternVL3), Qwen3 (model_type 'qwen3') and "
        "Qwen3-MoE (model_type 'qwen3_moe', InternVL3.5). InternLM based checkpoints such as InternVL3-9B "
        "(model_type 'internlm2') are not supported yet."
    )


class InternVisionConfig(PretrainedConfig):
    model_type = "intern_vit_6b"
    base_config_key = "vision_config"

    def __init__(
        self,
        num_channels=3,
        patch_size=14,
        image_size=224,
        qkv_bias=False,
        hidden_size=3200,
        num_attention_heads=25,
        intermediate_size=12800,
        qk_normalization=True,
        num_hidden_layers=48,
        use_flash_attn=True,
        hidden_act="gelu",
        norm_type="rms_norm",
        layer_norm_eps=1e-6,
        dropout=0.0,
        drop_path_rate=0.0,
        attention_dropout=0.0,
        initializer_range=0.02,
        initializer_factor=0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.image_size = image_size
        self.initializer_range = initializer_range
        self.initializer_factor = initializer_factor
        self.attention_dropout = attention_dropout
        self.layer_norm_eps = layer_norm_eps
        self.hidden_act = hidden_act
        self.norm_type = norm_type
        self.qkv_bias = qkv_bias
        self.qk_normalization = qk_normalization
        self.use_flash_attn = use_flash_attn


class InternVLChatConfig(PretrainedConfig):
    model_type = "internvl_chat"
    is_composition = True
    # `llm_config` is a Qwen2, Qwen3 or Qwen3-MoE config, selected by `_get_llm_config_class`.
    sub_configs = {"vision_config": InternVisionConfig, "llm_config": Qwen3Config}

    def __init__(
        self,
        vision_config=None,
        llm_config=None,
        use_backbone_lora=0,
        use_llm_lora=0,
        select_layer=-1,
        force_image_size=None,
        downsample_ratio=0.5,
        template=None,
        dynamic_image_size=False,
        use_thumbnail=False,
        ps_version="v1",
        min_dynamic_patch=1,
        max_dynamic_patch=6,
        img_context_token_id=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if vision_config is None:
            vision_config = {"architectures": ["InternVisionModel"]}
        if llm_config is None:
            llm_config = {"architectures": ["Qwen3ForCausalLM"]}

        self.vision_config = InternVisionConfig(**vision_config) if isinstance(vision_config, dict) else vision_config
        llm_config_class = _get_llm_config_class(llm_config)
        self.llm_config = llm_config_class(**llm_config) if isinstance(llm_config, dict) else llm_config

        self.use_backbone_lora = use_backbone_lora
        self.use_llm_lora = use_llm_lora
        self.select_layer = select_layer
        self.force_image_size = force_image_size
        self.downsample_ratio = downsample_ratio
        self.template = template
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.ps_version = ps_version
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        # The `<IMG_CONTEXT>` id depends on the tokenizer (151667 for InternVL3-1B, 151671 for InternVL3.5) and the
        # HF checkpoints do not store it; `InternVLChatModel.from_pretrained` reads it from the tokenizer files.
        self.img_context_token_id = img_context_token_id
        self.tie_word_embeddings = self.llm_config.tie_word_embeddings
        self.vocab_size = self.llm_config.vocab_size
        self.hidden_size = self.llm_config.hidden_size
        # Prefer the language model's special token ids, but keep the top-level ones it does not define: the
        # HF checkpoints only set `pad_token_id` at the top level.
        for token_name in ("pad_token_id", "eos_token_id", "bos_token_id"):
            token_id = getattr(self.llm_config, token_name, None)
            if token_id is not None:
                setattr(self, token_name, token_id)

    @property
    def text_config(self):
        # The HF checkpoints call the language model config `llm_config`; PaddleFormers trainers sync
        # attention and parallel settings to `text_config`.
        return self.llm_config
