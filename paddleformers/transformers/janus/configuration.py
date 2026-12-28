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

"""Janus configuration, aligned with the native Hugging Face format."""

from __future__ import annotations

from typing import Any, Mapping

from ..configuration_utils import PretrainedConfig
from ..llama.configuration import LlamaConfig
from ..siglip_vision_model.configuration import SiglipVisionConfig


class JanusVisionConfig(SiglipVisionConfig):
    """Vision tower configuration for Janus.

    The Janus checkpoint uses a SigLIP-style ViT.  The ``SiglipVisionConfig``
    fields (``intermediate_size``, ``vision_use_head``) are derived from the
    native Janus fields (``mlp_ratio``, ``projection_dim``, ``depth`` ...).
    """

    model_type = "janus_vision_model"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_channels=3,
        patch_size=16,
        image_size=384,
        attention_dropout=0.0,
        layer_norm_eps=1e-6,
        hidden_act="gelu",
        mlp_ratio=4.0,
        attention_bias=True,
        hidden_dropout_rate=0.0,
        projection_dim=2048,
        projection_dropout=0.0,
        use_qk_norm=False,
        initializer_range=0.02,
        depth=2,
        num_image_tokens=576,
        **kwargs,
    ):
        intermediate_size = int(hidden_size * mlp_ratio)
        kwargs.pop("intermediate_size", None)
        kwargs.pop("vision_use_head", None)
        super().__init__(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_channels=num_channels,
            image_size=image_size,
            patch_size=patch_size,
            hidden_act=hidden_act,
            layer_norm_eps=layer_norm_eps,
            attention_dropout=attention_dropout,
            vision_use_head=False,
            **kwargs,
        )
        self.mlp_ratio = mlp_ratio
        self.attention_bias = attention_bias
        self.hidden_dropout_rate = hidden_dropout_rate
        self.projection_dim = projection_dim
        self.projection_dropout = projection_dropout
        self.use_qk_norm = use_qk_norm
        self.initializer_range = initializer_range
        self.depth = depth
        self.num_image_tokens = num_image_tokens


class JanusVQVAEConfig(PretrainedConfig):
    """VQ-VAE configuration kept for checkpoint/config compatibility.

    The current PaddleFormers implementation covers the multimodal
    understanding path only; image generation weights are ignored on load.
    """

    model_type = "janus_vqgan"
    base_config_key = "vq_config"

    def __init__(
        self,
        embed_dim=8,
        num_embeddings=16384,
        double_latent=False,
        latent_channels=256,
        num_patches=32,
        in_channels=3,
        out_channels=3,
        base_channels=128,
        channel_multiplier=None,
        num_res_blocks=2,
        dropout=0.0,
        initializer_range=0.02,
        projection_dim=2048,
        num_hidden_layers=2,
        hidden_act="gelu",
        image_token_embed_dim=2048,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_embeddings = num_embeddings
        self.double_latent = double_latent
        self.latent_channels = latent_channels
        self.num_patches = num_patches
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_multiplier = channel_multiplier if channel_multiplier is not None else [1, 1, 2, 2, 4]
        self.num_res_blocks = num_res_blocks
        self.dropout = dropout
        self.initializer_range = initializer_range
        self.projection_dim = projection_dim
        self.num_hidden_layers = num_hidden_layers
        self.hidden_act = hidden_act
        self.image_token_embed_dim = image_token_embed_dim


class JanusConfig(PretrainedConfig):
    """Configuration for the Janus multimodal model (native HF layout)."""

    model_type = "janus"
    is_composition = True
    sub_configs = {
        "text_config": LlamaConfig,
        "vision_config": JanusVisionConfig,
        "vq_config": JanusVQVAEConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    _sub_config_exclusions = {
        "_name_or_path",
        "model_type",
        "dtype",
        "_attn_implementation_internal",
        "architectures",
        "sub_configs",
        "text_config",
        "vision_config",
        "vq_config",
    }
    _shared_sub_config_attrs = (
        "output_hidden_states",
        "output_attentions",
        "_attn_implementation",
        "tie_word_embeddings",
        "vocab_size",
        "tensor_model_parallel_size",
        "tensor_parallel_rank",
        "tensor_parallel_output",
        "pipeline_model_parallel_size",
        "virtual_pipeline_model_parallel_size",
        "sequence_parallel",
        "fuse_sequence_parallel_allreduce",
        "max_sequence_length",
        "recompute_granularity",
        "recompute_method",
        "recompute_num_layers",
        "recompute_modules",
    )

    def __init__(
        self,
        text_config: LlamaConfig | Mapping[str, Any] | None = None,
        vision_config: JanusVisionConfig | Mapping[str, Any] | None = None,
        vq_config: JanusVQVAEConfig | Mapping[str, Any] | None = None,
        image_token_id: int = 100581,
        **kwargs,
    ):
        if isinstance(text_config, LlamaConfig):
            normalized_text_config = text_config
        elif isinstance(text_config, Mapping):
            values = dict(text_config)
            if values.get("model_type", "llama") != "llama":
                raise ValueError("Janus text_config must use model_type='llama'")
            normalized_text_config = LlamaConfig(**values)
        elif text_config is None:
            normalized_text_config = LlamaConfig()
        else:
            raise TypeError("text_config must be a LlamaConfig, mapping, or None")

        if isinstance(vision_config, JanusVisionConfig):
            normalized_vision_config = vision_config
        elif isinstance(vision_config, Mapping):
            normalized_vision_config = JanusVisionConfig(**dict(vision_config))
        elif vision_config is None:
            normalized_vision_config = JanusVisionConfig()
        else:
            raise TypeError("vision_config must be a JanusVisionConfig, mapping, or None")

        if isinstance(vq_config, JanusVQVAEConfig):
            normalized_vq_config = vq_config
        elif isinstance(vq_config, Mapping):
            normalized_vq_config = JanusVQVAEConfig(**dict(vq_config))
        elif vq_config is None:
            normalized_vq_config = JanusVQVAEConfig()
        else:
            raise TypeError("vq_config must be a JanusVQVAEConfig, mapping, or None")

        self.text_config = normalized_text_config
        self.vision_config = normalized_vision_config
        self.vq_config = normalized_vq_config
        self.initializer_range = self.vision_config.initializer_range
        self.vq_config.num_patches = self.vision_config.image_size // self.vision_config.patch_size
        self.image_token_id = image_token_id

        kwargs.setdefault("architectures", ["JanusForConditionalGeneration"])
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)

    def __setattr__(self, key, value):
        if key not in self._sub_config_exclusions:
            config_dict = super().__getattribute__("__dict__")
            for config_name in ("text_config", "vision_config"):
                sub_config = config_dict.get(config_name)
                if (
                    sub_config is not None
                    and key in self._shared_sub_config_attrs
                    and key in sub_config.__dict__
                ):
                    setattr(sub_config, key, value)
        super().__setattr__(key, value)

    def __getattribute__(self, key):
        if key not in super().__getattribute__("_sub_config_exclusions"):
            config_dict = super().__getattribute__("__dict__")
            text_config = config_dict.get("text_config")
            if text_config is not None and key in text_config.__dict__ and key not in ("vision_config", "vq_config"):
                if key in (
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "max_position_embeddings",
                    "vocab_size",
                    "pad_token_id",
                    "bos_token_id",
                    "eos_token_id",
                ):
                    return getattr(text_config, key)
        return super().__getattribute__(key)


__all__ = ["JanusConfig", "JanusVisionConfig", "JanusVQVAEConfig"]
