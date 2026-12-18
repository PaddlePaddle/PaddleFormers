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

"""Framework-independent weights for the offline Transformers reference tests."""

import hashlib

import numpy as np


def reference_weights(config, seed):
    """Create canonical HF-layout FP32 arrays, without either framework's RNG."""
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    kv_hidden = config["num_key_value_heads"] * hidden // config["num_attention_heads"]
    shapes = {
        "model.embed_tokens.weight": (config["vocab_size"], hidden),
        "model.norm.weight": (hidden,),
    }
    for index in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{index}."
        shapes.update(
            {
                prefix + name: shape
                for name, shape in {
                    "input_layernorm.weight": (hidden,),
                    "post_attention_layernorm.weight": (hidden,),
                    "self_attn.q_proj.weight": (hidden, hidden),
                    "self_attn.k_proj.weight": (kv_hidden, hidden),
                    "self_attn.v_proj.weight": (kv_hidden, hidden),
                    "self_attn.o_proj.weight": (hidden, hidden),
                    "mlp.gate_proj.weight": (intermediate, hidden),
                    "mlp.up_proj.weight": (intermediate, hidden),
                    "mlp.down_proj.weight": (hidden, intermediate),
                }.items()
            }
        )
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in sorted(shapes.items()):
        # Larger projection variance makes the tiny reference sensitive to attention and MLP weights.
        scale = 0.02 if "embed_tokens" in name or len(shape) == 1 else 0.1
        value = rng.normal(0, scale, shape).astype("float32")
        if len(shape) == 1:
            value += 1
        elif name == "model.embed_tokens.weight":
            value[config["pad_token_id"]] = 0
        weights[name] = value
    return weights


def weights_sha256(weights):
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(value.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()
