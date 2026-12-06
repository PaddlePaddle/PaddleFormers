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


import numpy as np
import paddle

from paddleformers.transformers.lfm2.configuration import Lfm2Config


def hf_reference_weights(model, tied):
    """Build the upstream w1/w2/w3 and fused [B,C,X] layout independently of AOA."""
    linear_names = {name + ".weight" for name, layer in model.named_sublayers() if isinstance(layer, paddle.nn.Linear)}
    state = model.state_dict()
    result = {}
    for name, tensor in state.items():
        if tied and name == "lm_head.weight":
            continue
        if ".conv.c_proj." in name or ".conv.x_proj." in name:
            continue
        array = tensor.numpy()
        if ".conv.b_proj." in name:
            keys = [name.replace(".conv.b_proj.", f".conv.{gate}_proj.") for gate in ("b", "c", "x")]
            array = np.concatenate([state[key].numpy() for key in keys], axis=1 if name.endswith("weight") else 0)
        if name in linear_names:
            array = array.T.copy()
        target = name.replace(".conv.b_proj.", ".conv.in_proj.")
        for new, old in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
            target = target.replace(f"feed_forward.{new}.", f"feed_forward.{old}.")
        result[target] = array
    return result


def get_text_config():
    return Lfm2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["conv", "full_attention", "conv"],
        block_auto_adjust_ff_dim=False,
        pad_token_id=0,
    )
