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

"""CINN benchmark boundaries using the model's existing layers unchanged."""

CAPTURE = "all text decoder blocks; vision attention projections and MLPs; dynamic masks and vision geometry"


def compile_llava_components(backbone):
    import paddle

    # Vision geometry uses tensor-to-Python segment lengths. Keep that scheduling
    # native. Keep ModelOutput construction native as well: the current AST
    # converter returns a generator for its dataclass fields at that boundary.
    model = backbone.model
    for block in model.language_model.layers:
        block.forward = paddle.jit.to_static(block.forward, backend="CINN", full_graph=True)
    for block in model.visual.blocks:
        for layer in (block.attn.qkv, block.attn.proj, block.mlp):
            layer.forward = paddle.jit.to_static(layer.forward, backend="CINN", full_graph=True)
