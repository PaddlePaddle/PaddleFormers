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

"""Compile Ovis2 vision encoder and Qwen2 decoder layers with CINN."""
import paddle


def configure_model(model, mode):
    for config in (model.config, model.config.text_config, model.model.language_model.config):
        config.use_cache = False
    if mode == "dynamic":
        return []
    regions = []
    for name, layer in model.named_sublayers():
        if type(layer).__name__ in ("Ovis2VisionEncoderLayer", "Qwen2DecoderLayer"):
            paddle.jit.to_static(layer, backend="CINN", full_graph=True)
            regions.append(name)
    if not regions:
        raise ValueError("No Ovis2 vision/decoder layers found for CINN")
    return regions
