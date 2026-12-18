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

"""Opt-in GPU regression for overridden vision forward dispatch under SOT."""
import os
import types

import numpy as np
import paddle
import pytest

from paddleformers.transformers.configuration_utils import PretrainedConfig
from paddleformers.transformers.deepseek_ocr2.configuration import (
    DeepseekOcr2VisionEncoderConfig,
)
from paddleformers.transformers.deepseek_ocr2.modeling import DeepseekOcr2VisionEncoder
from paddleformers.transformers.qwen2.modeling import Qwen2Model


def encoder():
    config = DeepseekOcr2VisionEncoderConfig(
        vocab_size=1,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        fuse_rms_norm=False,
        _attn_implementation="eager",
        use_cache=False,
    )
    return DeepseekOcr2VisionEncoder(config)


def test_explicit_base_dispatch_matches_reference_mask():
    model = encoder().eval()
    hidden = paddle.randn([1, 8, 32])
    row = paddle.arange(8).unsqueeze(-1)
    col = paddle.arange(8).unsqueeze(0)
    mask = ((col <= row) | ((row < 4) & (col < 4))).unsqueeze(0).unsqueeze(0)
    with paddle.no_grad():
        reference = Qwen2Model.forward(
            model,
            inputs_embeds=hidden,
            attention_mask=mask,
            position_ids=paddle.arange(8).reshape([1, 8]),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        actual = model(hidden, 4).last_hidden_state
    np.testing.assert_array_equal(reference.numpy(), actual.numpy())


@paddle.jit.not_to_static
def config_get(self, key, default=None):
    return PretrainedConfig.get(self, key, default)


class VisionEntry(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.encoder = encoder()
        self.encoder.config.get = types.MethodType(config_get, self.encoder.config)

    def forward(self, hidden):
        return self.encoder(hidden, 4).last_hidden_state


@pytest.mark.skipif(os.environ.get("RUN_CINN_TESTS") != "1", reason="Set RUN_CINN_TESTS=1 with a CINN GPU build")
def test_native_vision_cinn_forward_backward():
    if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() == 0:
        pytest.skip("CINN GPU test requires a visible CUDA device")
    previous = paddle.get_device()
    try:
        paddle.set_device("gpu:0")
        paddle.seed(26)
        model = VisionEntry().train()
        hidden = paddle.randn([1, 8, 32])
        expected = model(hidden)
        expected.square().mean().backward()
        gradients = {name: parameter.grad.numpy().copy() for name, parameter in model.named_parameters()}
        model.clear_gradients()
        compiled = paddle.jit.to_static(model, full_graph=False, backend="CINN")
        actual = compiled(hidden)
        actual.square().mean().backward()
        np.testing.assert_allclose(expected.numpy(), actual.numpy(), atol=1e-5, rtol=1e-5)
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, name
            np.testing.assert_allclose(gradients[name], parameter.grad.numpy(), atol=1e-5, rtol=1e-5)
    finally:
        paddle.set_device(previous)
