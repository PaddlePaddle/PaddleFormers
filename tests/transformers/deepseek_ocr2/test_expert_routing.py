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

"""Preserve routed outputs, weight gradients and empty-expert behavior."""
import os
from types import SimpleNamespace

import numpy as np
import paddle
import pytest

from paddleformers.transformers.deepseek_ocr2.modeling import DeepseekOcr2TextExperts


class ReferenceExperts(DeepseekOcr2TextExperts):
    def forward(self, hidden, weights, indices):
        result = paddle.zeros_like(hidden)
        for expert in range(self.num_experts):
            locations = paddle.nonzero(indices == expert)
            if locations.shape[0] == 0:
                continue
            tokens = locations[:, 0]
            selected = paddle.gather(hidden, tokens)
            gate, up = paddle.matmul(selected, self.gate_up_proj[expert], transpose_y=True).chunk(2, axis=-1)
            values = paddle.matmul(self.act(gate) * up, self.down_proj[expert], transpose_y=True)
            values = values * paddle.gather_nd(weights, locations).unsqueeze(-1).astype(hidden.dtype)
            result = paddle.scatter_nd_add(result, tokens.unsqueeze(-1), values)
        return result


def expert_pair():
    config = SimpleNamespace(n_routed_experts=8, hidden_size=32, moe_intermediate_size=16, hidden_act="silu")
    reference = ReferenceExperts(config)
    model = DeepseekOcr2TextExperts(config)
    model.set_state_dict(reference.state_dict())
    return reference, model


def check_routing(reference, model, forward, tokens, active, top_k, zero_weights=False):
    hidden = paddle.randn([tokens, 32])
    hidden.stop_gradient = False
    weights = paddle.zeros([tokens, top_k]) if zero_weights else paddle.rand([tokens, top_k])
    weights.stop_gradient = False
    indices = paddle.argsort(paddle.rand([tokens, active]), axis=-1)[:, :top_k]
    candidate_hidden = hidden.detach().clone()
    candidate_hidden.stop_gradient = False
    candidate_weights = weights.detach().clone()
    candidate_weights.stop_gradient = False
    expected = reference(hidden, weights, indices)
    actual = forward(candidate_hidden, candidate_weights, indices)
    # A nonzero external gradient also checks gradients when route weights are zero.
    upstream = paddle.randn(expected.shape)
    expected_gradients = paddle.grad((expected * upstream).sum(), [hidden, weights, *reference.parameters()])
    actual_gradients = paddle.grad(
        (actual * upstream).sum(), [candidate_hidden, candidate_weights, *model.parameters()]
    )
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6, rtol=1e-5)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        np.testing.assert_allclose(actual_gradient.numpy(), expected_gradient.numpy(), atol=1e-6, rtol=1e-5)
    if active < model.num_experts:
        for gradient in actual_gradients[2:]:
            np.testing.assert_array_equal(gradient.numpy()[active:], 0)


@pytest.mark.parametrize(
    "tokens,active,top_k,zero_weights", [(17, 8, 2, False), (17, 2, 2, False), (1, 1, 1, False), (17, 8, 2, True)]
)
def test_grouped_experts_match_reference(tokens, active, top_k, zero_weights):
    paddle.seed(20261204)
    reference, model = expert_pair()
    check_routing(reference, model, model, tokens, active, top_k, zero_weights)


def test_grouped_experts_preserve_checkpoint_layout():
    reference, model = expert_pair()
    assert set(model.state_dict()) == {"gate_up_proj", "down_proj"}
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), reference.state_dict()[name].numpy())


@pytest.mark.skipif(os.environ.get("RUN_CINN_TESTS") != "1", reason="Set RUN_CINN_TESTS=1 with a CINN GPU build")
def test_grouped_experts_cinn_accepts_changing_routes_and_backward():
    if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() == 0:
        pytest.skip("CINN GPU test requires a visible CUDA device")
    previous = paddle.get_device()
    try:
        paddle.set_device("gpu:0")
        paddle.seed(20261204)
        reference, model = expert_pair()
        compiled = paddle.jit.to_static(model, full_graph=False, backend="CINN")
        for active in [8, 2, 8, 5, 2, 8]:
            check_routing(reference, model, compiled, 17, active, 2)
    finally:
        paddle.set_device(previous)
