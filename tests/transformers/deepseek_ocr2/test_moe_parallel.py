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

"""Two-rank MoE regression; skipped by ordinary single-process pytest.

Run with python -m paddle.distributed.launch --gpus 0,1 <this file>.
This covers the MoE boundary, not full multimodal distributed acceptance.
"""

import copy

import numpy as np
import paddle
import pytest
from paddle.distributed import fleet

from paddleformers.transformers.deepseek_ocr2.modeling import DeepseekOcr2TextMoe
from tests.transformers.deepseek_ocr2.test_native import native_config


@pytest.fixture(scope="module")
def tp_rank():
    if paddle.distributed.get_world_size() != 2:
        pytest.skip("Requires a two-GPU paddle.distributed.launch")
    strategy = fleet.DistributedStrategy()
    strategy.hybrid_configs = {"dp_degree": 1, "mp_degree": 2, "pp_degree": 1, "sharding_degree": 1}
    fleet.init(is_collective=True, strategy=strategy)
    return fleet.get_hybrid_communicate_group().get_model_parallel_rank()


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_moe_tp_sp_matches_unsharded_forward_and_backward(tp_rank, sequence_parallel):
    config = native_config().text_config
    reference = DeepseekOcr2TextMoe(config)
    parallel_config = copy.deepcopy(config)
    parallel_config.tensor_model_parallel_size = 2
    parallel_config.sequence_parallel = sequence_parallel
    parallel = DeepseekOcr2TextMoe(parallel_config)
    assert parallel_config.sequence_parallel == sequence_parallel
    assert parallel.gate.config.sequence_parallel is False

    rng = np.random.default_rng(26)
    parameters = {}
    for name, parameter in reference.named_parameters():
        value = (rng.standard_normal(parameter.shape) * 0.1).astype("float32")
        parameter.set_value(value)
        parameters[name] = value

    def rank_part(name, value):
        # Packed routed experts/router are replicated. Shared expert linears
        # follow the standard column/row TP partitioning.
        if name.startswith(("shared_experts.gate_proj.", "shared_experts.up_proj.")):
            return np.array_split(value, 2, axis=-1)[tp_rank]
        if name == "shared_experts.down_proj.weight":
            return np.array_split(value, 2, axis=0)[tp_rank]
        return value

    for name, parameter in parallel.named_parameters():
        parameter.set_value(rank_part(name, parameters[name]))

    inputs = rng.standard_normal([8, config.hidden_size]).astype("float32")
    targets = rng.standard_normal(inputs.shape).astype("float32")
    full_input = paddle.to_tensor(inputs, stop_gradient=False)
    expected = reference(full_input)
    (expected * paddle.to_tensor(targets)).sum().backward()
    rows = slice(tp_rank * 4, (tp_rank + 1) * 4) if sequence_parallel else slice(None)
    local_input = paddle.to_tensor(inputs[rows], stop_gradient=False)
    actual = parallel(local_input)
    (actual * paddle.to_tensor(targets[rows])).sum().backward()
    np.testing.assert_allclose(actual.numpy(), expected.numpy()[rows], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(local_input.grad.numpy(), full_input.grad.numpy()[rows], rtol=1e-5, atol=1e-6)
    gradients = {name: parameter.grad.numpy() for name, parameter in reference.named_parameters()}
    for name, parameter in parallel.named_parameters():
        assert parameter.grad is not None, name
        np.testing.assert_allclose(
            parameter.grad.numpy(), rank_part(name, gradients[name]), rtol=1e-5, atol=1e-6, err_msg=name
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-o", "addopts="]))
