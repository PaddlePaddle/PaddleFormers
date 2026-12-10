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


import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import paddle
from safetensors.numpy import save_file

from paddleformers.transformers import AutoModelForCausalLM
from paddleformers.transformers.lfm2.configuration import Lfm2Config

from .testing_utils import get_text_config, hf_reference_weights


class Lfm2ModelTest(unittest.TestCase):
    def setUp(self):
        paddle.seed(26)

    def test_text_model_has_independent_module_registration(self):
        from paddleformers.transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            Lfm2Config,
            Lfm2ForCausalLM,
            Lfm2Model,
        )

        self.assertEqual(Lfm2Config.__module__, "paddleformers.transformers.lfm2.configuration")
        self.assertEqual(Lfm2Model.__module__, "paddleformers.transformers.lfm2.modeling")
        config = get_text_config()
        self.assertIsInstance(AutoModelForCausalLM.from_config(config), Lfm2ForCausalLM)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            self.assertIsInstance(AutoConfig.from_pretrained(directory), Lfm2Config)

    def test_packed_attention_and_shortconv_match_independent_documents(self):
        from paddleformers.transformers.lfm2.modeling import Lfm2ForCausalLM

        config = get_text_config()
        config._attn_implementation = "eager"
        config.conv_bias = True
        model = Lfm2ForCausalLM(config).eval()
        first = paddle.to_tensor([[5, 6]])
        second = paddle.to_tensor([[8, 9, 10]])
        expected = paddle.concat([model(input_ids=first).logits, model(input_ids=second).logits], axis=1)
        expected.sum().backward()
        expected_grad = model.model.layers[0].conv.conv.weight.grad.clone()
        model.clear_gradients()
        ids = paddle.concat([first, second], axis=1)
        positions = paddle.to_tensor([[0, 1, 0, 1, 2]])
        indices = paddle.to_tensor([[[2, 2, 5, 5, 5]]], dtype="int32")
        allowed = np.zeros([1, 1, 5, 5], dtype=bool)
        allowed[:, :, :2, :2] = np.tril(np.ones([2, 2], dtype=bool))
        allowed[:, :, 2:, 2:] = np.tril(np.ones([3, 3], dtype=bool))
        for mask_args in (
            {"attn_mask_startend_row_indices": indices},
            {"attention_mask": paddle.to_tensor(allowed)},
            {"attention_mask": paddle.to_tensor(allowed, dtype="float32")},
            {"attention_mask": paddle.to_tensor(np.where(allowed, 0.0, -1e6), dtype="float32")},
        ):
            actual = model(input_ids=ids, position_ids=positions, **mask_args).logits
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-5, rtol=1e-5)
            actual.sum().backward()
            np.testing.assert_allclose(
                model.model.layers[0].conv.conv.weight.grad.numpy(), expected_grad.numpy(), atol=2e-5, rtol=2e-5
            )
            model.clear_gradients()
            changed = ids.clone()
            changed[:, :2] = paddle.to_tensor([[13, 14]])
            changed_logits = model(input_ids=changed, position_ids=positions, **mask_args).logits
            np.testing.assert_allclose(changed_logits[:, 2:].numpy(), actual[:, 2:].numpy(), atol=1e-6)

    def test_custom_rope_theta_and_head_dim(self):
        from paddleformers.transformers.lfm2.modeling import Lfm2ForCausalLM

        values = get_text_config().to_dict()
        values["head_dim"] = 12
        values["rope_parameters"] = {"rope_type": "default", "rope_theta": 12345.0}
        config = Lfm2Config(**values)
        model = Lfm2ForCausalLM(config).eval()
        self.assertEqual(model.model.layers[1].self_attn.head_dim, 12)
        self.assertEqual(model.model.layers[1].self_attn.q_proj.weight.shape, [32, 48])
        expected = 1.0 / (12345.0 ** (np.arange(0, 12, 2, dtype="float32") / 12))
        np.testing.assert_allclose(model.model.rotary_emb.inv_freq.numpy(), expected, rtol=1e-6)
        self.assertEqual(model(input_ids=paddle.to_tensor([[5, 6, 8]])).logits.shape, [1, 3, 128])

    def test_mlp_calls_wrapped_down_projection(self):
        from paddleformers.transformers.lfm2.modeling import Lfm2MLP

        mlp = Lfm2MLP(get_text_config())
        original = mlp.down_proj

        class WrappedProjection(paddle.nn.Layer):
            def __init__(self):
                super().__init__()
                self.base = original
                self.adapter = self.create_parameter([64, 32], default_initializer=paddle.nn.initializer.Constant(0.1))

            def forward(self, x):
                return self.base(x) + paddle.matmul(x, self.adapter)

        mlp.down_proj = WrappedProjection()
        mlp(paddle.randn([1, 3, 32])).sum().backward()
        self.assertIsNotNone(mlp.down_proj.adapter.grad)
        self.assertGreater(float(paddle.abs(mlp.down_proj.adapter.grad).max()), 0)

    def test_text_auto_model_loads_hf_linear_weights(self):
        self._check_text_hf_round_trip(tied=True)

    def test_text_auto_model_loads_untied_head_and_conv_bias(self):
        self._check_text_hf_round_trip(tied=False)

    def _check_text_hf_round_trip(self, tied):
        from paddleformers.transformers.lfm2.modeling import Lfm2ForCausalLM

        config = get_text_config()
        config.tie_word_embeddings = tied
        config.conv_bias = not tied
        config.architectures = ["Lfm2ForCausalLM"]
        reference = Lfm2ForCausalLM(config).eval()
        hf_weights = hf_reference_weights(reference, tied)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            save_file(hf_weights, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
            actual = AutoModelForCausalLM.from_pretrained(directory, convert_from_hf=True).eval()
            exported = os.path.join(directory, "exported")
            actual.save_pretrained(exported, save_checkpoint_format="flex_checkpoint")
            reloaded = AutoModelForCausalLM.from_pretrained(exported).eval()
        self.assertIsInstance(actual, Lfm2ForCausalLM)
        for name, expected in reference.state_dict().items():
            np.testing.assert_array_equal(actual.state_dict()[name].numpy(), expected.numpy(), err_msg=name)
            np.testing.assert_array_equal(reloaded.state_dict()[name].numpy(), expected.numpy(), err_msg=name)
        ids = paddle.to_tensor([[1, 2, 3, 4]], dtype="int64")
        with paddle.no_grad():
            np.testing.assert_allclose(actual(ids).logits.numpy(), reference(ids).logits.numpy(), atol=1e-6, rtol=1e-6)

    def test_text_layer_types_must_match_hidden_layers(self):
        with self.assertRaisesRegex(ValueError, "num_hidden_layers"):
            Lfm2Config(num_hidden_layers=2, layer_types=["full_attention"])

        with self.assertRaisesRegex(ValueError, "layer_types"):
            Lfm2Config(num_hidden_layers=1, layer_types=["unsupported"])

    def test_default_parallel_degree_and_legacy_rope(self):
        from paddleformers.transformers.lfm2.modeling import Lfm2ForCausalLM

        config = get_text_config()
        config.tensor_model_parallel_size = -1
        model = Lfm2ForCausalLM(config)
        self.assertEqual(model(input_ids=paddle.to_tensor([[1, 2, 3]])).logits.shape, [1, 3, 128])
        config = Lfm2Config(rope_parameters={"type": "linear", "factor": 2.0})
        self.assertEqual(config.rope_parameters["rope_type"], "linear")

    def test_shortconv_sharded_checkpoint_metadata(self):
        from paddleformers.transformers.lfm2.modeling import Lfm2DepthwiseConv1D

        conv = Lfm2DepthwiseConv1D(4, 4, 3, groups=4)
        conv.weight.is_distributed = True
        with mock.patch("paddleformers.transformers.lfm2.modeling.build_sharded_state_dict") as build:
            conv.sharded_state_dict("model.layers.0.conv.conv.")
        self.assertEqual(build.call_args.args[1], {"weight": 0, "bias": 0})
        self.assertEqual(build.call_args.args[2], "model.layers.0.conv.conv.")


if __name__ == "__main__":
    unittest.main()
