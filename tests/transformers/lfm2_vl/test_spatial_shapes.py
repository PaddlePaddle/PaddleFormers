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

import unittest

import numpy as np
import paddle
import paddle.nn.functional as F

from paddleformers.transformers.lfm2_vl.configuration import Lfm2VlConfig
from paddleformers.transformers.lfm2_vl.modeling import (
    Siglip2VisionEmbeddings,
    _merge_image_embeddings,
)


class ImageMerge(paddle.nn.Layer):
    def forward(self, embeddings, mask, features):
        return _merge_image_embeddings(embeddings, mask, features)


class Siglip2SpatialShapesTest(unittest.TestCase):
    def test_image_replacement_preserves_values_and_gradients(self):
        previous_device = paddle.get_device()
        try:
            paddle.set_device("cpu")
            compiled = paddle.jit.to_static(ImageMerge(), full_graph=False, backend=None)
            for offset in [0, 2, 0]:
                mask_array = np.zeros([2, 8], dtype=bool)
                mask_array[:, offset : offset + 3] = True
                mask = paddle.to_tensor(mask_array)
                embeddings = paddle.randn([2, 8, 4])
                features = paddle.randn([6, 4])
                embeddings.stop_gradient = False
                features.stop_gradient = False
                reference_x = embeddings.detach().clone()
                reference_features = features.detach().clone()
                reference_x.stop_gradient = False
                reference_features.stop_gradient = False
                flat = (reference_x * 1.0).reshape([-1, 4])
                flat[mask.flatten()] = reference_features
                reference = flat.reshape([2, 8, 4])
                expected_grads = paddle.grad(reference.square().mean(), [reference_x, reference_features])
                actual = compiled(embeddings, mask, features)
                actual_grads = paddle.grad(actual.square().mean(), [embeddings, features])
                np.testing.assert_array_equal(actual.numpy(), reference.numpy())
                for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                    np.testing.assert_array_equal(actual_grad.numpy(), expected_grad.numpy())
        finally:
            paddle.set_device(previous_device)

    def test_runtime_shapes_and_position_embedding_gradients(self):
        config = Lfm2VlConfig(
            vision_config={"hidden_size": 8, "num_patches": 16, "patch_size": 2, "num_channels": 3}
        ).vision_config
        layer = Siglip2VisionEmbeddings(config)
        compiled = paddle.jit.to_static(layer, full_graph=True, backend=None)
        # Preserve the same Tensor shapes while changing their runtime values.
        for shapes in [[[4, 4], [2, 4]], [[2, 8], [3, 4]], [[4, 4], [4, 4]]]:
            pixels = paddle.randn([2, 16, 12])
            sizes = paddle.to_tensor(shapes, dtype="int64")
            reference_positions = layer.position_embedding.weight.reshape([4, 4, 8]).transpose([2, 0, 1]).unsqueeze(0)
            padded = []
            for height, width in shapes:
                resized = (
                    F.interpolate(
                        reference_positions, size=[height, width], mode="bilinear", align_corners=False, antialias=True
                    )
                    .reshape([8, height * width])
                    .transpose([1, 0])
                )
                if height * width < 16:
                    resized = paddle.concat([resized, resized[:1].expand([16 - height * width, -1])])
                padded.append(resized)
            reference = layer.patch_embedding(pixels) + paddle.stack(padded)
            reference.square().mean().backward()
            gradients = [p.grad.clone() for p in layer.parameters()]
            layer.clear_gradients()
            result = compiled(pixels, sizes)
            result.square().mean().backward()
            np.testing.assert_allclose(result.numpy(), reference.numpy(), rtol=1e-5, atol=1e-6)
            for parameter, expected in zip(layer.parameters(), gradients):
                np.testing.assert_allclose(parameter.grad.numpy(), expected.numpy(), rtol=1e-5, atol=1e-6)
            layer.clear_gradients()


if __name__ == "__main__":
    unittest.main()
