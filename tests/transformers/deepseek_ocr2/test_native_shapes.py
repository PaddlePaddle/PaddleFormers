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

from paddleformers.transformers.deepseek_ocr2.modeling_legacy import (
    window_partition,
    window_unpartition,
)


class WindowRoundTrip(paddle.nn.Layer):
    def forward(self, x):
        windows, padded = window_partition(x, 4)
        return windows, window_unpartition(windows, 4, padded, (x.shape[1], x.shape[2]))


class NativeShapesTest(unittest.TestCase):
    def test_window_layout_and_gradients(self):
        previous_device = paddle.get_device()
        try:
            paddle.set_device("cpu")
            compiled = paddle.jit.to_static(WindowRoundTrip(), full_graph=True, backend=None)
            for height, width in [(8, 12), (7, 9)]:
                array = np.arange(2 * height * width * 3, dtype="float32").reshape([2, height, width, 3]) / 100
                x = paddle.to_tensor(array, stop_gradient=False)
                windows, restored = compiled(x)
                hp, wp = (height + 3) // 4 * 4, (width + 3) // 4 * 4
                padded = np.pad(array, [(0, 0), (0, hp - height), (0, wp - width), (0, 0)])
                expected = padded.reshape([2, hp // 4, 4, wp // 4, 4, 3])
                expected = expected.transpose([0, 1, 3, 2, 4, 5]).reshape([-1, 4, 4, 3])
                np.testing.assert_array_equal(windows.numpy(), expected)
                np.testing.assert_array_equal(restored.numpy(), array)
                restored.sum().backward()
                np.testing.assert_array_equal(x.grad.numpy(), np.ones_like(array))
        finally:
            paddle.set_device(previous_device)


if __name__ == "__main__":
    unittest.main()
