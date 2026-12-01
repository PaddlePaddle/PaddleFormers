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
from unittest.mock import patch

import numpy as np
import paddle

from paddleformers.transformers.lfm2_vl.modeling import Lfm2VlForConditionalGeneration
from tests.transformers.lfm2_vl.test_modeling import get_config


def check_multimodal_generate_reuses_vision_and_returns_same_tokens():
    config = get_config()
    config.text_config._attn_implementation = "eager"
    model = Lfm2VlForConditionalGeneration(config).eval()
    ids = paddle.to_tensor([[1, 7, 2, 3]])
    inputs = dict(
        input_ids=ids,
        attention_mask=paddle.ones_like(ids),
        pixel_values=paddle.randn([1, 4, 12]),
        pixel_attention_mask=paddle.ones([1, 4], dtype="int64"),
        spatial_shapes=paddle.to_tensor([[2, 2]]),
    )
    options = dict(decode_strategy="greedy_search", max_new_tokens=4, min_new_tokens=4, eos_token_id=127)
    with patch.object(model.model.vision_tower, "forward", wraps=model.model.vision_tower.forward) as vision:
        cached = model.generate(**inputs, use_cache=True, **options)[0]
        assert vision.call_count == 1
    with patch.object(model.model.vision_tower, "forward", wraps=model.model.vision_tower.forward) as vision:
        uncached = model.generate(**inputs, use_cache=False, **options)[0]
        assert vision.call_count == 4
    np.testing.assert_array_equal(cached.numpy(), uncached.numpy())


class Lfm2VlCacheTest(unittest.TestCase):
    def test_multimodal_generate_reuses_vision_and_returns_same_tokens(self):
        check_multimodal_generate_reuses_vision_and_returns_same_tokens()


if __name__ == "__main__":
    unittest.main()
