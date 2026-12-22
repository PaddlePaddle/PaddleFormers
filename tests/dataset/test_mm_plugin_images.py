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

import io
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
from PIL import Image

from paddleformers.datasets.template.mm_plugin import (
    BasePlugin,
    Gemma3Plugin,
    Phi4MultimodalPlugin,
    Qwen2VLPlugin,
    Qwen3VLPlugin,
)


@pytest.mark.parametrize(
    "plugin_class", [BasePlugin, Phi4MultimodalPlugin, Gemma3Plugin, Qwen2VLPlugin, Qwen3VLPlugin]
)
@pytest.mark.parametrize("image_mode", ["RGB", "L", "RGBA"])
@pytest.mark.parametrize("side", [8, 16, 32])
def test_regularize_mixed_images_preserves_preprocessing_and_inputs(tmp_path, plugin_class, image_mode, side):
    plugin = plugin_class(image_token="<image>", video_token=None, audio_token=None)
    image = Image.fromarray(np.arange(side * side * 3, dtype=np.uint8).reshape(side, side, 3)).convert(image_mode)
    original_pixels = image.tobytes()
    path = str(tmp_path / "image.png")
    image.save(path)
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    url = "https://example.test/image.png"
    images = [image, path, url]
    budget = dict(image_max_pixels=256, image_min_pixels=128)
    expected = plugin._preprocess_image(image, **budget)

    with (
        patch(
            "paddleformers.datasets.template.mm_plugin.requests.get", return_value=Mock(content=encoded.getvalue())
        ) as get,
        patch.object(plugin, "_img_download", wraps=plugin._img_download) as download,
        patch.object(plugin, "_preprocess_image", wraps=plugin._preprocess_image) as preprocess,
    ):
        result = plugin._regularize_images(images, **budget)

    assert download.call_args_list == [call(path), call(url)]
    get.assert_called_once_with(url)
    assert preprocess.call_count == 3
    assert all(args.kwargs == budget for args in preprocess.call_args_list)
    assert set(result) == {"images"}
    assert len(result["images"]) == 3
    for actual in result["images"]:
        assert actual.mode == "RGB"
        assert actual.size == expected.size
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert images[0] is image
    assert images[1:] == [path, url]
    assert image.mode == image_mode
    assert image.size == (side, side)
    assert image.tobytes() == original_pixels


def test_regularize_empty_images_and_missing_path(tmp_path):
    plugin = BasePlugin(image_token="<image>", video_token=None, audio_token=None)
    budget = dict(image_max_pixels=256, image_min_pixels=128)
    with patch.object(plugin, "_img_download", wraps=plugin._img_download) as download:
        assert plugin._regularize_images([], **budget) == {"images": []}
        download.assert_not_called()
    with pytest.raises(ValueError, match="not a valid url or file path"):
        plugin._regularize_images([str(tmp_path / "missing.png")], **budget)
