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

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from paddleformers.transformers.pixtral import PixtralProcessor


class FakeTokenizer:
    init_kwargs = {}
    model_input_names = ["input_ids", "attention_mask"]
    token_ids = {"[IMG]": 10, "[IMG_BREAK]": 11, "[IMG_END]": 12}

    def convert_tokens_to_ids(self, token):
        return self.token_ids[token]

    def __call__(self, texts, **kwargs):
        input_ids = []
        for text in texts:
            tokens = re.findall(r"\[IMG_BREAK\]|\[IMG_END\]|\[IMG\]", text)
            input_ids.append([self.token_ids[token] for token in tokens])
        return {
            "input_ids": input_ids,
            "attention_mask": [[1] * len(ids) for ids in input_ids],
        }


class FakeImageProcessor:
    model_input_names = ["pixel_values", "image_sizes"]
    size = {"longest_edge": 1024}

    def __call__(self, images, patch_size=None, **kwargs):
        return {
            "pixel_values": np.zeros((1, 3, 32, 48), dtype=np.float32),
            "image_sizes": np.asarray([[32, 48]], dtype=np.int64),
        }


def make_processor():
    processor = object.__new__(PixtralProcessor)
    processor.image_processor = FakeImageProcessor()
    processor.tokenizer = FakeTokenizer()
    processor.patch_size = 16
    processor.spatial_merge_size = 1
    processor.image_token = "[IMG]"
    processor.image_break_token = "[IMG_BREAK]"
    processor.image_end_token = "[IMG_END]"
    processor.image_token_id = 10
    processor.image_break_token_id = 11
    processor.image_end_token_id = 12
    processor.image_ids = [10, 11, 12]
    return processor


class PixtralProcessorTest(unittest.TestCase):
    def test_plugin_accepts_pil_and_paths_with_the_same_pixel_budget(self):
        from paddleformers.datasets.template.mm_plugin import PixtralPlugin
        from paddleformers.transformers.pixtral import PixtralImageProcessor

        processor = make_processor()
        processor.image_processor = PixtralImageProcessor(size={"longest_edge": 64})
        processor.image_max_pixels = 256
        processor.image_min_pixels = 64
        plugin = PixtralPlugin("[IMG]", None, None)
        for mode in ("RGB", "L", "RGBA"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                image = Image.new(mode, (16, 32), 64)
                original_pixels = image.tobytes()
                path = str(Path(directory) / "image.png")
                image.save(path)
                with patch.object(plugin, "_img_download", wraps=plugin._img_download) as download:
                    from_pil = plugin.get_mm_inputs([image], [], [], processor, imglens=[1])
                    download.assert_not_called()
                    from_path = plugin.get_mm_inputs([path], [], [], processor, imglens=[1])
                    download.assert_called_once_with(path)
                for key in ("pixel_values", "image_sizes"):
                    np.testing.assert_array_equal(from_pil[key].numpy(), from_path[key].numpy())
                resized = plugin._preprocess_image(image, image_max_pixels=256, image_min_pixels=64)
                expected = processor.image_processor([resized], patch_size=processor.patch_size, return_tensors="pd")
                np.testing.assert_array_equal(from_pil["pixel_values"].numpy(), expected["pixel_values"].numpy())
                self.assertEqual(resized.size, (11, 22))
                self.assertEqual(image.mode, mode)
                self.assertEqual(image.tobytes(), original_pixels)

    def test_pixtral_is_the_single_processor_export(self):
        from paddleformers.transformers import PixtralImageProcessor
        from paddleformers.transformers import PixtralProcessor as PublicProcessor
        from paddleformers.transformers.auto.image_processing import (
            IMAGE_PROCESSOR_MAPPING,
        )
        from paddleformers.transformers.auto.processing import PROCESSOR_MAPPING
        from paddleformers.transformers.mistral3 import Mistral3Config

        self.assertIs(PublicProcessor, PixtralProcessor)
        self.assertIs(PROCESSOR_MAPPING[Mistral3Config], PixtralProcessor)
        self.assertIn(PixtralImageProcessor, IMAGE_PROCESSOR_MAPPING[Mistral3Config])

    def test_plugin_and_processor_use_the_same_expansion(self):
        from paddleformers.datasets.template.mm_plugin import PixtralPlugin
        from paddleformers.transformers.pixtral.processor import expand_image_tokens

        processor = make_processor()
        plugin = PixtralPlugin("[IMG]", None, None)
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        expected = "[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]"
        self.assertEqual(expand_image_tokens((32, 48), 16, "[IMG]", "[IMG_BREAK]", "[IMG_END]"), expected)
        messages = [{"role": "user", "content": "Describe <image>"}]
        expanded = plugin.process_messages(messages, [image], [], [], {"image_sizes": [(32, 48)]}, processor)
        self.assertEqual(expanded[0]["content"], "Describe " + expected)
        self.assertEqual(messages[0]["content"], "Describe <image>")
        actual = processor(images=[image], text="Describe [IMG]", return_tensors=None)
        self.assertEqual(actual["input_ids"], processor.tokenizer([expanded[0]["content"]])["input_ids"])
        self.assertEqual(actual["input_ids"][0][-1], processor.image_end_token_id)

    def test_plugin_rejects_missing_or_extra_sizes(self):
        from paddleformers.datasets.template.mm_plugin import PixtralPlugin

        plugin = PixtralPlugin("[IMG]", None, None)
        for sizes in ([], [(32, 48), (32, 48)]):
            with self.subTest(sizes=sizes), self.assertRaisesRegex(ValueError, "image_sizes"):
                plugin.process_messages(
                    [{"role": "user", "content": "<image>"}],
                    [object()],
                    [],
                    [],
                    {"image_sizes": sizes},
                    make_processor(),
                )

    def test_expansion_rejects_invalid_patch_shapes(self):
        from paddleformers.transformers.pixtral.processor import expand_image_tokens

        for size, patch_size in (((0, 32), 16), ((32, 32), 0), ((31, 32), 16)):
            with self.subTest(size=size, patch_size=patch_size), self.assertRaises(ValueError):
                expand_image_tokens(size, patch_size, "[IMG]", "[IMG_BREAK]", "[IMG_END]")

    def test_expands_image_tokens(self):
        processor = make_processor()

        inputs = processor(
            images=[np.zeros((30, 47, 3), dtype=np.uint8)],
            text="Describe [IMG]",
            return_tensors=None,
            return_mm_token_type_ids=True,
        )

        self.assertEqual(inputs["input_ids"][0].count(processor.image_token_id), 6)
        self.assertEqual(inputs["input_ids"][0].count(processor.image_break_token_id), 1)
        self.assertEqual(inputs["input_ids"][0].count(processor.image_end_token_id), 1)
        self.assertEqual(inputs["mm_token_type_ids"][0], [1] * 8)

    def test_rejects_mismatched_image_count(self):
        processor = make_processor()

        with self.assertRaisesRegex(ValueError, "exceeds the number of provided images"):
            processor(
                images=[np.zeros((30, 47, 3), dtype=np.uint8)],
                text="[IMG] and [IMG]",
                return_tensors=None,
            )

    def test_get_num_multimodal_tokens(self):
        processor = make_processor()

        multimodal_data = processor._get_num_multimodal_tokens(image_sizes=[(30, 47)])

        self.assertEqual(multimodal_data.num_image_tokens, [8])
        self.assertEqual(multimodal_data.num_image_patches, [1])

    def test_from_pretrained_uses_processor_mixin_loading_path(self):
        processor = object()
        processor_dict = {"patch_size": 14, "spatial_merge_size": 2}
        arguments = [object(), object()]

        with (
            patch.object(PixtralProcessor, "get_processor_dict", return_value=(processor_dict, {})) as get_dict,
            patch.object(PixtralProcessor, "_get_arguments_from_pretrained", return_value=arguments) as get_args,
            patch.object(PixtralProcessor, "from_args_and_dict", return_value=processor) as from_dict,
        ):
            loaded = PixtralProcessor.from_pretrained(
                "organization/model",
                cache_dir="/tmp/cache",
                subfolder="vision",
                download_hub="modelscope",
                local_files_only=True,
            )

        self.assertIs(loaded, processor)
        get_dict.assert_called_once_with(
            "organization/model",
            cache_dir="/tmp/cache",
            subfolder="vision",
            download_hub="modelscope",
            local_files_only=True,
        )
        get_args.assert_called_once()
        from_dict.assert_called_once_with(arguments, processor_dict)


if __name__ == "__main__":
    unittest.main()
