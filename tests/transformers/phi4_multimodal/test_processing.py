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

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from paddleformers.transformers.feature_extraction_utils import FEATURE_EXTRACTOR_NAME
from paddleformers.transformers.phi4_multimodal.feature_extraction import (
    Phi4MultimodalFeatureExtractor,
)
from paddleformers.transformers.phi4_multimodal.image_processor import (
    Phi4MultimodalImageProcessor,
)
from paddleformers.transformers.phi4_multimodal.processor import Phi4MultimodalProcessor


class Phi4MultimodalProcessorTest(unittest.TestCase):
    def test_plugin_accepts_pil_and_paths_with_the_same_pixel_budget(self):
        from paddleformers.datasets.template.mm_plugin import Phi4MultimodalPlugin

        image_processor = Phi4MultimodalImageProcessor(size={"height": 28, "width": 28}, patch_size=14, dynamic_hd=4)
        processor = SimpleNamespace(image_processor=image_processor, image_max_pixels=256, image_min_pixels=64)
        plugin = Phi4MultimodalPlugin(image_token="IMG", video_token=None, audio_token=None)
        for mode in ("RGB", "L", "RGBA"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                image = Image.new(mode, (16, 32), 64)
                original_pixels = image.tobytes()
                path = str(Path(directory) / "image.png")
                image.save(path)
                with (
                    patch.object(plugin, "_img_download", wraps=plugin._img_download) as download,
                    patch.object(plugin, "_regularize_images", wraps=plugin._regularize_images) as regularize,
                ):
                    from_pil = plugin.get_mm_inputs([image], [], [], processor)
                    download.assert_not_called()
                    from_path = plugin.get_mm_inputs([path], [], [], processor)
                    download.assert_called_once_with(path)
                    self.assertEqual(regularize.call_count, 2)
                    for call in regularize.call_args_list:
                        self.assertEqual(call.kwargs, dict(image_max_pixels=256, image_min_pixels=64))
                self.assertEqual(set(from_pil), set(from_path))
                for key in from_pil:
                    np.testing.assert_array_equal(from_pil[key].numpy(), from_path[key].numpy(), err_msg=key)
                resized = plugin._preprocess_image(image, image_max_pixels=256, image_min_pixels=64)
                expected = image_processor([resized], return_tensors="pd")
                np.testing.assert_array_equal(
                    from_pil["image_pixel_values"].numpy(), expected["image_pixel_values"].numpy()
                )
                self.assertEqual(resized.size, (11, 22))
                self.assertEqual(image.mode, mode)
                self.assertEqual(image.tobytes(), original_pixels)

    def test_shifted_labels_preserve_text_after_image(self):
        from paddleformers.datasets.template.mm_plugin import BasePlugin

        plugin = BasePlugin(image_token="IMG", video_token=None, audio_token=None)
        plugin.masked_tokens = ["BOS", "IMG", "EOS"]
        processor = SimpleNamespace(tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda tokens: [10, 11, 12]))
        tokens = [1, 10, 11, 11, 12, 2, 3]
        labels = tokens[1:] + [-100]
        expected = [-100, -100, -100, -100, 2, 3, -100]
        self.assertEqual(plugin.process_tokens(tokens, processor, labels=labels), expected)
        self.assertEqual(plugin.process_tokens(tokens, processor)[1:] + [-100], expected)

    def test_feature_extractor_uses_local_kaldi_mel_filter_bank(self):
        feature_extractor = Phi4MultimodalFeatureExtractor(
            feature_size=4,
            sampling_rate=16000,
            n_fft=16,
            mel_max_frequency=7600,
        )
        expected = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.20596816, 0.79403184, 0.0, 0.0],
                [0.0, 0.27059305, 0.72940695, 0.0],
                [0.0, 0.0, 0.63353299, 0.36646701],
                [0.0, 0.0, 0.14983623, 0.85016377],
                [0.0, 0.0, 0.0, 0.75980572],
                [0.0, 0.0, 0.0, 0.43298425],
                [0.0, 0.0, 0.0, 0.15171309],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(feature_extractor.mel_filters, expected, rtol=0.0, atol=1e-7)

    def test_image_processor_save_and_reload(self):
        image_processor = Phi4MultimodalImageProcessor(
            size={"height": 28, "width": 28},
            patch_size=14,
            dynamic_hd=4,
        )

        with tempfile.TemporaryDirectory() as tmpdirname:
            image_processor.save_pretrained(tmpdirname)
            reloaded = Phi4MultimodalImageProcessor.from_pretrained(tmpdirname)

        self.assertEqual(reloaded.size, {"height": 28, "width": 28})
        self.assertEqual(reloaded.patch_size, 14)
        self.assertEqual(reloaded.dynamic_hd, 4)

    def test_uses_model_special_tokens_when_tokenizer_has_no_aliases(self):
        token_ids = {"<|endoftext10|>": 200010, "<|endoftext11|>": 200011}
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: token_ids[token])

        def fake_processor_init(processor, image_processor, feature_extractor, tokenizer, **kwargs):
            processor.image_processor = image_processor
            processor.feature_extractor = feature_extractor
            processor.tokenizer = tokenizer

        processor_module = importlib.import_module(Phi4MultimodalProcessor.__module__)
        with patch.object(
            processor_module.ProcessorMixin,
            "__init__",
            new=fake_processor_init,
        ):
            processor = Phi4MultimodalProcessor(
                image_processor=MagicMock(),
                feature_extractor=MagicMock(),
                tokenizer=tokenizer,
            )

        self.assertEqual(processor.image_token, "<|endoftext10|>")
        self.assertEqual(processor.audio_token, "<|endoftext11|>")
        self.assertEqual(processor.image_token_id, 200010)
        self.assertEqual(processor.audio_token_id, 200011)

    def test_get_arguments_resolves_remote_subfolder_config(self):
        from paddleformers.transformers import AutoTokenizer

        processor_module = importlib.import_module(Phi4MultimodalProcessor.__module__)
        with tempfile.TemporaryDirectory() as tmpdirname:
            config_path = Path(tmpdirname) / FEATURE_EXTRACTOR_NAME
            config_path.write_text(
                json.dumps(
                    {
                        "size": {"height": 336, "width": 336},
                        "patch_size": 16,
                        "feature_size": 40,
                        "sampling_rate": 8000,
                    }
                ),
                encoding="utf-8",
            )
            tokenizer = MagicMock()

            with (
                patch.object(
                    processor_module,
                    "resolve_file_path",
                    return_value=str(config_path),
                ) as resolve_mock,
                patch.object(
                    AutoTokenizer,
                    "from_pretrained",
                    return_value=tokenizer,
                ) as tokenizer_mock,
            ):
                (
                    image_processor,
                    feature_extractor,
                    loaded_tokenizer,
                ) = Phi4MultimodalProcessor._get_arguments_from_pretrained(
                    "microsoft/Phi-4-multimodal-instruct",
                    subfolder="processor",
                    cache_dir="/tmp/phi4-cache",
                    download_hub="huggingface",
                    local_files_only=True,
                )

        resolve_mock.assert_called_once_with(
            "microsoft/Phi-4-multimodal-instruct",
            FEATURE_EXTRACTOR_NAME,
            subfolder="processor",
            cache_dir="/tmp/phi4-cache",
            download_hub="huggingface",
            local_files_only=True,
            force_return=True,
        )
        tokenizer_mock.assert_called_once_with(
            "microsoft/Phi-4-multimodal-instruct",
            subfolder="processor",
            cache_dir="/tmp/phi4-cache",
            download_hub="huggingface",
            local_files_only=True,
        )
        self.assertEqual(image_processor.size, {"height": 336, "width": 336})
        self.assertEqual(image_processor.patch_size, 16)
        self.assertEqual(feature_extractor.feature_size, 40)
        self.assertEqual(feature_extractor.sampling_rate, 8000)
        self.assertIs(loaded_tokenizer, tokenizer)


if __name__ == "__main__":
    unittest.main()
