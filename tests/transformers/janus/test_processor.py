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

import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import paddle
from PIL import Image

from paddleformers.datasets.template.mm_plugin import JanusPlugin
from paddleformers.transformers import AutoImageProcessor, JanusImageProcessor, JanusProcessor

try:
    import sentencepiece as spm
except ImportError:
    spm = None


class JanusImageProcessorTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.full((8, 16, 3), 127, dtype=np.uint8))
        self.processor = JanusImageProcessor(
            size={"height": 16, "width": 16},
            min_size=4,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            background_color=[127, 127, 127],
        )

    def test_resize_and_pad_to_square(self):
        inputs = self.processor(self.image, return_tensors="pd")
        pixel_values = inputs["pixel_values"]
        self.assertEqual(tuple(pixel_values.shape), (1, 3, 16, 16))
        self.assertEqual(pixel_values.dtype, paddle.float32)
        # padded top/bottom rows should use the background color (127/255)
        expected_bg = (127 / 255 - 0.5) / 0.5
        self.assertAlmostEqual(float(pixel_values[0, 0, 0, 0]), expected_bg, places=5)

    def test_local_image_path_is_supported(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as image_file:
            self.image.save(image_file.name)
            inputs = self.processor(image_file.name, return_tensors="pd")
        self.assertEqual(tuple(inputs["pixel_values"].shape), (1, 3, 16, 16))

    def test_save_load_with_auto_image_processor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.processor.save_pretrained(tmpdir)
            reloaded = AutoImageProcessor.from_pretrained(tmpdir)
        self.assertIsInstance(reloaded, JanusImageProcessor)


class JanusPluginTest(unittest.TestCase):
    def setUp(self):
        self.plugin = JanusPlugin(image_token="<image_placeholder>", video_token=None, audio_token=None)
        self.processor = SimpleNamespace(num_image_tokens=4, image_processor=object())

    def test_process_messages_expands_image_tokens(self):
        messages = self.plugin.process_messages(
            messages=[{"content": "before <image> after"}],
            images=[object()],
            videos=[],
            audios=[],
            mm_inputs={},
            processor=self.processor,
        )
        content = messages[0]["content"]
        self.assertEqual(content.count("<image_placeholder>"), 4)
        self.assertIn("<begin_of_image>", content)
        self.assertIn("<end_of_image>", content)
        self.assertIn("before", content)
        self.assertIn("after", content)

    def test_process_messages_rejects_image_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "number of images"):
            self.plugin.process_messages(
                messages=[{"content": "<image><image>"}],
                images=[object()],
                videos=[],
                audios=[],
                mm_inputs={},
                processor=self.processor,
            )


@unittest.skipIf(spm is None, "sentencepiece is required to build the tiny tokenizer")
class JanusProcessorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        from paddleformers.transformers import LlamaTokenizer

        cls.tmpdir = tempfile.TemporaryDirectory()
        corpus = os.path.join(cls.tmpdir.name, "corpus.txt")
        with open(corpus, "w") as f:
            f.write("hello world user assistant image placeholder begin end\n" * 20)
        prefix = os.path.join(cls.tmpdir.name, "tokenizer")
        spm.SentencePieceTrainer.train(
            input=corpus,
            model_prefix=prefix,
            vocab_size=120,
            model_type="bpe",
            character_coverage=1.0,
            bos_id=1,
            eos_id=2,
            unk_id=0,
            pad_id=3,
            minloglevel=2,
        )
        tokenizer = LlamaTokenizer(vocab_file=prefix + ".model")
        tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    "<image_placeholder>",
                    "<begin_of_image>",
                    "<end_of_image>",
                    "<|User|>",
                    "<|Assistant|>",
                ]
            }
        )
        tokenizer.image_token = "<image_placeholder>"
        tokenizer.boi_token = "<begin_of_image>"
        tokenizer.eoi_token = "<end_of_image>"
        cls.tokenizer = tokenizer
        cls.processor = JanusProcessor(
            image_processor=JanusImageProcessor(
                size={"height": 16, "width": 16},
                min_size=4,
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5],
            ),
            tokenizer=tokenizer,
            num_image_tokens=4,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_processor_expands_image_tokens(self):
        image = Image.fromarray(np.full((8, 16, 3), 127, dtype=np.uint8))
        inputs = self.processor(
            images=[image],
            text=["<|User|>: <image_placeholder>\n\n<|Assistant|>: "],
            return_tensors="pd",
        )
        input_ids = inputs["input_ids"].numpy().tolist()[0]
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        self.assertEqual(tokens.count("<image_placeholder>"), 4)
        self.assertIn("<begin_of_image>", tokens)
        self.assertIn("<end_of_image>", tokens)
        self.assertEqual(tuple(inputs["pixel_values"].shape), (1, 3, 16, 16))


if __name__ == "__main__":
    unittest.main()
