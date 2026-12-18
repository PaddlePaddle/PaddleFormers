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

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from paddleformers.transformers import (
    AutoImageProcessor,
    AutoProcessor,
    InternVLImageProcessor,
    InternVLProcessor,
)
from paddleformers.transformers.internvl.image_processor import _to_pil_image


class InternVLProcessorTest(unittest.TestCase):
    def _save_tiny_tokenizer(self, tmpdir):
        tokenizer = Tokenizer(
            WordLevel(
                {
                    "<unk>": 0,
                    "<IMG_CONTEXT>": 1,
                    "<image>": 2,
                    "Describe": 3,
                    "the": 4,
                    "image": 5,
                    "shortly.": 6,
                },
                unk_token="<unk>",
            )
        )
        tokenizer.pre_tokenizer = Whitespace()
        fast_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            unk_token="<unk>",
            additional_special_tokens=["<IMG_CONTEXT>", "<image>"],
        )
        fast_tokenizer.save_pretrained(tmpdir)

        tokenizer_config_path = os.path.join(tmpdir, "tokenizer_config.json")
        with open(tokenizer_config_path, encoding="utf-8") as tokenizer_config_file:
            tokenizer_config = json.load(tokenizer_config_file)
        tokenizer_config["tokenizer_class"] = "Qwen2TokenizerFast"
        with open(tokenizer_config_path, "w", encoding="utf-8") as tokenizer_config_file:
            json.dump(tokenizer_config, tokenizer_config_file)

    def test_dynamic_image_preprocess(self):
        image_processor = InternVLImageProcessor(size={"height": 28, "width": 28}, max_patches=2)
        image = Image.new("RGB", (40, 20), (127, 64, 32))

        outputs = image_processor(images=image, return_tensors="pd")

        self.assertEqual(outputs["num_patches_list"], [3])
        self.assertEqual(list(outputs["pixel_values"].shape), [3, 3, 28, 28])
        self.assertEqual(list(outputs["image_flags"].shape), [3, 1])

    def test_do_convert_rgb(self):
        gray_image = Image.new("L", (20, 20), 128)

        self.assertEqual(_to_pil_image(gray_image).mode, "RGB")
        self.assertEqual(_to_pil_image(gray_image, do_convert_rgb=False).mode, "L")
        outputs = InternVLImageProcessor(size={"height": 28, "width": 28}, max_patches=1)(
            images=gray_image, return_tensors="pd"
        )
        self.assertEqual(list(outputs["pixel_values"].shape), [1, 3, 28, 28])
        # Without conversion a non-RGB image cannot be normalized with the 3-channel mean/std.
        image_processor = InternVLImageProcessor(size={"height": 28, "width": 28}, max_patches=1)
        for image in (gray_image, Image.new("RGBA", (20, 20))):
            with self.subTest(mode=image.mode):
                with self.assertRaisesRegex(ValueError, "do_convert_rgb"):
                    image_processor(images=image, do_convert_rgb=False)
        rgb_outputs = image_processor(images=Image.new("RGB", (20, 20)), do_convert_rgb=False)
        self.assertEqual(list(rgb_outputs["pixel_values"].shape), [1, 3, 28, 28])

    def test_multi_image_call_kwargs_apply_to_every_image(self):
        image_processor = InternVLImageProcessor(size={"height": 28, "width": 28}, max_patches=12, use_thumbnail=True)
        images = [
            Image.new("RGB", (80, 20), (127, 64, 32)),
            Image.new("RGB", (20, 80), (32, 64, 127)),
        ]

        outputs = image_processor(images=images, return_tensors="pd", max_patches=1, use_thumbnail=False)

        self.assertEqual(outputs["num_patches_list"], [1, 1])
        self.assertEqual(list(outputs["pixel_values"].shape), [2, 3, 28, 28])

    def test_auto_image_processor_dispatches_internvl_compat_config(self):
        image = Image.new("RGB", (80, 20), (127, 64, 32))
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "preprocessor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump(
                    {
                        "image_processor_type": "GotOcr2ImageProcessorFast",
                        "processor_class": "InternVLProcessor",
                        "size": {"height": 28, "width": 28},
                        "max_patches": 2,
                        "use_thumbnail": True,
                    },
                    config_file,
                )

            image_processor = AutoImageProcessor.from_pretrained(
                tmpdir, download_hub="huggingface", local_files_only=True
            )
            outputs = image_processor(images=image, return_tensors="pd")

        self.assertIsInstance(image_processor, InternVLImageProcessor)
        self.assertEqual(outputs["num_patches_list"], [3])
        self.assertEqual(list(outputs["pixel_values"].shape), [3, 3, 28, 28])

    def test_auto_processor_resolves_internvl_processor_from_preprocessor_config(self):
        processor = object()
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "preprocessor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump({"processor_class": "InternVLProcessor"}, config_file)

            with patch.object(InternVLProcessor, "from_pretrained", return_value=processor) as from_pretrained:
                actual = AutoProcessor.from_pretrained(tmpdir, download_hub="huggingface", local_files_only=True)

        self.assertIs(actual, processor)
        from_pretrained.assert_called_once_with(
            tmpdir, trust_remote_code=None, download_hub="huggingface", _from_auto=True, local_files_only=True
        )

    def test_auto_processor_checkpoint_chat_template(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._save_tiny_tokenizer(tmpdir)
            with open(os.path.join(tmpdir, "processor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump({"processor_class": "InternVLProcessor", "image_seq_length": 4}, config_file)
            with open(os.path.join(tmpdir, "preprocessor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump(
                    {
                        "image_processor_type": "InternVLImageProcessor",
                        "size": {"height": 28, "width": 28},
                    },
                    config_file,
                )
            with open(os.path.join(tmpdir, "chat_template.jinja"), "w", encoding="utf-8") as template_file:
                template_file.write(
                    "{% for message in messages %}"
                    "{{ message['role'] }}: {{ message['content'] }}"
                    "{% endfor %}"
                    "{% if add_generation_prompt %}assistant: {% endif %}"
                )

            processor = AutoProcessor.from_pretrained(tmpdir, download_hub="huggingface", local_files_only=True)
            messages = [{"role": "user", "content": "<image>\nDescribe the image shortly."}]

            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        self.assertIsInstance(processor, InternVLProcessor)
        self.assertIsNotNone(processor.chat_template)
        self.assertIn("Describe the image shortly.", rendered)

    def test_processor_output_excludes_num_patches_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._save_tiny_tokenizer(tmpdir)
            with open(os.path.join(tmpdir, "processor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump({"processor_class": "InternVLProcessor", "image_seq_length": 4}, config_file)
            with open(os.path.join(tmpdir, "preprocessor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump(
                    {
                        "image_processor_type": "InternVLImageProcessor",
                        "size": {"height": 28, "width": 28},
                        "max_patches": 1,
                        "use_thumbnail": False,
                    },
                    config_file,
                )
            processor = AutoProcessor.from_pretrained(tmpdir, download_hub="huggingface", local_files_only=True)
            image = Image.new("RGB", (28, 28), (127, 64, 32))

            outputs = processor(images=image, text="<image>\nDescribe the image shortly.", return_tensors="pd")

        self.assertNotIn("num_patches_list", outputs)
        self.assertIn("pixel_values", outputs)
        self.assertIn("image_flags", outputs)
        self.assertIn("input_ids", outputs)

    def test_expand_image_tokens(self):
        processor = InternVLProcessor.__new__(InternVLProcessor)
        processor.image_seq_length = 4
        processor.image_token = "<image>"
        processor.img_start_token = "<img>"
        processor.img_end_token = "</img>"
        processor.img_context_token = "<IMG_CONTEXT>"

        expanded = processor._expand_image_tokens(["<image>\nDescribe."], [3])

        self.assertEqual(expanded[0].count("<img>"), 1)
        self.assertEqual(expanded[0].count("</img>"), 1)
        self.assertEqual(expanded[0].count("<IMG_CONTEXT>"), 12)

    def test_sft_plugin_matches_processor(self):
        import numpy as np

        from paddleformers.datasets.template.template import TEMPLATES

        images = [Image.new("RGB", (56, 28), (127, 64, 32)), Image.new("RGB", (28, 28), (1, 2, 3))]
        messages = [
            {"role": "user", "content": "<image>\nDescribe the image shortly."},
            {"role": "assistant", "content": "Two blocks."},
            {"role": "user", "content": "<image>\nAnd this one?"},
            {"role": "assistant", "content": "One block."},
        ]
        from paddleformers.datasets.template import InternVLPlugin

        plugin = TEMPLATES["internvl3_5"].mm_plugin
        self.assertIsInstance(plugin, InternVLPlugin)
        with tempfile.TemporaryDirectory() as tmpdir:
            self._save_tiny_tokenizer(tmpdir)
            with open(os.path.join(tmpdir, "processor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump({"processor_class": "InternVLProcessor", "image_seq_length": 4}, config_file)
            with open(os.path.join(tmpdir, "preprocessor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump(
                    {
                        "image_processor_type": "InternVLImageProcessor",
                        "size": {"height": 28, "width": 28},
                        "max_patches": 2,
                    },
                    config_file,
                )
            processor = AutoProcessor.from_pretrained(tmpdir, download_hub="huggingface", local_files_only=True)
            # SFT samples reference images by path.
            image_paths = []
            for index, image in enumerate(images):
                image_paths.append(os.path.join(tmpdir, f"{index}.png"))
                image.save(image_paths[-1])

            mm_inputs = plugin.get_mm_inputs(image_paths, [], [], processor)
            processed = plugin.process_messages(messages, image_paths, [], [], mm_inputs, processor)
            with self.assertRaisesRegex(ValueError, "does not match"):
                plugin.process_messages(messages[:2], image_paths, [], [], mm_inputs, processor)

        # Same tiles and the same expanded image tokens as InternVLProcessor.
        expected = processor.image_processor(images)
        np.testing.assert_allclose(mm_inputs["pixel_values"].numpy(), expected["pixel_values"])
        self.assertEqual(mm_inputs["num_patches_list"], expected["num_patches_list"])
        self.assertNotIn("image_flags", mm_inputs)
        joined = processor._expand_image_tokens(
            [messages[0]["content"] + "|" + messages[2]["content"]], expected["num_patches_list"]
        )[0]
        self.assertEqual(processed[0]["content"] + "|" + processed[2]["content"], joined)
        self.assertEqual(processed[1], messages[1])

    # InternVL3 checkpoints: a legacy CLIP feature extractor config (int `size`), no `processor_class` anywhere,
    # no processor_config.json, and the chat template only in tokenizer_config.json.
    INTERNVL3_PREPROCESSOR_CONFIG = {
        "crop_size": 28,
        "do_center_crop": True,
        "do_normalize": True,
        "do_resize": True,
        "feature_extractor_type": "CLIPFeatureExtractor",
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "resample": 3,
        "size": 28,
    }
    INTERNVL3_CHAT_TEMPLATE = (
        "{% if messages[0]['role'] != 'system' %}system: default prompt\n{% endif %}"
        "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )

    def _save_internvl3_style_checkpoint(self, tmpdir, model_type="internvl_chat"):
        self._save_tiny_tokenizer(tmpdir)
        tokenizer_config_path = os.path.join(tmpdir, "tokenizer_config.json")
        with open(tokenizer_config_path, encoding="utf-8") as tokenizer_config_file:
            tokenizer_config = json.load(tokenizer_config_file)
        tokenizer_config["chat_template"] = self.INTERNVL3_CHAT_TEMPLATE
        self.assertNotIn("processor_class", tokenizer_config)
        with open(tokenizer_config_path, "w", encoding="utf-8") as tokenizer_config_file:
            json.dump(tokenizer_config, tokenizer_config_file)
        with open(os.path.join(tmpdir, "preprocessor_config.json"), "w", encoding="utf-8") as config_file:
            json.dump(self.INTERNVL3_PREPROCESSOR_CONFIG, config_file)
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as config_file:
            json.dump({"model_type": model_type, "llm_config": {"model_type": "qwen2"}}, config_file)

    def test_image_processor_accepts_int_size(self):
        image_processor = InternVLImageProcessor(size=28, max_patches=2)
        self.assertEqual(image_processor.size, {"height": 28, "width": 28})
        outputs = image_processor(images=Image.new("RGB", (80, 20), (127, 64, 32)), return_tensors="pd")
        self.assertEqual(list(outputs["pixel_values"].shape), [3, 3, 28, 28])

    def test_auto_image_processor_uses_internvl_for_legacy_clip_config(self):
        image = Image.new("RGB", (80, 20), (127, 64, 32))
        with tempfile.TemporaryDirectory() as tmpdir:
            self._save_internvl3_style_checkpoint(tmpdir)
            image_processor = AutoImageProcessor.from_pretrained(
                tmpdir, download_hub="huggingface", local_files_only=True
            )
            outputs = image_processor(images=image, max_patches=2, return_tensors="pd")

        # Not the CLIPImageProcessor the legacy config names: that one would resize and center crop to one image.
        self.assertIsInstance(image_processor, InternVLImageProcessor)
        self.assertEqual(image_processor.size, {"height": 28, "width": 28})
        self.assertEqual(outputs["num_patches_list"], [3])
        self.assertEqual(list(outputs["pixel_values"].shape), [3, 3, 28, 28])

    def test_auto_image_processor_keeps_clip_for_other_model_types(self):
        # The special case is limited to `internvl_chat`.
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "preprocessor_config.json"), "w", encoding="utf-8") as config_file:
                json.dump(self.INTERNVL3_PREPROCESSOR_CONFIG, config_file)
            for model_type in ("clip", None):
                with self.subTest(model_type=model_type):
                    config_path = os.path.join(tmpdir, "config.json")
                    if model_type is None:
                        os.remove(config_path)
                    else:
                        with open(config_path, "w", encoding="utf-8") as config_file:
                            json.dump({"model_type": model_type}, config_file)
                    image_processor = AutoImageProcessor.from_pretrained(
                        tmpdir, download_hub="huggingface", local_files_only=True
                    )
                    self.assertNotIsInstance(image_processor, InternVLImageProcessor)
                    self.assertTrue(type(image_processor).__name__.startswith("CLIPImageProcessor"))

    def test_auto_processor_resolves_internvl_processor_from_model_type(self):
        image = Image.new("RGB", (28, 28), (127, 64, 32))
        with tempfile.TemporaryDirectory() as tmpdir:
            self._save_internvl3_style_checkpoint(tmpdir)
            processor = AutoProcessor.from_pretrained(tmpdir, download_hub="huggingface", local_files_only=True)
            messages = [{"role": "user", "content": "<image>\nDescribe the image shortly."}]
            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            outputs = processor(images=image, text="<image>\nDescribe the image shortly.", return_tensors="pd")

        # Not a bare tokenizer: `internvl_chat` is looked up in the PaddleFormers processor table.
        self.assertIsInstance(processor, InternVLProcessor)
        self.assertIsInstance(processor.image_processor, InternVLImageProcessor)
        # The id comes from the tokenizer, whatever the checkpoint.
        self.assertEqual(processor.img_context_token_id, 1)
        # The chat template of tokenizer_config.json is used, including its default system prompt.
        self.assertEqual(rendered, "system: default prompt\nuser: <image>\nDescribe the image shortly.\nassistant: ")
        self.assertEqual(list(outputs["pixel_values"].shape), [1, 3, 28, 28])
        self.assertEqual(int((outputs["input_ids"] == 1).sum()), processor.image_seq_length)

    def test_processor_without_tokenizer_has_no_img_context_token_id(self):
        # There is no default id: it differs between the InternVL3 and InternVL3.5 tokenizers.
        with patch("paddleformers.transformers.processing_utils.ProcessorMixin.__init__", return_value=None):
            self.assertIsNone(InternVLProcessor(image_processor=None, tokenizer=None).img_context_token_id)

    def test_internvl3_sft_template(self):
        from paddleformers.datasets.template import InternVLPlugin
        from paddleformers.datasets.template.template import TEMPLATES

        # InternVL3 has a default system prompt, InternVL3.5 has none; both expand images the same way.
        self.assertIn("InternVL", TEMPLATES["internvl3"].default_system)
        self.assertFalse(TEMPLATES["internvl3_5"].default_system)
        for name in ("internvl3", "internvl3_5"):
            self.assertIsInstance(TEMPLATES[name].mm_plugin, InternVLPlugin)
            self.assertEqual(TEMPLATES[name].format_user.slots, TEMPLATES["internvl3_5"].format_user.slots)


if __name__ == "__main__":
    unittest.main()
