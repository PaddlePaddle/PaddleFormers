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
import json
import os
import tempfile
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import CLIPImageProcessor

from paddleformers.datasets.template.mm_plugin import get_mm_plugin
from paddleformers.transformers import AutoProcessor
from paddleformers.transformers.fast_vlm import FastVlmConfig
from paddleformers.transformers.llava import LlavaProcessor as PaddleLlavaProcessor


def test_template_lazy_exports_match_registered_implementations():
    import paddleformers.datasets.template as templates
    from paddleformers.datasets.template.mm_plugin import FastVlmPlugin, Lfm2VlPlugin

    assert templates.FastVlmPlugin is FastVlmPlugin
    assert templates.Lfm2VlPlugin is Lfm2VlPlugin
    assert "FastVLMPlugin" not in templates._import_structure["mm_plugin"]
    assert "FastVLMTemplate" not in templates._import_structure["template"]
    assert isinstance(get_mm_plugin("fast_vlm"), FastVlmPlugin)
    assert isinstance(get_mm_plugin("lfm2_vl"), Lfm2VlPlugin)


def components():
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "hello": 2, "world": 3, "<image>": 7}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", additional_special_tokens=["<image>"]
    )
    image_processor = CLIPImageProcessor(
        size={"shortest_edge": 128}, crop_size={"height": 128, "width": 128}, image_mean=[0.0] * 3, image_std=[1.0] * 3
    )
    return tokenizer, image_processor


def test_native_processor_matches_hf_llava_and_masks_labels():
    from transformers import CLIPImageProcessor, LlavaProcessor

    tokenizer, image_processor = components()
    processor = PaddleLlavaProcessor(image_processor, tokenizer, patch_size=64)
    reference = LlavaProcessor(
        CLIPImageProcessor(
            size={"shortest_edge": 128},
            crop_size={"height": 128, "width": 128},
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
        ),
        tokenizer,
        patch_size=64,
        vision_feature_select_strategy="full",
    )
    image = Image.fromarray(np.arange(96 * 160 * 3, dtype=np.uint8).reshape(96, 160, 3))
    prompts = ["hello <image> world", "<image> hello"]
    actual = processor(images=[image, image], text=prompts, padding=True, return_tensors="pd")
    expected = reference(images=[image, image], text=prompts, padding=True, return_tensors="np")
    for key in ("input_ids", "attention_mask", "pixel_values"):
        np.testing.assert_allclose(actual[key].numpy(), expected[key], atol=0, rtol=0)
    plugin = get_mm_plugin("fast_vlm", image_token="<image>")
    mm_inputs = plugin.get_mm_inputs([image], [], [], processor)
    np.testing.assert_array_equal(mm_inputs["pixel_values"].numpy(), expected["pixel_values"][:1])
    tokens = actual["input_ids"][0].tolist()
    labels = plugin.process_tokens(tokens, processor)
    assert labels.count(-100) == 4
    messages = [{"role": "user", "content": "hello <image>"}]
    expanded = plugin.process_messages(
        messages, [image], [], [], {"pixel_values": actual["pixel_values"][:1]}, processor
    )
    assert expanded[0]["content"].count("<image>") == 4
    assert messages[0]["content"].count("<image>") == 1


@pytest.mark.parametrize("image_mode", ["RGB", "L", "RGBA"])
@pytest.mark.parametrize("source", ["path", "url"])
def test_plugin_accepts_pil_and_string_images_without_mutating_inputs(tmp_path, image_mode, source):
    tokenizer, image_processor = components()
    processor = PaddleLlavaProcessor(image_processor, tokenizer, patch_size=64)
    plugin = get_mm_plugin("fast_vlm", image_token="<image>")
    image = Image.new(image_mode, (96, 160), 64)
    original_pixels = image.tobytes()
    image_path = tmp_path / "image.png"
    image.save(image_path)
    content = io.BytesIO()
    image.save(content, format="PNG")
    location = str(image_path) if source == "path" else "https://example.test/image.png"
    expected = image_processor([image.convert("RGB"), image.convert("RGB")], return_tensors="np")
    with (
        patch(
            "paddleformers.datasets.template.mm_plugin.requests.get", return_value=Mock(content=content.getvalue())
        ) as get,
        patch.object(plugin, "_img_download", wraps=plugin._img_download) as download,
    ):
        actual = plugin.get_mm_inputs([image, location], [], [], processor)
    download.assert_called_once_with(location)
    if source == "url":
        get.assert_called_once_with(location)
    else:
        get.assert_not_called()
    np.testing.assert_array_equal(actual["pixel_values"].numpy(), expected["pixel_values"])
    assert image.mode == image_mode
    assert image.tobytes() == original_pixels


def test_processor_validates_missing_images_and_truncation():
    tokenizer, image_processor = components()
    processor = PaddleLlavaProcessor(image_processor, tokenizer, patch_size=64)
    image = Image.new("RGB", (128, 128))
    with pytest.raises(ValueError, match="require images"):
        processor(text="hello <image>")
    with pytest.raises(ValueError, match="each image placeholder"):
        processor(images=[image, image], text="<image>")
    with pytest.raises(ValueError, match="truncation"):
        processor(images=image, text="hello <image>", truncation=True, max_length=2)


def test_plugin_rejects_mismatched_placeholder_and_preserves_labels():
    tokenizer, image_processor = components()
    processor = PaddleLlavaProcessor(image_processor, tokenizer, patch_size=64)
    plugin = get_mm_plugin("fast_vlm", image_token="<image>")
    assert plugin.process_tokens([2, 7, 3], processor, labels=[-100, 7, 3]) == [-100, -100, 3]
    processor.image_token = "<different>"
    with pytest.raises(ValueError, match="tokens must match"):
        plugin.process_messages([{"role": "user", "content": "<image>"}], [object()], [], [], {}, processor)


def test_auto_processor_loads_native_hf_processor_name():
    from transformers import CLIPImageProcessor, LlavaProcessor

    tokenizer, image_processor = components()
    reference = LlavaProcessor(
        CLIPImageProcessor(
            size={"shortest_edge": 128},
            crop_size={"height": 128, "width": 128},
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
        ),
        tokenizer,
        patch_size=64,
        vision_feature_select_strategy="full",
    )
    with tempfile.TemporaryDirectory() as directory:
        reference.save_pretrained(directory)
        FastVlmConfig().save_pretrained(directory)
        actual = AutoProcessor.from_pretrained(directory)
        assert isinstance(actual, PaddleLlavaProcessor)
        batch = actual(images=Image.new("RGB", (128, 128)), text="hello <image>", return_tensors="pd")
        assert batch["input_ids"].tolist()[0].count(7) == 4


@pytest.mark.parametrize("strategy", [None, "full"])
@pytest.mark.parametrize("legacy_serialization", [False, True])
def test_saved_processor_loads_in_paddle_and_transformers(strategy, legacy_serialization):
    from transformers import AutoProcessor as HFAutoProcessor

    tokenizer, image_processor = components()
    processor = PaddleLlavaProcessor(
        image_processor, tokenizer, patch_size=64, vision_feature_select_strategy=strategy
    )
    image = Image.new("RGB", (96, 160), "red")
    expected = processor(images=image, text="hello <image>", return_tensors="np")
    with tempfile.TemporaryDirectory() as directory:
        FastVlmConfig().save_pretrained(directory)
        processor.save_pretrained(directory, legacy_serialization=legacy_serialization)
        with open(os.path.join(directory, "processor_config.json")) as handle:
            assert json.load(handle)["processor_class"] == "LlavaProcessor"
        with open(os.path.join(directory, "tokenizer_config.json")) as handle:
            assert json.load(handle)["processor_class"] == processor.serialized_processor_class
        for restored in (AutoProcessor.from_pretrained(directory), HFAutoProcessor.from_pretrained(directory)):
            actual = restored(images=image, text="hello <image>", return_tensors="np")
            for key in ("input_ids", "attention_mask", "pixel_values"):
                np.testing.assert_array_equal(actual[key], expected[key])
    default = PaddleLlavaProcessor(
        image_processor,
        tokenizer,
        patch_size=64,
        vision_feature_select_strategy="default",
        num_additional_image_tokens=1,
    )
    assert default.image_token_count({"pixel_values": np.zeros([1, 3, 128, 128])}) == 4


def test_auto_processor_reuses_config_and_preserves_standalone_llava_fallback():
    tokenizer, image_processor = components()
    processor = PaddleLlavaProcessor(image_processor, tokenizer, patch_size=64)
    with tempfile.TemporaryDirectory() as directory:
        processor.save_pretrained(directory)
        with patch("paddleformers.transformers.auto.processing.AutoConfig.from_pretrained") as load_config:
            actual = AutoProcessor.from_pretrained(directory, config=FastVlmConfig())
            assert isinstance(actual, PaddleLlavaProcessor)
            load_config.assert_not_called()
        with patch(
            "paddleformers.transformers.auto.processing.AutoConfig.from_pretrained",
            side_effect=ValueError("unsupported model type"),
        ):
            restored = AutoProcessor.from_pretrained(directory)
        assert isinstance(restored, PaddleLlavaProcessor)
        assert restored.tokenizer.get_vocab() == tokenizer.get_vocab()
