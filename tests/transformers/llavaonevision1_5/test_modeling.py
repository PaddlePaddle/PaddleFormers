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
from types import SimpleNamespace

import numpy as np
import paddle

from paddleformers.transformers import (
    AutoConfig,
    AutoModelForConditionalGeneration,
    Llavaonevision1_5Config,
    LLaVAOneVision1_5ForConditionalGeneration,
    LLaVAOneVision1_5Model,
    LLaVAOneVision1_5TextModel,
    RiceConfig,
    RiceTransformerPretrainedModel,
)
from tests.testing_utils import gpu_device_initializer


class RiceTransformerModelTest(unittest.TestCase):
    @gpu_device_initializer(log_prefix="RiceTransformerModelTest", gpu_id=0)
    def setUp(self):
        self.config = RiceConfig(
            depth=2,
            hidden_size=32,
            embed_dim=32,
            intermediate_size=64,
            num_heads=4,
            in_channels=3,
            patch_size=14,
            spatial_merge_size=2,
            temporal_patch_size=1,
            text_hidden_size=48,
            layer_norm_eps=1e-5,
            _attn_implementation="eager",
        )

    def test_forward_shape(self):
        model = RiceTransformerPretrainedModel(self.config)
        model.eval()
        pixel_values = paddle.randn([4, 3 * 14 * 14], dtype="float32")
        grid_thw = paddle.to_tensor([[1, 2, 2]], dtype="int64")

        with paddle.no_grad():
            output = model(pixel_values, grid_thw)

        self.assertEqual(output.shape, [1, 48])


class LLaVAOneVision1_5TextModelTest(unittest.TestCase):
    @gpu_device_initializer(log_prefix="LLaVAOneVision1_5TextModelTest", gpu_id=0)
    def setUp(self):
        self.config = Llavaonevision1_5Config(
            text_config={
                "vocab_size": 99,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 64,
                "max_window_layers": 2,
                "rope_theta": 10000.0,
                "rope_scaling": {"type": "mrope", "mrope_section": [1, 1, 2]},
                "tie_word_embeddings": False,
            },
            vision_config={
                "depth": 2,
                "hidden_size": 32,
                "embed_dim": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "in_channels": 3,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "temporal_patch_size": 1,
                "text_hidden_size": 32,
            },
            vocab_size=99,
            image_token_id=95,
            video_token_id=96,
            vision_start_token_id=94,
        )

    def test_text_model_forward_shape(self):
        model = LLaVAOneVision1_5TextModel(self.config.text_config)
        model.eval()
        input_ids = paddle.randint(0, 90, [2, 5], dtype="int64")

        with paddle.no_grad():
            output = model(input_ids=input_ids, return_dict=True)

        self.assertEqual(output.last_hidden_state.shape, [2, 5, 32])

    def test_conditional_generation_text_only_shape(self):
        model = LLaVAOneVision1_5ForConditionalGeneration(self.config)
        model.eval()
        input_ids = paddle.randint(0, 90, [2, 5], dtype="int64")

        with paddle.no_grad():
            output = model(input_ids=input_ids)

        self.assertEqual(output.logits.shape, [2, 5, 99])

    def test_conditional_generation_image_shape(self):
        model = LLaVAOneVision1_5ForConditionalGeneration(self.config)
        model.eval()
        input_ids = paddle.to_tensor(
            [[1, self.config.vision_start_token_id, self.config.image_token_id, 2, 3]], dtype="int64"
        )
        pixel_values = paddle.randn([4, 3 * 14 * 14], dtype="float32")
        image_grid_thw = paddle.to_tensor([[1, 2, 2]], dtype="int64")

        with paddle.no_grad():
            output = model(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw)

        self.assertEqual(output.logits.shape, [1, 5, 99])

    def test_auto_model_for_conditional_generation_from_config(self):
        model = AutoModelForConditionalGeneration.from_config(self.config)
        self.assertIsInstance(model, LLaVAOneVision1_5Model)

    def test_auto_model_for_conditional_generation_from_pretrained(self):
        model = LLaVAOneVision1_5ForConditionalGeneration(self.config).eval()
        input_ids = paddle.to_tensor(
            [[1, self.config.vision_start_token_id, self.config.image_token_id, 2, 3]], dtype="int64"
        )
        pixel_values = paddle.randn([4, 3 * 14 * 14], dtype="float32")
        image_grid_thw = paddle.to_tensor([[1, 2, 2]], dtype="int64")
        with paddle.no_grad():
            expected = model(
                input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw
            ).logits.numpy()
        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir, safe_serialization=True)
            # Official checkpoints omit model_type and use the underscored architecture.
            config_path = os.path.join(tmp_dir, "config.json")
            with open(config_path, encoding="utf-8") as stream:
                config_dict = json.load(stream)
            config_dict.pop("model_type", None)
            config_dict["architectures"] = ["LLaVAOneVision1_5_ForConditionalGeneration"]
            with open(config_path, "w", encoding="utf-8") as stream:
                json.dump(config_dict, stream)
            self.assertIsInstance(AutoConfig.from_pretrained(tmp_dir), Llavaonevision1_5Config)
            reloaded = AutoModelForConditionalGeneration.from_pretrained(
                tmp_dir,
                load_checkpoint_format="flex_checkpoint",
            )
        self.assertIsInstance(reloaded, LLaVAOneVision1_5ForConditionalGeneration)
        reloaded.eval()
        self.assertEqual(set(model.state_dict()), set(reloaded.state_dict()))
        for name, value in model.state_dict().items():
            np.testing.assert_array_equal(value.numpy(), reloaded.state_dict()[name].numpy(), err_msg=name)
        with paddle.no_grad():
            actual = reloaded(
                input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw
            ).logits.numpy()
        np.testing.assert_array_equal(expected, actual)

    def test_generation_enables_cache_without_changing_forward_default(self):
        self.assertTrue(self.config.text_config.use_cache)
        model = LLaVAOneVision1_5ForConditionalGeneration(self.config).eval()
        input_ids = paddle.to_tensor([[1, 2, 3]], dtype="int64")
        with paddle.no_grad():
            self.assertIsNone(model(input_ids=input_ids).past_key_values)
            prepared = model.prepare_inputs_for_generation(input_ids)
            self.assertTrue(prepared["use_cache"])
            prefill = model(**prepared)
            self.assertEqual(prefill.past_key_values.get_seq_length(), 3)
            continued_ids = paddle.concat([input_ids, paddle.to_tensor([[4]], dtype="int64")], axis=-1)
            prepared = model.prepare_inputs_for_generation(continued_ids, past_key_values=prefill.past_key_values)
            self.assertEqual(list(prepared["input_ids"].shape), [1, 1])
            cached = model(**prepared)
            expected = model(input_ids=continued_ids).logits[:, -1:]
        self.assertEqual(cached.past_key_values.get_seq_length(), 4)
        np.testing.assert_allclose(cached.logits.numpy(), expected.numpy(), atol=1e-6, rtol=1e-5)

    def test_recompute_backward_disables_cache(self):
        # The official text config enables caching. Training with recompute must
        # still reproduce the uncached gradients, including an explicit cache request.
        self.config.text_config.use_cache = True
        model = LLaVAOneVision1_5TextModel(self.config.text_config)
        model.train()
        input_ids = paddle.to_tensor([[1, 2, 3, 4, 5]], dtype="int64")
        reference = model(input_ids=input_ids, return_dict=True)
        self.assertIsNone(reference.past_key_values)
        reference.last_hidden_state.square().mean().backward()
        expected = {name: param.grad.numpy().copy() for name, param in model.named_parameters()}
        model.clear_gradients()
        self.config.text_config.recompute_granularity = "full"
        self.config.text_config.recompute_method = "uniform"
        self.config.text_config.recompute_num_layers = 1
        actual = model(input_ids=input_ids, use_cache=True, return_dict=True)
        self.assertIsNone(actual.past_key_values)
        actual.last_hidden_state.square().mean().backward()
        np.testing.assert_allclose(reference.last_hidden_state.numpy(), actual.last_hidden_state.numpy(), atol=1e-6)
        for name, param in model.named_parameters():
            self.assertTrue(bool(paddle.isfinite(param.grad).all()))
            np.testing.assert_allclose(expected[name], param.grad.numpy(), rtol=1e-5, atol=1e-6, err_msg=name)

    def test_projector_freezing_and_lora_targets(self):
        from paddleformers.cli.utils.mllm_utils import (
            freeze_model_parameters,
            get_multimodel_lora_target_modules,
        )

        model = LLaVAOneVision1_5ForConditionalGeneration(self.config)
        targets = ["model.visual.merger.mlp.0", "model.visual.blocks.0.attn.qkv"]
        self.assertEqual(get_multimodel_lora_target_modules(model, targets, "freeze_aligner"), targets[1:])
        self.assertEqual(get_multimodel_lora_target_modules(model, targets, "freeze_vision"), targets[:1])
        for frozen in ("aligner", "vision"):
            freeze_model_parameters(model, f"freeze_{frozen}")
            merger_count = 0
            tower_count = 0
            for name, parameter in model.named_parameters():
                if name.startswith("model.visual.merger."):
                    merger_count += 1
                    self.assertEqual(parameter.stop_gradient, frozen == "aligner", name)
                elif name.startswith("model.visual."):
                    tower_count += 1
                    self.assertEqual(parameter.stop_gradient, frozen == "vision", name)
            self.assertGreater(merger_count, 0)
            self.assertGreater(tower_count, 0)

    def test_multimodal_template_expands_and_wraps_placeholders(self):
        from paddleformers.datasets.template.mm_plugin import get_mm_plugin

        plugin = get_mm_plugin("llavaonevision1_5", image_token="<|image_pad|>", video_token="<|video_pad|>")
        processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
        messages = [{"role": "user", "content": "First <image>, second <image>, video <video>."}]
        mm_inputs = {
            "image_grid_thw": paddle.to_tensor([[1, 2, 2], [1, 4, 2]]),
            "video_grid_thw": paddle.to_tensor([[2, 2, 2]]),
        }
        for expand, counts in ((True, (3, 2)), (False, (2, 1))):
            plugin.expand_mm_tokens = expand
            result = plugin.process_messages(messages, [None, None], [None], [], mm_inputs, processor)
            content = result[0]["content"]
            self.assertNotIn("<image>", content)
            self.assertNotIn("<video>", content)
            self.assertEqual(content.count("<|image_pad|>"), counts[0])
            self.assertEqual(content.count("<|video_pad|>"), counts[1])
            self.assertEqual(content.count("<|vision_start|>"), 3)
            self.assertEqual(content.count("<|vision_end|>"), 3)
        self.assertIn("<image>", messages[0]["content"])

    def test_collate_flattened_image_patches(self):
        from paddleformers.datasets.collate import mm_collate_fn
        from paddleformers.datasets.SFTDataset import Sequence as SFTSequence

        model = LLaVAOneVision1_5ForConditionalGeneration(self.config).eval()
        ids = [1, self.config.vision_start_token_id, self.config.image_token_id, 2, 3]
        sequences = [
            SFTSequence(
                token_ids=ids,
                position_ids=list(range(len(ids))),
                labels=[-100, -100, -100, 2, 3],
                num_examples=1,
                mm_inputs={
                    "pixel_values": paddle.ones([4, 3 * 14 * 14]),
                    "image_grid_thw": paddle.to_tensor([[1, 2, 2]], dtype="int64"),
                },
            )
            for _ in range(2)
        ]
        batch = mm_collate_fn(
            [sequences],
            template=None,
            processor=None,
            tokenizer=SimpleNamespace(pad_token_id=0),
            training_args=SimpleNamespace(
                num_nextn_predict_layers=0,
                context_parallel_size=1,
                tensor_model_parallel_size=1,
                sequence_parallel=False,
                fp8=False,
            ),
            model_args=SimpleNamespace(use_attn_mask_startend_row_indices=True, use_global_causal_attn=False),
            max_seq_len=10,
            padding_free=False,
            model=model,
        )
        self.assertEqual(batch["pixel_values"].shape, [8, 3 * 14 * 14])
        self.assertEqual(batch["image_grid_thw"].shape, [2, 3])
        with paddle.no_grad():
            output = model(**batch)
        self.assertTrue(bool(paddle.isfinite(output.loss)))


if __name__ == "__main__":
    unittest.main()
