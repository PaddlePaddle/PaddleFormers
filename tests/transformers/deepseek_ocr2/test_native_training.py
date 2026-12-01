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
from types import SimpleNamespace

import numpy as np
import paddle
from PIL import Image

from paddleformers.cli.utils.llm_utils import get_lora_target_modules
from paddleformers.cli.utils.mllm_utils import (
    freeze_model_parameters,
    get_multimodel_lora_target_modules,
)
from paddleformers.datasets.collate import mm_collate_fn
from paddleformers.datasets.template.mm_plugin import DeepseekOcr2NativePlugin
from paddleformers.peft import LoRAConfig, LoRAModel
from paddleformers.transformers.deepseek_ocr2 import (
    DeepseekOcr2ForConditionalGeneration,
)
from paddleformers.transformers.deepseek_ocr2.processor import (
    DeepseekOcr2ImageProcessor,
)
from tests.transformers.deepseek_ocr2.test_native import native_config


class DeepseekOcr2NativeTrainingTest(unittest.TestCase):
    def setUp(self):
        paddle.seed(26)
        self.model = DeepseekOcr2ForConditionalGeneration(native_config())
        self.processor = SimpleNamespace(
            image_processor=DeepseekOcr2ImageProcessor(
                size={"height": 32, "width": 32}, tile_size=24, min_patches=1, max_patches=1
            ),
            image_token_id=7,
        )
        self.plugin = DeepseekOcr2NativePlugin(image_token="<image>", video_token=None, audio_token=None)

    def collate(self, packed=False):
        mm_inputs = self.plugin.get_mm_inputs([Image.new("RGB", (32, 32), "red")], [], [], self.processor)
        tokens = [1] + [7] * 289 + [2, 3]
        image = SimpleNamespace(
            token_ids=tokens,
            labels=self.plugin.process_tokens(tokens, self.processor),
            mm_inputs=mm_inputs,
        )
        text = SimpleNamespace(token_ids=[1, 4, 5, 2], labels=[1, 4, 5, 2], mm_inputs={})
        batch = mm_collate_fn(
            [[image, text]] if packed else [[image], [text]],
            template=None,
            processor=self.processor,
            tokenizer=SimpleNamespace(pad_token_id=0),
            training_args=SimpleNamespace(
                num_nextn_predict_layers=0,
                context_parallel_size=1,
                tensor_model_parallel_size=1,
                sequence_parallel=False,
                fp8=False,
            ),
            model_args=SimpleNamespace(use_attn_mask_startend_row_indices=False, use_global_causal_attn=False),
            max_seq_len=None,
            padding_free=False,
            model=self.model,
        )
        for name in ("pixel_values", "pixel_values_local", "num_local_patches"):
            np.testing.assert_array_equal(batch[name].numpy(), mm_inputs[name].numpy())
        return batch

    def test_collator_preserves_global_and_local_images(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                self.model.clear_gradients()
                result = self.model(**self.collate(packed), use_cache=False)
                self.assertIsNotNone(result.image_hidden_states)
                self.assertTrue(bool(paddle.isfinite(result.loss)))
                result.loss.backward()
                gradient = self.model.model.vision_tower.sam_encoder.patch_embed.proj.weight.grad
                self.assertIsNotNone(gradient)
                self.assertGreater(float(gradient.abs().sum()), 0)

    def test_freezing_uses_native_component_prefixes(self):
        prefixes = {
            "vision": ("model.vision_tower.",),
            "aligner": ("model.multi_modal_projector.", "model.view_separator"),
            "llm": ("model.language_model.", "lm_head."),
        }
        for component, expected in prefixes.items():
            with self.subTest(component=component):
                for parameter in self.model.parameters():
                    parameter.stop_gradient = False
                freeze_model_parameters(self.model, ["freeze_" + component])
                for name, parameter in self.model.named_parameters():
                    self.assertEqual(parameter.stop_gradient, name.startswith(expected), name)

    def test_default_lora_targets_receive_gradients(self):
        targets = get_lora_target_modules(self.model)
        filtered = get_multimodel_lora_target_modules(self.model, targets, ["freeze_vision"])
        self.assertTrue(all("vision_tower" not in target for target in filtered))
        model = LoRAModel(self.model, LoRAConfig(r=2, lora_alpha=4, target_modules=targets))
        model.mark_only_lora_as_trainable()
        model(**self.collate(), use_cache=False).loss.backward()
        for prefix in (
            "language_model",
            "vision_tower.sam_encoder",
            "vision_tower.vision_encoder",
            "multi_modal_projector",
        ):
            gradients = [p.grad for name, p in model.named_parameters() if prefix in name and "lora_B" in name]
            self.assertTrue(gradients, prefix)
            self.assertTrue(all(g is not None and bool(paddle.isfinite(g).all()) for g in gradients), prefix)
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0, prefix)

    def test_legacy_freeze_and_default_lora_still_target_all_components(self):
        from paddleformers.transformers.deepseek_ocr2 import DeepseekOCR2ForCausalLM
        from tests.transformers.deepseek_ocr2.test_modeling import (
            DeepseekOCR2ModelTester,
        )

        config = DeepseekOCR2ModelTester(
            self,
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            head_dim=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            encoder_embed_dim=32,
            encoder_depth=1,
            encoder_global_attn_indexes=[],
            decoder_layer=1,
            vision_hidden_dimension=32,
            vision_intermediate_size=64,
            image_size=32,
            image_token_id=7,
        ).get_config()
        model = DeepseekOCR2ForCausalLM(config)
        freeze_model_parameters(model, ["freeze_vision"])
        for name, parameter in model.named_parameters():
            self.assertEqual(
                parameter.stop_gradient, name.startswith(("model.sam_model.", "model.qwen2_model.")), name
            )
        targets = get_lora_target_modules(model)
        adapted = LoRAModel(model, LoRAConfig(r=2, lora_alpha=4, target_modules=targets))
        names = [name for name, _ in adapted.named_parameters() if "lora_B" in name]
        for component in ("model.layers.", "model.sam_model.", "model.qwen2_model.", "model.projector."):
            self.assertTrue(any(component in name for name in names), component)
