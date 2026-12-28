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

import paddle

from paddleformers.transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForConditionalGeneration,
    JanusConfig,
    JanusForConditionalGeneration,
    JanusModel,
    JanusVisionConfig,
)
from paddleformers.transformers.llama.configuration import LlamaConfig


def tiny_janus_config():
    return JanusConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 32,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "fuse_rms_norm": False,
        },
        vision_config={
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 8,
            "patch_size": 4,
            "mlp_ratio": 2.0,
            "projection_dim": 16,
            "depth": 2,
            "num_image_tokens": 4,
            "hidden_act": "gelu",
            "attention_bias": True,
            "use_qk_norm": False,
        },
        vq_config={
            "embed_dim": 8,
            "num_embeddings": 16,
            "latent_channels": 8,
            "num_patches": 2,
            "projection_dim": 16,
            "image_token_embed_dim": 16,
        },
        image_token_id=5,
    )


class JanusModelTest(unittest.TestCase):
    def test_config_defaults_and_round_trip(self):
        config = tiny_janus_config()
        self.assertEqual(config.model_type, "janus")
        self.assertEqual(config.text_config.model_type, "llama")
        self.assertEqual(config.vision_config.model_type, "janus_vision_model")
        self.assertEqual(config.vq_config.model_type, "janus_vqgan")
        self.assertEqual(config.vision_config.intermediate_size, 16)
        self.assertFalse(config.vision_config.vision_use_head)
        self.assertEqual(config.vq_config.num_patches, 2)
        self.assertEqual(config.image_token_id, 5)
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            loaded = JanusConfig.from_pretrained(tmpdir)
        self.assertIsInstance(loaded, JanusConfig)
        self.assertIsInstance(loaded.text_config, LlamaConfig)
        self.assertIsInstance(loaded.vision_config, JanusVisionConfig)
        self.assertEqual(loaded.text_config.vocab_size, 64)
        self.assertEqual(loaded.image_token_id, 5)

    def test_auto_classes_resolve_local_config(self):
        config = tiny_janus_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            self.assertIsInstance(AutoConfig.from_pretrained(tmpdir), JanusConfig)
        self.assertIsInstance(AutoModel.from_config(config), JanusModel)
        self.assertIsInstance(AutoModelForConditionalGeneration.from_config(config), JanusForConditionalGeneration)

    def test_text_and_image_forward(self):
        config = tiny_janus_config()
        model = JanusForConditionalGeneration(config).eval()
        input_ids = paddle.to_tensor([[1, 5, 5, 5, 5, 2]], dtype="int64")
        pixel_values = paddle.randn([1, 3, 8, 8], dtype="float32")
        with paddle.no_grad():
            outputs = model(input_ids=input_ids, pixel_values=pixel_values, return_dict=True)
        self.assertEqual(tuple(outputs.logits.shape), (1, 6, 64))
        self.assertEqual(tuple(outputs.image_hidden_states.shape), (1, 4, 16))

    def test_loss_uses_labels_without_extra_shift(self):
        config = tiny_janus_config()
        model = JanusForConditionalGeneration(config).eval()
        input_ids = paddle.to_tensor([[1, 5, 5, 5, 5, 2]], dtype="int64")
        labels = paddle.to_tensor([[-100, -100, 5, 5, 5, 2]], dtype="int64")
        pixel_values = paddle.randn([1, 3, 8, 8], dtype="float32")
        with paddle.no_grad():
            outputs = model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                labels=labels,
                return_dict=True,
            )
            expected_loss, _ = model.criterion(outputs.logits, labels)
        self.assertIsNotNone(outputs.loss)
        self.assertTrue(paddle.allclose(outputs.loss, expected_loss))

    def test_image_token_count_mismatch_raises(self):
        model = JanusForConditionalGeneration(tiny_janus_config())
        input_ids = paddle.to_tensor([[1, 5, 5, 2]], dtype="int64")
        pixel_values = paddle.randn([1, 3, 8, 8], dtype="float32")
        with self.assertRaisesRegex(ValueError, "Image features and image tokens do not match"):
            model(input_ids=input_ids, pixel_values=pixel_values, return_dict=True)

    def test_generation_only_runs_vision_on_prefill(self):
        paddle.seed(0)
        config = tiny_janus_config()
        config.eos_token_id = None
        config.text_config.eos_token_id = None
        model = JanusForConditionalGeneration(config).eval()
        input_ids = paddle.to_tensor([[1, 5, 5, 5, 5, 2]], dtype="int64")
        pixel_values = paddle.randn([1, 3, 8, 8], dtype="float32")
        vision_calls = []
        hook = model.model.vision_model.register_forward_post_hook(lambda layer, inputs, outputs: vision_calls.append(1))
        try:
            with paddle.no_grad():
                outputs = model.generate(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    max_new_tokens=3,
                    use_cache=True,
                    decode_strategy="greedy_search",
                )
        finally:
            hook.remove()
        generated = outputs[0] if isinstance(outputs, tuple) else outputs
        self.assertEqual(tuple(generated.shape), (1, 3))
        self.assertEqual(len(vision_calls), 1)

    def test_aoa_and_inverse_aoa_cover_parameters(self):
        config = tiny_janus_config()
        model = JanusForConditionalGeneration(config)
        aoa_statements = model._gen_aoa_config(config)["aoa_statements"]
        self.assertTrue(
            any("self_attn.projection_layer.weight^T -> model.vision_model" in s for s in aoa_statements)
        )
        self.assertTrue(any("lm_head.weight -> lm_head.weight" in s for s in aoa_statements))
        targets = {statement.split("->")[-1].strip() for statement in aoa_statements}
        for key in model.state_dict():
            if "rotary_emb.inv_freq" in key:
                continue
            self.assertIn(key, targets, f"missing AOA mapping for {key}")
        inverse = model._gen_inv_aoa_config(config)["aoa_statements"]
        self.assertTrue(any("model.vision_model" in s and "out_proj" in s for s in inverse))

    def test_vision_unsupported_options_raise(self):
        config = tiny_janus_config()
        config.vision_config.use_qk_norm = True
        with self.assertRaisesRegex(NotImplementedError, "use_qk_norm"):
            JanusForConditionalGeneration(config)
        config = tiny_janus_config()
        config.vision_config.attention_bias = False
        with self.assertRaisesRegex(NotImplementedError, "attention_bias"):
            JanusForConditionalGeneration(config)


if __name__ == "__main__":
    unittest.main()
