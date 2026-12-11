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

from __future__ import annotations

import copy
import tempfile
import unittest
from unittest import mock

import paddle
import paddle.nn.functional as F

from paddleformers.cli.utils.llm_utils import get_lora_target_modules
from paddleformers.cli.utils.mllm_utils import (
    freeze_model_parameters,
    get_multimodel_lora_target_modules,
)
from paddleformers.nn.criterion import CriterionLayer
from paddleformers.peft import LoRAConfig, LoRAModel
from paddleformers.transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForConditionalGeneration,
    Ovis2Config,
    Ovis2ForConditionalGeneration,
    Ovis2Model,
    Ovis2VisionConfig,
    Ovis2VisionModel,
)
from paddleformers.transformers.ovis2.modeling import (
    Ovis2ModelOutputWithPast,
    Ovis2VisionAttention,
)
from tests.transformers.test_configuration_common import ConfigTester


class Ovis2ModelTester:
    def __init__(self, parent):
        self.parent = parent
        self.batch_size = 2
        self.seq_length = 12
        self.vocab_size = 64
        self.hidden_size = 32
        self.image_size = 16
        self.patch_size = 4
        self.hidden_stride = 2
        self.image_token_id = 1
        self.visual_indicator_token_ids = [2, 3, 4, 5, 6]
        self.image_seq_length = (self.image_size // (self.patch_size * self.hidden_stride)) ** 2

    def get_config(self):
        return Ovis2Config(
            text_config={
                "model_type": "qwen2",
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 64,
                "pad_token_id": 0,
                "tie_word_embeddings": True,
                "fuse_rms_norm": False,
            },
            vision_config={
                "image_size": self.image_size,
                "patch_size": self.patch_size,
                "num_channels": 3,
                "hidden_size": self.hidden_size,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 32,
                "hidden_stride": self.hidden_stride,
                "num_visual_indicator_tokens": len(self.visual_indicator_token_ids),
                "tokenize_function": "softmax",
            },
            image_token_id=self.image_token_id,
            visual_indicator_token_ids=self.visual_indicator_token_ids,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            tie_word_embeddings=True,
        )

    def prepare_inputs(self):
        input_ids = paddle.randint(
            7,
            self.vocab_size,
            shape=[self.batch_size, self.seq_length],
            dtype="int64",
        )
        input_ids[:, 1 : 1 + self.image_seq_length] = self.image_token_id
        input_ids[:, 1 + self.image_seq_length] = self.visual_indicator_token_ids[0]
        attention_mask = paddle.ones_like(input_ids)
        pixel_values = paddle.randn([self.batch_size, 3, self.image_size, self.image_size], dtype="float32")
        return input_ids, attention_mask, pixel_values


class Ovis2ModelTest(unittest.TestCase):
    def setUp(self):
        paddle.seed(13)
        self.model_tester = Ovis2ModelTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=Ovis2Config,
            has_text_modality=False,
            common_properties=["hidden_size", "vocab_size"],
        )

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_config_round_trip_preserves_nested_config_types(self):
        config = self.model_tester.get_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            loaded = AutoConfig.from_pretrained(tmpdir)

        self.assertIsInstance(loaded, Ovis2Config)
        self.assertIsInstance(loaded.vision_config, Ovis2VisionConfig)
        self.assertEqual(loaded.text_config.model_type, "qwen2")
        self.assertEqual(loaded.image_token_id, self.model_tester.image_token_id)

    def test_vision_model_forward(self):
        config = self.model_tester.get_config().vision_config
        model = Ovis2VisionModel(config)
        model.eval()
        pixel_values = paddle.randn([2, 3, config.image_size, config.image_size])

        outputs = model(pixel_values, return_dict=True)

        self.assertEqual(tuple(outputs.last_hidden_state.shape), (2, 4, 128))
        self.assertEqual(tuple(outputs.pooler_output.shape), (2, 4, 27))
        probabilities = outputs.pooler_output.sum(axis=-1)
        self.assertTrue(paddle.allclose(probabilities, paddle.ones_like(probabilities), atol=1e-6))

    def test_multimodal_model_forward(self):
        config = self.model_tester.get_config()
        input_ids, attention_mask, pixel_values = self.model_tester.prepare_inputs()
        model = Ovis2ForConditionalGeneration(config)
        model.eval()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            return_dict=True,
        )

        self.assertEqual(
            tuple(outputs.logits.shape),
            (self.model_tester.batch_size, self.model_tester.seq_length, self.model_tester.vocab_size),
        )
        self.assertEqual(
            tuple(outputs.image_hidden_states.shape),
            (
                self.model_tester.batch_size,
                self.model_tester.image_seq_length,
                self.model_tester.hidden_size,
            ),
        )

    def test_text_only_input_ids_and_inputs_embeds_match(self):
        config = self.model_tester.get_config()
        input_ids, attention_mask, _ = self.model_tester.prepare_inputs()
        input_ids = paddle.where(
            input_ids == self.model_tester.image_token_id,
            paddle.full_like(input_ids, 7),
            input_ids,
        )
        model = Ovis2Model(config)
        model.eval()
        inputs_embeds = model.get_input_embeddings()(input_ids)

        from_ids = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        from_embeds = model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state

        self.assertTrue(paddle.allclose(from_ids, from_embeds, atol=1e-6))

    def test_image_token_count_mismatch_raises(self):
        config = self.model_tester.get_config()
        input_ids, attention_mask, pixel_values = self.model_tester.prepare_inputs()
        input_ids[:, 1] = 7
        model = Ovis2ForConditionalGeneration(config)

        with self.assertRaisesRegex(ValueError, "Image features and image tokens do not match"):
            model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
            )

    def test_exactly_one_text_input_representation_is_required(self):
        config = self.model_tester.get_config()
        input_ids, attention_mask, _ = self.model_tester.prepare_inputs()
        model = Ovis2Model(config)
        inputs_embeds = model.get_input_embeddings()(input_ids)

        with self.assertRaisesRegex(ValueError, "exactly one"):
            model(attention_mask=attention_mask)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            model(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )

    def test_loss_uses_pre_shifted_labels(self):
        config = self.model_tester.get_config()
        input_ids, attention_mask, pixel_values = self.model_tester.prepare_inputs()
        labels = paddle.concat(
            [input_ids[:, 1:], paddle.full([self.model_tester.batch_size, 1], -100, dtype="int64")],
            axis=1,
        )
        labels[:, : 1 + self.model_tester.image_seq_length] = -100
        model = Ovis2ForConditionalGeneration(config)
        model.eval()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
            return_dict=True,
        )
        # Select supervised positions independently of the model's ignore-index
        # reduction so masked prompt/image tokens cannot dilute the loss.
        flat_labels = labels.reshape([-1])
        valid_indices = paddle.nonzero(flat_labels != -100).flatten()
        expected = F.cross_entropy(
            outputs.logits.astype("float32").reshape([-1, self.model_tester.vocab_size])[valid_indices],
            flat_labels[valid_indices],
        )

        self.assertTrue(paddle.allclose(outputs.loss, expected, atol=1e-7))

    def test_backward_reaches_vision_and_language_parameters(self):
        config = self.model_tester.get_config()
        input_ids, attention_mask, pixel_values = self.model_tester.prepare_inputs()
        labels = paddle.randint(
            0,
            self.model_tester.vocab_size,
            shape=[self.model_tester.batch_size, self.model_tester.seq_length],
            dtype="int64",
        )
        labels[:, : 1 + self.model_tester.image_seq_length] = -100
        model = Ovis2ForConditionalGeneration(config)
        model.train()

        loss = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
            return_dict=True,
        ).loss
        loss.backward()

        self.assertIsNotNone(model.model.vision_tower.head_linear.weight.grad)
        self.assertIsNotNone(model.model.language_model.embed_tokens.weight.grad)

    def test_logits_to_keep(self):
        config = self.model_tester.get_config()
        input_ids, attention_mask, pixel_values = self.model_tester.prepare_inputs()
        model = Ovis2ForConditionalGeneration(config)
        model.eval()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            logits_to_keep=3,
            return_dict=True,
        )

        self.assertEqual(
            tuple(outputs.logits.shape),
            (self.model_tester.batch_size, 3, self.model_tester.vocab_size),
        )

    def test_logits_to_keep_accepts_flattened_sequence_parallel_hidden_states(self):
        config = self.model_tester.get_config()
        model = Ovis2ForConditionalGeneration(config)
        model.eval()
        for shape in ([2, 6, config.hidden_size], [12, config.hidden_size]):
            hidden_states = paddle.randn(shape)
            full_logits = model.lm_head(hidden_states)
            for keep in (0, None, 3, paddle.to_tensor([0, 2, 4], dtype="int64")):
                with self.subTest(shape=shape, keep=keep):
                    indices = keep if isinstance(keep, paddle.Tensor) else slice(-keep if keep else None, None)
                    with mock.patch.object(
                        model.model,
                        "forward",
                        return_value=Ovis2ModelOutputWithPast(last_hidden_state=hidden_states),
                    ):
                        logits = model(logits_to_keep=keep, return_dict=True).logits
                    expected = full_logits[..., indices, :]
                    self.assertEqual(tuple(logits.shape), tuple(expected.shape))
                    self.assertTrue(paddle.allclose(logits, expected, atol=1e-6))

    def test_vision_attention_preserves_masked_fp32_outputs_and_gradients(self):
        config = self.model_tester.get_config().vision_config
        attention = Ovis2VisionAttention(config)
        attention.eval()
        hidden_states = paddle.randn([2, 4, config.hidden_size])
        hidden_states.stop_gradient = False
        mask = paddle.to_tensor([[[[0.0, 0.0, 0.0, -1e4]]]], dtype="float32")
        output, weights = attention(hidden_states, attention_mask=mask)

        shape = [2, 4, config.num_attention_heads, attention.head_dim]
        query = attention.q_proj(hidden_states).reshape(shape).transpose([0, 2, 1, 3])
        key = attention.k_proj(hidden_states).reshape(shape).transpose([0, 2, 1, 3])
        value = attention.v_proj(hidden_states).reshape(shape).transpose([0, 2, 1, 3])
        expected_weights = F.softmax(paddle.matmul(query, key.transpose([0, 1, 3, 2])) * attention.scale + mask, -1)
        expected = paddle.matmul(expected_weights, value).transpose([0, 2, 1, 3]).reshape([2, 4, -1])
        expected = attention.out_proj(expected)
        self.assertTrue(paddle.allclose(weights, expected_weights, atol=1e-6))
        self.assertTrue(paddle.allclose(output, expected, atol=1e-6))
        actual_grad = paddle.grad(output.square().sum(), hidden_states, retain_graph=True)[0]
        expected_grad = paddle.grad(expected.square().sum(), hidden_states)[0]
        self.assertTrue(paddle.allclose(actual_grad, expected_grad, atol=1e-6))

    def test_vision_attention_backends_receive_non_causal_flag(self):
        config = self.model_tester.get_config().vision_config
        config.attention_dropout = 0.25
        hidden_states = paddle.randn([2, 4, config.hidden_size])
        mask = paddle.zeros([2, 1, 4, 4])
        for backend in ("eager", "sdpa", "flashmask"):
            config._attn_implementation = backend
            config.attention_dropout = 0.0 if backend == "flashmask" else 0.25
            backend_mask = None if backend == "flashmask" else mask
            attention = Ovis2VisionAttention(config)
            for training in (True, False):
                with self.subTest(backend=backend, training=training):
                    attention.train() if training else attention.eval()
                    flattened = paddle.randn([2, 4, config.hidden_size])
                    implementation = mock.Mock(return_value=(flattened, None))
                    with mock.patch(
                        "paddleformers.transformers.ovis2.modeling.ALL_ATTENTION_FUNCTIONS",
                        {backend: implementation},
                    ):
                        output, weights = attention(hidden_states, attention_mask=backend_mask)
                    implementation.assert_called_once()
                    args, kwargs = implementation.call_args
                    self.assertIs(args[0], attention)
                    for tensor in args[1:]:
                        self.assertEqual(tuple(tensor.shape), (2, config.num_attention_heads, 4, attention.head_dim))
                    self.assertIs(kwargs["attention_mask"], backend_mask)
                    self.assertIsNone(kwargs["attn_mask_startend_row_indices"])
                    self.assertFalse(kwargs["is_causal"])
                    self.assertEqual(kwargs["dropout"], config.attention_dropout if training else 0.0)
                    self.assertEqual(kwargs["scaling"], attention.scale)
                    self.assertTrue(paddle.allclose(output, attention.out_proj(flattened)))
                    self.assertIsNone(weights)

    def test_flashmask_preserves_dense_masks_and_training_dropout_via_sdpa(self):
        config = self.model_tester.get_config().vision_config
        config._attn_implementation = "flashmask"
        hidden_states = paddle.randn([2, 4, config.hidden_size])
        for use_mask, dropout in ((True, 0.0), (False, 0.25)):
            with self.subTest(use_mask=use_mask, dropout=dropout):
                config.attention_dropout = dropout
                attention = Ovis2VisionAttention(config)
                mask = paddle.zeros([2, 1, 4, 4]) if use_mask else None
                implementation = mock.Mock(return_value=(hidden_states, None))
                with mock.patch(
                    "paddleformers.transformers.ovis2.modeling.ALL_ATTENTION_FUNCTIONS",
                    {"sdpa": implementation},
                ):
                    attention(hidden_states, attention_mask=mask)
                implementation.assert_called_once()
                self.assertIs(implementation.call_args.kwargs["attention_mask"], mask)
                self.assertEqual(implementation.call_args.kwargs["dropout"], dropout)
                self.assertFalse(implementation.call_args.kwargs["is_causal"])

    def test_vision_attention_gpu_backends_include_future_tokens(self):
        if not paddle.device.get_device().startswith("gpu"):
            self.skipTest("GPU attention kernels require a CUDA device")
        config = Ovis2VisionConfig(hidden_size=128, num_attention_heads=2, qkv_bias=False)
        for backend in ("eager", "sdpa", "flashmask"):
            with self.subTest(backend=backend):
                config._attn_implementation = backend
                attention = Ovis2VisionAttention(config).to(dtype="float16")
                attention.eval()
                attention.q_proj.weight.set_value(paddle.zeros_like(attention.q_proj.weight))
                attention.k_proj.weight.set_value(paddle.zeros_like(attention.k_proj.weight))
                attention.v_proj.weight.set_value(paddle.eye(config.hidden_size, dtype="float16"))
                attention.out_proj.weight.set_value(paddle.eye(config.hidden_size, dtype="float16"))
                hidden_states = paddle.zeros([2, 8, config.hidden_size], dtype="float16")
                hidden_states[:, -1] = 1.0
                hidden_states.stop_gradient = False
                output, _ = attention(hidden_states)
                # Uniform non-causal attention must expose the last patch to the first.
                self.assertTrue(paddle.allclose(output, paddle.full_like(output, 1.0 / 8), atol=1e-3))
                gradient = paddle.grad(output.sum(), hidden_states)[0]
                self.assertTrue(paddle.allclose(gradient, paddle.ones_like(gradient), atol=1e-3))

    def test_lora_targets_support_multimodal_backward(self):
        model = Ovis2ForConditionalGeneration(self.model_tester.get_config())
        lora = LoRAModel(
            model,
            LoRAConfig(target_modules=get_lora_target_modules(model), r=4, lora_alpha=8, dtype="float32"),
        )
        lora.mark_only_lora_as_trainable()
        input_ids, attention_mask, pixel_values = self.model_tester.prepare_inputs()
        loss = lora(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=input_ids,
            return_dict=True,
        ).loss
        loss.backward()
        self.assertTrue(bool(paddle.isfinite(loss)))
        parameters = dict(model.named_parameters())
        for prefix in ("model.language_model.", "model.vision_tower."):
            gradients = [p.grad for name, p in parameters.items() if name.startswith(prefix) and "lora_B" in name]
            self.assertTrue(gradients)
            self.assertTrue(all(grad is not None and bool(paddle.isfinite(grad).all()) for grad in gradients))
            self.assertGreater(sum(float(grad.abs().sum()) for grad in gradients), 0.0)
        self.assertTrue(all(p.stop_gradient for name, p in parameters.items() if "lora_" not in name))
        self.assertFalse(any("lm_head.lora_" in name for name in parameters))

    def test_multimodal_freeze_config_filters_lora_targets(self):
        model = Ovis2ForConditionalGeneration(self.model_tester.get_config())
        targets = get_lora_target_modules(model)
        filtered = get_multimodel_lora_target_modules(model, targets, "freeze_vision freeze_aligner")
        self.assertTrue(filtered)
        self.assertTrue(all(target.startswith("model.language_model.") for target in filtered))
        freeze_model_parameters(model, "freeze_vision freeze_aligner")
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertEqual(
                    parameter.stop_gradient,
                    name.startswith(("model.vision_tower.", "model.visual_embeddings_table.")),
                )

    def test_generation_drops_pixel_values_after_prefill(self):
        model = Ovis2ForConditionalGeneration(self.model_tester.get_config())
        pixel_values = paddle.randn([1, 3, self.model_tester.image_size, self.model_tester.image_size])

        with mock.patch(
            "paddleformers.generation.utils.GenerationMixin.prepare_inputs_for_generation",
            return_value={},
        ):
            model_inputs = model.prepare_inputs_for_generation(
                paddle.ones([1, 1], dtype="int64"),
                past_key_values=object(),
                pixel_values=pixel_values,
                use_cache=True,
                is_first_iteration=False,
            )

        self.assertIsNone(model_inputs["pixel_values"])

    def test_embedding_and_lm_head_weights_are_tied(self):
        model = Ovis2ForConditionalGeneration(self.model_tester.get_config())

        self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)

    def test_tie_word_embeddings_defaults_to_text_config(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                values = self.model_tester.get_config().to_dict()
                values.pop("tie_word_embeddings")
                values["text_config"]["tie_word_embeddings"] = tied
                config = Ovis2Config(**values)
                self.assertEqual(config.tie_word_embeddings, tied)
                self.assertEqual(config.text_config.tie_word_embeddings, tied)
                with tempfile.TemporaryDirectory() as tmpdir:
                    config.save_pretrained(tmpdir)
                    loaded = Ovis2Config.from_pretrained(tmpdir)
                self.assertEqual(loaded.tie_word_embeddings, tied)
                self.assertEqual(loaded.text_config.tie_word_embeddings, tied)

    def test_explicit_tie_word_embeddings_overrides_text_config(self):
        values = self.model_tester.get_config().to_dict()
        values["text_config"]["tie_word_embeddings"] = False
        config = Ovis2Config(**values)
        model = Ovis2ForConditionalGeneration(config)
        self.assertTrue(config.text_config.tie_word_embeddings)
        self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)

    def test_aoa_preserves_untied_lm_head(self):
        values = self.model_tester.get_config().to_dict()
        values.pop("tie_word_embeddings")
        values["text_config"]["tie_word_embeddings"] = False
        config = Ovis2Config(**values)
        model = Ovis2ForConditionalGeneration(config)
        self.assertIsNot(model.get_input_embeddings().weight, model.get_output_embeddings().weight)
        statements = model._gen_aoa_config(config)["aoa_statements"]
        self.assertIn("lm_head.weight -> lm_head.weight", statements)
        self.assertNotIn("model.language_model.embed_tokens.weight -> lm_head.weight", statements)
        base_statements = Ovis2Model._gen_aoa_config(config)["aoa_statements"]
        self.assertFalse(any("lm_head.weight" in statement for statement in base_statements))
        config = self.model_tester.get_config()
        statements = Ovis2ForConditionalGeneration._gen_aoa_config(config)["aoa_statements"]
        self.assertIn("model.language_model.embed_tokens.weight -> lm_head.weight", statements)

    def test_image_features_preserve_visual_token_probabilities(self):
        config = self.model_tester.get_config()
        _, _, pixel_values = self.model_tester.prepare_inputs()
        model = Ovis2ForConditionalGeneration(config)
        model.eval()
        outputs = model.get_image_features(pixel_values)
        self.assertEqual(tuple(outputs.pooler_output.shape), (2, 4, 27))
        self.assertEqual(tuple(outputs.image_embeds.shape), (2, 4, 32))
        self.assertTrue(paddle.allclose(outputs.pooler_output.sum(-1), paddle.ones([2, 4]), atol=1e-6))

    def test_loss_uses_official_criterion(self):
        config = self.model_tester.get_config()
        model = Ovis2ForConditionalGeneration(config)
        self.assertIsInstance(model.criterion, CriterionLayer)
        input_ids = paddle.randint(7, config.vocab_size, shape=[1, 4], dtype="int64")
        labels = paddle.to_tensor([[-100, 8, 9, -100]], dtype="int64")
        with mock.patch.object(model.criterion, "forward", wraps=model.criterion.forward) as criterion:
            outputs = model(input_ids=input_ids, labels=labels, return_dict=True)
        criterion.assert_called_once()
        expected = F.cross_entropy(outputs.logits[:, 1:3].reshape([-1, config.vocab_size]), labels[:, 1:3].flatten())
        self.assertTrue(paddle.allclose(outputs.loss, expected, atol=1e-6))

    def test_sharded_logits_are_routed_to_parallel_criterion(self):
        config = self.model_tester.get_config()
        model = Ovis2ForConditionalGeneration(config)
        model.eval()
        input_ids = paddle.randint(7, config.vocab_size, shape=[1, 4], dtype="int64")
        full_logits = model(input_ids=input_ids, return_dict=True).logits
        # Global target IDs outside the local shard must reach parallel CE.
        labels = paddle.full_like(input_ids, config.vocab_size - 1)
        parallel_config = copy.deepcopy(config.text_config)
        parallel_config.tensor_model_parallel_size = 2
        parallel_config.tensor_parallel_output = True
        with mock.patch("paddleformers.nn.criterion.interface.ParallelCrossEntropy") as parallel_ce:
            parallel_ce.return_value.side_effect = lambda logits, targets: F.cross_entropy(
                full_logits, targets, reduction="none"
            )
            model.criterion = CriterionLayer(parallel_config)
            with mock.patch.object(model.lm_head, "forward", return_value=full_logits[..., : config.vocab_size // 2]):
                outputs = model(input_ids=input_ids, labels=labels, return_dict=True)
            parallel_ce.return_value.assert_called_once()
            self.assertEqual(parallel_ce.return_value.call_args.args[0].shape[-1], config.vocab_size // 2)
        expected = F.cross_entropy(full_logits, labels)
        self.assertTrue(paddle.allclose(outputs.loss, expected, atol=1e-6))

    def test_fused_head_loss_matches_regular_head_and_gradients(self):
        config = self.model_tester.get_config()
        regular = Ovis2ForConditionalGeneration(config)
        fused_config = copy.deepcopy(config)
        fused_config.text_config.use_fused_head_and_loss_fn = True
        fused = Ovis2ForConditionalGeneration(fused_config)
        fused.set_state_dict(regular.state_dict())
        input_ids, attention_mask, pixel_values = self.model_tester.prepare_inputs()
        labels = paddle.randint(7, config.vocab_size, shape=input_ids.shape, dtype="int64")
        labels[:, :5] = -100
        kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
            return_dict=True,
        )
        regular_loss = regular(**kwargs).loss
        fused_loss = fused(**kwargs).loss
        self.assertTrue(paddle.allclose(regular_loss, fused_loss, atol=1e-6))
        regular_loss.backward()
        fused_loss.backward()
        self.assertTrue(paddle.allclose(regular.lm_head.weight.grad, fused.lm_head.weight.grad, atol=1e-6))
        self.assertTrue(
            paddle.allclose(
                regular.model.vision_tower.head_linear.weight.grad,
                fused.model.vision_tower.head_linear.weight.grad,
                atol=1e-6,
            )
        )

    def test_auto_model_registration(self):
        config = self.model_tester.get_config()

        base_model = AutoModel.from_config(config)
        conditional_model = AutoModelForConditionalGeneration.from_config(config)

        self.assertIsInstance(base_model, Ovis2Model)
        self.assertIsInstance(conditional_model, Ovis2ForConditionalGeneration)


if __name__ == "__main__":
    unittest.main()
