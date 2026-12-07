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

import tempfile
import unittest

import paddle

from paddleformers.nn.pp_model import EmbeddingPipe, parse_args
from paddleformers.transformers import (
    GraniteMoeHybridConfig,
    GraniteMoeHybridForCausalLM,
    GraniteMoeHybridModel,
)
from paddleformers.transformers.granitemoehybrid.modeling import (
    GraniteMoeHybridEmbedding,
    GraniteMoeHybridLMHeadPipe,
    GraniteMoeHybridRotaryEmbedding,
)
from tests.testing_utils import gpu_device_initializer
from tests.transformers.test_configuration_common import ConfigTester
from tests.transformers.test_generation_utils import GenerationTesterMixin
from tests.transformers.test_modeling_common import (
    GenerationD2STestMixin,
    ModelTesterMixin,
    ids_tensor,
    random_attention_mask,
)


class GraniteMoeHybridModelTester:
    def __init__(
        self,
        parent,
        vocab_size=32000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        intermediate_size=128,
        shared_intermediate_size=128,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        is_training=True,
        use_cache=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_act="silu",
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=True,
        embedding_multiplier=1.0,
        attention_multiplier=0.125,
        residual_multiplier=1.0,
        logits_scaling=1.0,
        rope_theta=10000.0,
        batch_size=2,
        seq_length=10,
        type_sequence_label_size=2,
        num_labels=3,
        num_choices=4,
        scope=None,
        use_input_mask=False,
        use_labels=False,
        return_dict=False,
    ):
        self.parent = parent
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.is_training = is_training
        self.use_cache = use_cache
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.tie_word_embeddings = tie_word_embeddings
        self.embedding_multiplier = embedding_multiplier
        self.attention_multiplier = attention_multiplier
        self.residual_multiplier = residual_multiplier
        self.logits_scaling = logits_scaling
        self.rope_theta = rope_theta
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.type_sequence_label_size = type_sequence_label_size
        self.num_labels = num_labels
        self.num_choices = num_choices
        self.scope = scope
        self.use_input_mask = use_input_mask
        self.use_labels = use_labels
        self.return_dict = return_dict

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size, dtype=paddle.int64)

        input_mask = None
        if self.use_input_mask:
            input_mask = random_attention_mask([self.batch_size, self.seq_length])

        sequence_labels = None
        token_labels = None
        choice_labels = None
        if self.use_labels:
            sequence_labels = ids_tensor([self.batch_size], self.type_sequence_label_size)
            token_labels = ids_tensor([self.batch_size, self.seq_length], self.num_labels)
            choice_labels = ids_tensor([self.batch_size], self.num_choices)

        config = self.get_config()
        return config, input_ids, input_mask, sequence_labels, token_labels, choice_labels

    def get_config(self):
        return GraniteMoeHybridConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            intermediate_size=self.intermediate_size,
            shared_intermediate_size=self.shared_intermediate_size,
            max_position_embeddings=self.max_position_embeddings,
            rms_norm_eps=self.rms_norm_eps,
            initializer_range=self.initializer_range,
            use_cache=self.use_cache,
            pad_token_id=self.pad_token_id,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            hidden_act=self.hidden_act,
            attention_bias=self.attention_bias,
            attention_dropout=self.attention_dropout,
            tie_word_embeddings=self.tie_word_embeddings,
            embedding_multiplier=self.embedding_multiplier,
            attention_multiplier=self.attention_multiplier,
            residual_multiplier=self.residual_multiplier,
            logits_scaling=self.logits_scaling,
            rope_theta=self.rope_theta,
        )

    def create_and_check_model(self, config, input_ids, input_mask, sequence_labels, token_labels, choice_labels):
        model = GraniteMoeHybridModel(config)
        model.eval()
        result = model(input_ids)
        self.parent.assertEqual(result[0].shape, [self.batch_size, self.seq_length, self.hidden_size])

    def create_and_check_model_attention_mask(
        self, config, input_ids, input_mask, sequence_labels, token_labels, choice_labels
    ):
        model = GraniteMoeHybridModel(config)
        model.eval()
        attn_mask_2d = paddle.ones([self.batch_size, self.seq_length], dtype="int32")
        attn_mask_2d[:, 2:4] = 0
        valid = attn_mask_2d.astype("bool")
        result_2d = model(input_ids, attention_mask=attn_mask_2d)[0]
        batch, seq_length = input_ids.shape
        causal_mask = paddle.tril(paddle.ones((batch, seq_length, seq_length), dtype=attn_mask_2d.dtype))
        attn_mask_3d = causal_mask & attn_mask_2d.unsqueeze(1)
        result_3d = model(input_ids, attention_mask=attn_mask_3d)[0]
        attn_mask_4d = attn_mask_3d.unsqueeze(1)
        result_4d = model(input_ids, attention_mask=attn_mask_4d)[0]
        self.parent.assertTrue(paddle.allclose(result_2d, result_3d, rtol=1e-5, atol=1e-5))
        self.parent.assertTrue(paddle.allclose(result_2d, result_4d, rtol=1e-5, atol=1e-5))
        self.parent.assertTrue(paddle.any(~valid).item())

        full_mask = paddle.ones_like(attn_mask_2d, dtype="bool")
        result_full_mask = model(input_ids, attention_mask=full_mask)[0]
        result_no_mask = model(input_ids, attention_mask=None)[0]
        self.parent.assertTrue(paddle.allclose(result_full_mask, result_no_mask, rtol=1e-5, atol=1e-5))

    def create_and_check_lm_model(self, config, input_ids, input_mask, sequence_labels, token_labels, choice_labels):
        model = GraniteMoeHybridForCausalLM(config)
        model.eval()
        result = model(input_ids, return_dict=True)
        self.parent.assertEqual(result.logits.shape, [self.batch_size, self.seq_length, self.vocab_size])

    def create_and_check_loss(self, config, input_ids, input_mask, sequence_labels, token_labels, choice_labels):
        model = GraniteMoeHybridForCausalLM(config)
        model.eval()
        labels = input_ids.clone()
        labels[:, :2] = -100
        result = model(input_ids, labels=labels, return_dict=True)
        flat_logits = result.logits.reshape([-1, config.vocab_size])
        flat_labels = labels.reshape([-1])
        valid = flat_labels != -100
        safe_labels = paddle.where(valid, flat_labels, paddle.zeros_like(flat_labels))
        selected_log_probs = paddle.take_along_axis(
            paddle.nn.functional.log_softmax(flat_logits, axis=-1), safe_labels.unsqueeze(-1), axis=-1
        ).squeeze(-1)
        valid_float = paddle.cast(valid, selected_log_probs.dtype)
        expected_loss = -(selected_log_probs * valid_float).sum() / valid_float.sum()
        self.parent.assertTrue(paddle.allclose(result.loss, expected_loss, rtol=1e-5, atol=1e-5))

    def create_and_check_loss_mask(self, config, input_ids):
        model = GraniteMoeHybridForCausalLM(config)
        model.eval()
        labels = input_ids.clone()
        loss_mask = paddle.ones_like(input_ids)
        loss_mask[:, 2:4] = 0
        result = model(input_ids, labels=labels, loss_mask=loss_mask, return_dict=True)

        flat_logits = result.logits.reshape([-1, config.vocab_size])
        flat_labels = labels.reshape([-1])
        valid = paddle.cast(loss_mask.reshape([-1]), paddle.bool)
        safe_labels = paddle.where(valid, flat_labels, paddle.zeros_like(flat_labels))
        selected_log_probs = paddle.take_along_axis(
            paddle.nn.functional.log_softmax(flat_logits, axis=-1), safe_labels.unsqueeze(-1), axis=-1
        ).squeeze(-1)
        valid_float = paddle.cast(valid, selected_log_probs.dtype)
        expected_loss = -(selected_log_probs * valid_float).sum() / valid_float.sum()
        self.parent.assertTrue(paddle.allclose(result.loss, expected_loss, rtol=1e-5, atol=1e-5))

    def create_and_check_generate(self, config, input_ids, input_mask):
        model = GraniteMoeHybridForCausalLM(config)
        model.eval()
        generated = model.generate(input_ids, max_new_tokens=5, decode_strategy="greedy_search")
        if isinstance(generated, tuple):
            generated = generated[0]
        self.parent.assertEqual(generated.shape, [input_ids.shape[0], 5])

    def prepare_config_and_inputs_for_common(self):
        config_and_inputs = self.prepare_config_and_inputs()
        (
            config,
            input_ids,
            input_mask,
            sequence_labels,
            token_labels,
            choice_labels,
        ) = config_and_inputs
        inputs_dict = {"input_ids": input_ids, "attention_mask": input_mask}
        return config, inputs_dict


class GraniteMoeHybridModelTest(ModelTesterMixin, GenerationTesterMixin, unittest.TestCase):
    base_model_class = GraniteMoeHybridModel
    return_dict = False
    use_labels = False

    all_model_classes = (GraniteMoeHybridModel, GraniteMoeHybridForCausalLM)
    all_generative_model_classes = {GraniteMoeHybridForCausalLM: (GraniteMoeHybridModel, "granitemoehybrid")}
    test_missing_keys = False
    test_torchscript = False
    test_pruning = False
    test_head_masking = False
    test_model_parallel = False

    @gpu_device_initializer(log_prefix="GraniteMoeHybridModelTest")
    def setUp(self):
        super().setUp()
        self.model_tester = GraniteMoeHybridModelTester(self)
        self.config_tester = ConfigTester(self, config_class=GraniteMoeHybridConfig, hidden_size=37)

    def _get_input_ids_and_config(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        input_ids = inputs_dict[self.input_name]
        attention_mask = paddle.ones_like(input_ids, dtype=paddle.int64)

        max_batch_size = 2
        sequence_length = input_ids.shape[-1] // 2
        input_ids = input_ids[:max_batch_size, :sequence_length]
        attention_mask = attention_mask[:max_batch_size, :sequence_length]
        max_length = 3

        return config, input_ids, attention_mask, max_length

    def test_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)

    def test_model_attention_mask(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model_attention_mask(*config_and_inputs)

    def test_model_cache_with_return_dict_false(self):
        config, input_ids, *_ = self.model_tester.prepare_config_and_inputs()
        model = GraniteMoeHybridModel(config)
        model.eval()

        outputs = model(input_ids, use_cache=True, return_dict=False)
        past_key_values = outputs[1]
        self.assertEqual(past_key_values.get_seq_length(), input_ids.shape[-1])

        next_input_ids = ids_tensor([input_ids.shape[0], 1], config.vocab_size, dtype=paddle.int64)
        next_outputs = model(
            next_input_ids,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=False,
        )
        self.assertEqual(next_outputs[0].shape, [input_ids.shape[0], 1, config.hidden_size])
        self.assertIs(next_outputs[1], past_key_values)

    def test_lm_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_lm_model(*config_and_inputs)

    def test_loss(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_loss(*config_and_inputs)

    def test_loss_mask(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_loss_mask(*config_and_inputs[:2])

    def test_generate(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_generate(*config_and_inputs[:3])


class GraniteMoeHybridConfigTest(unittest.TestCase):
    def _config(self, **kwargs):
        return GraniteMoeHybridConfig(
            vocab_size=99,
            hidden_size=32,
            intermediate_size=64,
            shared_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            **kwargs,
        )

    def test_layer_types(self):
        config = self._config(layer_types=["attention", "attention"])
        self.assertEqual(config.layer_types, ["attention", "attention"])

    def test_layers_block_type_alias(self):
        config = self._config(layers_block_type=["attention", "attention"])
        self.assertEqual(config.layer_types, ["attention", "attention"])
        self.assertEqual(config.layers_block_type, ["attention", "attention"])

    def test_layer_types_and_alias_equal(self):
        config = self._config(
            layer_types=["attention", "attention"],
            layers_block_type=["attention", "attention"],
        )
        self.assertEqual(config.layer_types, ["attention", "attention"])

    def test_layer_types_and_alias_conflict(self):
        with self.assertRaises(ValueError):
            self._config(
                layer_types=["attention", "attention"],
                layers_block_type=["attention", "mamba"],
            )

    def test_layer_types_invalid(self):
        with self.assertRaises(ValueError):
            self._config(layer_types=["attention", "mamba"])

    def test_layers_block_type_alias_invalid(self):
        with self.assertRaises(ValueError):
            self._config(layers_block_type=["attention", "mamba"])

    def test_layer_types_length(self):
        with self.assertRaises(ValueError):
            self._config(layer_types=["attention"])

    def test_config_roundtrip(self):
        config = self._config(layers_block_type=["attention", "attention"])
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            loaded = GraniteMoeHybridConfig.from_pretrained(tmpdir)
        self.assertEqual(loaded.layer_types, ["attention", "attention"])

    def test_position_embedding_type(self):
        self.assertEqual(self._config(position_embedding_type="rope").position_embedding_type, "rope")
        self.assertIsNone(self._config(position_embedding_type=None).position_embedding_type)
        for value in ("absolute", "RoPE", "learned"):
            with self.assertRaises(ValueError):
                self._config(position_embedding_type=value)

    def test_rope_parameters_old_format(self):
        config = self._config(rope_scaling={"type": "linear", "factor": 2.0}, rope_theta=5000.0)
        self.assertEqual(config.rope_parameters["rope_type"], "linear")
        self.assertEqual(config.rope_parameters["rope_theta"], 5000.0)
        self.assertEqual(config.rope_parameters["factor"], 2.0)
        self.assertEqual(config.rope_scaling["rope_type"], "linear")

    def test_rope_parameters_new_format(self):
        rope_parameters = {"rope_type": "default", "rope_theta": 1234.0}
        config = self._config(rope_parameters=rope_parameters)
        self.assertEqual(config.rope_parameters["rope_theta"], 1234.0)
        self.assertEqual(rope_parameters, {"rope_type": "default", "rope_theta": 1234.0})

    def test_rope_parameters_missing_theta(self):
        config = self._config(rope_parameters={"rope_type": "default"}, rope_theta=4321.0)
        self.assertEqual(config.rope_parameters["rope_theta"], 4321.0)

    def test_rope_parameters_roundtrip(self):
        config = self._config(rope_parameters={"rope_type": "default", "rope_theta": 2048.0})
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            loaded = GraniteMoeHybridConfig.from_pretrained(tmpdir)
        self.assertEqual(loaded.rope_parameters["rope_theta"], 2048.0)
        self.assertEqual(loaded.rope_parameters["rope_type"], "default")

    def test_unused_moe_fields_compatibility(self):
        config = self._config(num_local_experts=0, num_experts_per_tok=2, router_aux_loss_coef=0.001)
        self.assertEqual(config.num_local_experts, 0)
        self.assertEqual(config.router_aux_loss_coef, 0.001)
        with self.assertRaises(ValueError):
            self._config(num_local_experts=8)


class GraniteMoeHybridPipeAndLossTest(unittest.TestCase):
    def _config(self, **kwargs):
        kwargs.setdefault("fuse_rms_norm", False)
        return GraniteMoeHybridConfig(
            vocab_size=99,
            hidden_size=32,
            intermediate_size=64,
            shared_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            **kwargs,
        )

    def test_lm_head_pipe_scaling(self):
        config = self._config(logits_scaling=4.0)
        lm_head = GraniteMoeHybridLMHeadPipe(config)
        hidden_states = paddle.randn([1, 3, config.hidden_size])
        logits = lm_head((hidden_states,))
        expected = paddle.matmul(hidden_states, lm_head.weight, transpose_y=True) / 4.0
        self.assertTrue(paddle.allclose(logits, expected, rtol=1e-5, atol=1e-5))

    def test_lm_head_pipe_scaling_fused(self):
        config = self._config(logits_scaling=4.0, use_fused_head_and_loss_fn=True)
        lm_head = GraniteMoeHybridLMHeadPipe(config)
        hidden_states = paddle.randn([1, 3, config.hidden_size])
        outputs = lm_head((hidden_states,))
        self.assertIsInstance(outputs, tuple)
        self.assertTrue(paddle.allclose(outputs[0], hidden_states / 4.0, rtol=1e-5, atol=1e-5))
        self.assertIsNone(outputs[2])
        self.assertTrue(outputs[3])

    def test_position_embedding_type(self):
        rope_config = self._config(position_embedding_type="rope")
        self.assertIsNotNone(GraniteMoeHybridModel(rope_config).rotary_emb)

        no_rope_config = self._config(position_embedding_type=None)
        model = GraniteMoeHybridModel(no_rope_config)
        self.assertIsNone(model.rotary_emb)

        input_ids = ids_tensor([2, 4], no_rope_config.vocab_size, dtype=paddle.int64)
        outputs = model(input_ids, return_dict=True)
        self.assertEqual(outputs.last_hidden_state.shape, [2, 4, no_rope_config.hidden_size])

    def _assert_loss_matches(self, base_config, other_config, input_ids, labels, loss_mask=None):
        base_model = GraniteMoeHybridForCausalLM(base_config)
        other_model = GraniteMoeHybridForCausalLM(other_config)
        other_model.set_state_dict(base_model.state_dict())
        base_model.eval()
        other_model.eval()
        base_loss = base_model(input_ids, labels=labels, loss_mask=loss_mask, return_dict=True).loss
        other_loss = other_model(input_ids, labels=labels, loss_mask=loss_mask, return_dict=True).loss
        self.assertTrue(
            paddle.allclose(base_loss, other_loss, rtol=1e-5, atol=1e-5),
            f"loss mismatch: {base_loss.numpy()} vs {other_loss.numpy()}",
        )

    def test_fused_head_loss_matches_plain(self):
        for tie_word_embeddings in (True, False):
            with self.subTest(tie_word_embeddings=tie_word_embeddings):
                base_config = self._config(logits_scaling=2.0, tie_word_embeddings=tie_word_embeddings)
                fused_config = self._config(
                    logits_scaling=2.0,
                    tie_word_embeddings=tie_word_embeddings,
                    use_fused_head_and_loss_fn=True,
                )
                input_ids = ids_tensor([2, 5], base_config.vocab_size, dtype=paddle.int64)
                labels = input_ids.clone()
                labels[:, :2] = -100
                self._assert_loss_matches(base_config, fused_config, input_ids, labels)

    def test_fused_head_loss_with_loss_mask(self):
        base_config = self._config(logits_scaling=2.0)
        fused_config = self._config(logits_scaling=2.0, use_fused_head_and_loss_fn=True)
        input_ids = ids_tensor([2, 5], base_config.vocab_size, dtype=paddle.int64)
        labels = input_ids.clone()
        loss_mask = paddle.ones_like(input_ids)
        loss_mask[:, 2:4] = 0
        self._assert_loss_matches(base_config, fused_config, input_ids, labels, loss_mask=loss_mask)

    def test_subbatch_loss_matches_plain(self):
        base_config = self._config()
        subbatch_config = self._config(loss_subbatch_sequence_length=2)
        input_ids = ids_tensor([2, 5], base_config.vocab_size, dtype=paddle.int64)
        labels = input_ids.clone()
        labels[:, :2] = -100
        self._assert_loss_matches(base_config, subbatch_config, input_ids, labels)

    def test_filtered_label_loss_matches_plain(self):
        base_config = self._config()
        filtered_config = self._config(use_filtered_label_loss=True)
        input_ids = ids_tensor([1, 5], base_config.vocab_size, dtype=paddle.int64)
        labels = input_ids.clone()
        labels[:, :2] = -100
        self._assert_loss_matches(base_config, filtered_config, input_ids, labels)

    def test_embedding_multiplier_once(self):
        config = self._config(embedding_multiplier=2.0)
        model = GraniteMoeHybridModel(config)
        input_ids = ids_tensor([2, 4], config.vocab_size, dtype=paddle.int64)
        embedded = model.embed_tokens(input_ids)
        expected = paddle.nn.functional.embedding(input_ids, model.embed_tokens.weight) * 2.0
        self.assertTrue(paddle.allclose(embedded, expected, rtol=1e-5, atol=1e-5))

    def test_resize_token_embeddings_preserves_multiplier(self):
        config = self._config(embedding_multiplier=2.0)
        model = GraniteMoeHybridModel(config)
        model.resize_token_embeddings(120)
        self.assertEqual(model.embed_tokens.weight.shape[0], 120)
        input_ids = ids_tensor([2, 4], 99, dtype=paddle.int64)
        expected = paddle.nn.functional.embedding(input_ids, model.embed_tokens.weight) * 2.0
        self.assertTrue(paddle.allclose(model.embed_tokens(input_ids), expected, rtol=1e-5, atol=1e-5))

        model.resize_token_embeddings(80)
        self.assertEqual(model.embed_tokens.weight.shape[0], 80)
        input_ids = ids_tensor([2, 4], 80, dtype=paddle.int64)
        expected = paddle.nn.functional.embedding(input_ids, model.embed_tokens.weight) * 2.0
        self.assertTrue(paddle.allclose(model.embed_tokens(input_ids), expected, rtol=1e-5, atol=1e-5))
        self.assertIn("embed_tokens.weight", model.state_dict())

    def test_resize_token_embeddings_with_tied_lm_head(self):
        config = self._config(embedding_multiplier=2.0, tie_word_embeddings=True)
        model = GraniteMoeHybridForCausalLM(config)
        model.resize_token_embeddings(120)
        self.assertEqual(model.lm_head.weight.shape[0], 120)
        self.assertTrue(paddle.equal_all(model.lm_head.weight, model.model.embed_tokens.weight).item())

    def test_aoa_config(self):
        tied_config = self._config()
        tied_statements = GraniteMoeHybridForCausalLM._gen_aoa_config(tied_config)["aoa_statements"]
        statements = "\n".join(tied_statements)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            self.assertIn(f"self_attn.{name}.weight^T", statements)
        self.assertIn("shared_mlp.input_linear.weight^T", statements)
        self.assertIn("shared_mlp.output_linear.weight^T", statements)
        self.assertIn("model.embed_tokens.weight -> lm_head.weight", tied_statements)
        inv_statements = GraniteMoeHybridForCausalLM._gen_inv_aoa_config(tied_config)["aoa_statements"]
        self.assertNotIn("lm_head", "\n".join(inv_statements))

        untied_config = self._config(tie_word_embeddings=False)
        untied_statements = GraniteMoeHybridForCausalLM._gen_aoa_config(untied_config)["aoa_statements"]
        self.assertIn("lm_head.weight -> lm_head.weight", untied_statements)

    def test_save_and_load_consistency(self):
        config = self._config()
        model = GraniteMoeHybridForCausalLM(config)
        model.eval()
        input_ids = ids_tensor([2, 5], config.vocab_size, dtype=paddle.int64)
        logits = model(input_ids, return_dict=True).logits

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            loaded_model = GraniteMoeHybridForCausalLM.from_pretrained(tmpdir)
        loaded_model.eval()
        loaded_logits = loaded_model(input_ids, return_dict=True).logits
        self.assertTrue(paddle.allclose(logits, loaded_logits, rtol=1e-5, atol=1e-5))

    def _embedding_pipe(self, config):
        return EmbeddingPipe(
            config,
            embed_cls=GraniteMoeHybridEmbedding,
            rotary_emb_cls=GraniteMoeHybridRotaryEmbedding,
        )

    def test_pp_embedding_rope_tuple(self):
        config = self._config(position_embedding_type="rope")
        pipe = self._embedding_pipe(config)
        input_ids = ids_tensor([2, 4], config.vocab_size, dtype=paddle.int64)
        attention_mask = paddle.ones([2, 4], dtype="int32")
        position_ids = paddle.arange(4, dtype="int64").unsqueeze(0).tile([2, 1])
        outputs = pipe((input_ids, attention_mask, position_ids))
        self.assertEqual(len(outputs), 4)
        self.assertEqual(outputs[3].shape, [2, 2, 4, config.head_dim])
        expected = paddle.nn.functional.embedding(input_ids, pipe.embed_tokens.weight)
        expected = expected * config.embedding_multiplier
        self.assertTrue(paddle.allclose(outputs[0], expected, rtol=1e-5, atol=1e-5))

    def test_pp_embedding_no_rope_tuple(self):
        config = self._config(position_embedding_type=None)
        pipe = self._embedding_pipe(config)
        input_ids = ids_tensor([2, 4], config.vocab_size, dtype=paddle.int64)
        attention_mask = paddle.ones([2, 4], dtype="int32")
        position_ids = paddle.arange(4, dtype="int64").unsqueeze(0).tile([2, 1])
        outputs = pipe((input_ids, attention_mask, position_ids))
        self.assertEqual(len(outputs), 2)
        hidden_states, parsed_mask, parsed_position_ids, position_embeddings, _ = parse_args(outputs)
        self.assertTrue(paddle.equal_all(parsed_mask, attention_mask).item())
        self.assertIsNone(parsed_position_ids)
        self.assertIsNone(position_embeddings)


class GraniteMoeHybridGenerationD2STest(GenerationD2STestMixin, unittest.TestCase):
    internal_testing_model = None
