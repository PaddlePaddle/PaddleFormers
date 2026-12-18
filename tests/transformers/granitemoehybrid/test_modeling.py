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

import importlib
import json
import os
import tempfile
import unittest

import numpy as np
import paddle
from parameterized import parameterized

from paddleformers.nn.pp_model import (
    EmbeddingPipe,
    RMSNormPipe,
    make_decoder_layer_pipe,
)
from paddleformers.transformers import (
    AutoTokenizer,
    GraniteMoeHybridConfig,
    GraniteMoeHybridForCausalLM,
    GraniteMoeHybridForCausalLMPipe,
    GraniteMoeHybridModel,
)
from paddleformers.transformers.configuration_utils import LlmMetaConfig
from paddleformers.transformers.granitemoehybrid.modeling import (
    GraniteMoeHybridAttention,
    GraniteMoeHybridDecoderLayer,
    GraniteMoeHybridEmbedding,
    GraniteMoeHybridLMHeadPipe,
    GraniteMoeHybridRotaryEmbedding,
    GraniteMoeHybridVocabParallelEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)
from tests.testing_utils import gpu_device_initializer, require_gpu, require_package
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

    def test_position_embedding_type_roundtrip(self):
        for value in ("rope", None):
            with self.subTest(position_embedding_type=value):
                config = self._config(position_embedding_type=value)
                with tempfile.TemporaryDirectory() as tmpdir:
                    config.save_pretrained(tmpdir)
                    with open(os.path.join(tmpdir, "config.json")) as handle:
                        saved = json.load(handle)
                    loaded = GraniteMoeHybridConfig.from_pretrained(tmpdir)
                self.assertEqual(saved["position_embedding_type"], value)
                self.assertEqual(loaded.position_embedding_type, value)

    def test_position_embedding_type_missing_field(self):
        config = self._config(position_embedding_type="rope")
        config_dict = config.to_dict()
        config_dict.pop("position_embedding_type")
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as handle:
                json.dump(config_dict, handle)
            loaded = GraniteMoeHybridConfig.from_pretrained(tmpdir)
        self.assertEqual(loaded.position_embedding_type, "rope")

    def test_position_embedding_type_cli_merge(self):
        # The shared model-config default stays "rope"; only the CLI default is a sentinel.
        self.assertEqual(LlmMetaConfig._get_defaults()["position_embedding_type"], "rope")
        self.assertIsNone(LlmMetaConfig.argument_defaults["position_embedding_type"])

        class _ArgsNotSpecified:
            position_embedding_type = None

        class _ArgsWithoutField:
            pass

        for args in (_ArgsNotSpecified(), _ArgsWithoutField()):
            for checkpoint_value in ("rope", None):
                with self.subTest(args=type(args).__name__, checkpoint_value=checkpoint_value):
                    config = self._config(position_embedding_type=checkpoint_value)
                    LlmMetaConfig.set_llm_config(config, args)
                    self.assertEqual(config.position_embedding_type, checkpoint_value)

        class _ArgsSpecified(_ArgsNotSpecified):
            position_embedding_type = "rope"

        config = self._config(position_embedding_type=None)
        LlmMetaConfig.set_llm_config(config, _ArgsSpecified())
        self.assertEqual(config.position_embedding_type, "rope")

        # "none" is the textual marker of an explicit disable; a YAML/JSON null is
        # stringified to "None" by the argument file readers and means "not specified".
        for disabled in ("none", "null", "NONE"):
            with self.subTest(disabled=disabled):
                config = self._config(position_embedding_type="rope")
                config_args = _ArgsNotSpecified()
                config_args.position_embedding_type = disabled
                LlmMetaConfig.set_llm_config(config, config_args)
                self.assertIsNone(config.position_embedding_type)

        for checkpoint_value in ("rope", None):
            with self.subTest(unspecified="None", checkpoint_value=checkpoint_value):
                config = self._config(position_embedding_type=checkpoint_value)
                config_args = _ArgsNotSpecified()
                config_args.position_embedding_type = "None"
                LlmMetaConfig.set_llm_config(config, config_args)
                self.assertEqual(config.position_embedding_type, checkpoint_value)

        # A CLI override cannot bypass the model config validation.
        config = self._config(position_embedding_type="rope")
        invalid_args = _ArgsNotSpecified()
        invalid_args.position_embedding_type = "absolute"
        with self.assertRaises(ValueError):
            LlmMetaConfig.set_llm_config(config, invalid_args)

    def test_no_dedicated_tokenizer_class(self):
        self.assertIsNone(self._config().tokenizer_class)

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
        self.assertEqual(self._config(router_aux_loss_coef=0.5).router_aux_loss_coef, 0.5)
        with self.assertRaises(ValueError):
            self._config(num_local_experts=8)

    def test_mlp_bias_validation(self):
        self.assertFalse(self._config().mlp_bias)
        config = self._config(mlp_bias=False)
        self.assertFalse(config.mlp_bias)
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            self.assertFalse(GraniteMoeHybridConfig.from_pretrained(tmpdir).mlp_bias)
        with self.assertRaises(ValueError):
            self._config(mlp_bias=True)
        with self.assertRaises(ValueError):
            GraniteMoeHybridConfig(
                **{k: v for k, v in config.to_dict().items() if k not in ("model_type", "mlp_bias")},
                mlp_bias=True,
            )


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
        self.assertIn(
            "shared_mlp.input_linear.weight^T -> model.layers.$LAYER_ID.shared_mlp.up_gate_proj.weight", statements
        )
        self.assertIn(
            "shared_mlp.output_linear.weight^T -> model.layers.$LAYER_ID.shared_mlp.down_proj.weight", statements
        )
        self.assertIn("model.embed_tokens.weight -> lm_head.weight", tied_statements)
        inv_statements = GraniteMoeHybridForCausalLM._gen_inv_aoa_config(tied_config)["aoa_statements"]
        inv_text = "\n".join(inv_statements)
        self.assertIn(
            "shared_mlp.up_gate_proj.weight^T -> model.layers.$LAYER_ID.shared_mlp.input_linear.weight", inv_text
        )
        self.assertIn(
            "shared_mlp.down_proj.weight^T -> model.layers.$LAYER_ID.shared_mlp.output_linear.weight", inv_text
        )
        self.assertNotIn("lm_head", inv_text)

        untied_config = self._config(tie_word_embeddings=False)
        untied_statements = GraniteMoeHybridForCausalLM._gen_aoa_config(untied_config)["aoa_statements"]
        self.assertIn("lm_head.weight -> lm_head.weight", untied_statements)

        biased_config = self._config(attention_bias=True)
        biased_statements = GraniteMoeHybridForCausalLM._gen_aoa_config(biased_config)["aoa_statements"]
        biased_inv_statements = GraniteMoeHybridForCausalLM._gen_inv_aoa_config(biased_config)["aoa_statements"]
        self.assertFalse(any(".bias" in statement for statement in tied_statements))
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            statement = f"model.layers.$LAYER_ID.self_attn.{proj_name}.bias -> model.layers.$LAYER_ID.self_attn.{proj_name}.bias"
            self.assertIn(statement, biased_statements)
            self.assertIn(statement, biased_inv_statements)
        base_statements = GraniteMoeHybridModel._gen_aoa_config(biased_config)["aoa_statements"]
        self.assertIn(
            "model.layers.$LAYER_ID.self_attn.q_proj.bias -> layers.$LAYER_ID.self_attn.q_proj.bias",
            base_statements,
        )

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

    @parameterized.expand([(0.5,), (0.125,)])
    def test_attention_scaling_matches_eager(self, attention_multiplier):
        config = self._config(attention_multiplier=attention_multiplier)
        paddle.seed(0)
        model = GraniteMoeHybridForCausalLM(config)
        model.eval()
        input_ids = paddle.to_tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        row_indices = paddle.full([2, 1, 4], 4, dtype="int32")
        logits = {}
        for implementation in ("eager", "sdpa"):
            config._attn_implementation = implementation
            for use_cache in (False, True):
                logits[(implementation, use_cache)] = model(
                    input_ids,
                    attn_mask_startend_row_indices=row_indices,
                    use_cache=use_cache,
                    return_dict=True,
                ).logits.astype("float32")
        for use_cache in (False, True):
            paddle.testing.assert_close(
                logits[("eager", use_cache)],
                logits[("sdpa", use_cache)],
                rtol=1e-5,
                atol=1e-5,
            )

    def test_attention_scaling_applied_once(self):
        config = self._config(attention_multiplier=0.5)
        config._attn_implementation = "sdpa"
        paddle.seed(0)
        attention = GraniteMoeHybridAttention(config, 0)
        attention.eval()
        hidden_states = paddle.randn([1, 4, config.hidden_size])
        position_ids = paddle.arange(4, dtype="int64").unsqueeze(0)
        position_embeddings = GraniteMoeHybridRotaryEmbedding(config)(hidden_states, position_ids)
        output, _ = attention(hidden_states, position_embeddings=position_embeddings)

        def project(weight, num_heads):
            return weight(hidden_states).reshape([1, 4, num_heads, config.head_dim]).transpose([0, 2, 1, 3])

        query_states = project(attention.q_proj, attention.num_heads)
        key_states = project(attention.k_proj, attention.num_key_value_heads)
        value_states = project(attention.v_proj, attention.num_key_value_heads)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, *position_embeddings)
        key_states = repeat_kv(key_states, attention.num_key_value_groups)
        value_states = repeat_kv(value_states, attention.num_key_value_groups)
        scores = paddle.matmul(query_states, key_states.transpose([0, 1, 3, 2])) * config.attention_multiplier
        causal_mask = paddle.scale(
            paddle.tril(paddle.ones([1, 1, 4, 4], dtype="bool")).astype("float32"), 1e6, -1.0, False
        )
        probs = paddle.nn.functional.softmax(scores + causal_mask, axis=-1)
        reference = paddle.matmul(probs, value_states).transpose([0, 2, 1, 3]).reshape([1, 4, -1])
        reference = attention.o_proj(reference)
        paddle.testing.assert_close(output, reference, rtol=1e-5, atol=1e-5)

    def test_attention_multiplier_affects_logits(self):
        input_ids = paddle.to_tensor([[1, 2, 3, 4]])
        logits = []
        for multiplier in (0.5, 1.0):
            paddle.seed(0)
            model = GraniteMoeHybridForCausalLM(self._config(attention_multiplier=multiplier))
            model.eval()
            logits.append(model(input_ids, return_dict=True).logits)
        self.assertFalse(bool(paddle.allclose(logits[0], logits[1])))

    def test_shared_mlp_uses_default_names(self):
        model = GraniteMoeHybridForCausalLM(self._config())
        state_dict = model.state_dict()
        suffixes = {key.rsplit("shared_mlp.", 1)[-1] for key in state_dict if "shared_mlp." in key}
        self.assertEqual(suffixes, {"up_gate_proj.weight", "down_proj.weight"})

    def test_resize_token_embeddings_single_device(self):
        config = self._config(embedding_multiplier=2.0)
        model = GraniteMoeHybridForCausalLM(config)
        embedding = model.get_input_embeddings()
        self.assertIs(model.resize_token_embeddings(None), embedding)
        self.assertIs(model.resize_token_embeddings(config.vocab_size), embedding)

        old_vocab_size = config.vocab_size
        grown = model.resize_token_embeddings(old_vocab_size + 16)
        self.assertEqual(grown.weight.shape[0], old_vocab_size + 16)
        self.assertEqual(config.vocab_size, old_vocab_size + 16)

        shrunk = model.resize_token_embeddings(old_vocab_size)
        self.assertEqual(shrunk.weight.shape[0], old_vocab_size)
        self.assertEqual(config.vocab_size, old_vocab_size)
        input_ids = ids_tensor([1, 3], old_vocab_size, dtype=paddle.int64)
        self.assertEqual(model(input_ids, return_dict=True).logits.shape[-1], old_vocab_size)

    def test_resize_token_embeddings_tensor_parallel(self):
        config = self._config()
        model = GraniteMoeHybridForCausalLM(config)
        tp_embedding = object.__new__(GraniteMoeHybridVocabParallelEmbedding)
        model.model.embed_tokens = tp_embedding
        self.assertIs(model.get_input_embeddings(), tp_embedding)
        self.assertIs(model.resize_token_embeddings(None), tp_embedding)
        self.assertIs(model.resize_token_embeddings(config.vocab_size), tp_embedding)
        for new_num_tokens in (config.vocab_size // 2, config.vocab_size + 8):
            with self.subTest(new_num_tokens=new_num_tokens):
                with self.assertRaises(NotImplementedError):
                    model.resize_token_embeddings(new_num_tokens)

    def test_tensor_parallel_attention_bias(self):
        config = self._config(attention_bias=True)
        config.tensor_model_parallel_size = 2
        paddle.seed(0)
        head_dim = config.head_dim
        global_biases = {
            "q_proj": paddle.randn([head_dim * config.num_attention_heads]),
            "k_proj": paddle.randn([head_dim * config.num_key_value_heads]),
            "v_proj": paddle.randn([head_dim * config.num_key_value_heads]),
        }
        local_sizes = {
            "q_proj": head_dim * config.num_attention_heads // 2,
            "k_proj": head_dim * config.num_key_value_heads // 2,
            "v_proj": head_dim * config.num_key_value_heads // 2,
        }
        for proj_name, global_bias in global_biases.items():
            with self.subTest(proj_name=proj_name):
                local_biases = []
                for rank in range(2):
                    config.tensor_parallel_rank = rank
                    actions = GraniteMoeHybridModel._get_tensor_parallel_mappings(config, is_split=True)
                    local = actions[f"layers.0.self_attn.{proj_name}.bias"](global_bias)
                    self.assertEqual(local.shape[0], local_sizes[proj_name])
                    local_biases.append(local)
                config.tensor_parallel_rank = 0
                merge_actions = GraniteMoeHybridModel._get_tensor_parallel_mappings(config, is_split=False)
                merged = merge_actions[f"layers.0.self_attn.{proj_name}.bias"](local_biases)
                self.assertTrue(paddle.allclose(merged.astype("float32"), global_bias, atol=1e-6))

        actions = GraniteMoeHybridModel._get_tensor_parallel_mappings(config, is_split=True)
        self.assertNotIn("layers.0.self_attn.o_proj.bias", actions)
        model = GraniteMoeHybridForCausalLM(self._config(attention_bias=True))
        self.assertEqual(list(model.model.layers[0].self_attn.o_proj.bias.shape), [config.hidden_size])

    def test_tensor_parallel_mappings_cover_shared_mlp(self):
        config = self._config()
        config.tensor_model_parallel_size = 2
        config.tensor_parallel_rank = 0
        for is_split in (True, False):
            actions = GraniteMoeHybridModel._get_tensor_parallel_mappings(config, is_split=is_split)
            self.assertIn("layers.0.shared_mlp.up_gate_proj.weight", actions)
            self.assertIn("layers.0.shared_mlp.down_proj.weight", actions)

    def test_tensor_parallel_split_merge_roundtrip(self):
        config = self._config()
        config.tensor_model_parallel_size = 2
        paddle.seed(0)
        global_weights = {
            "up_gate_proj": paddle.randn([config.hidden_size, 2 * config.shared_intermediate_size]),
            "down_proj": paddle.randn([config.shared_intermediate_size, config.hidden_size]),
        }
        local_shapes = {
            "up_gate_proj": [config.hidden_size, config.shared_intermediate_size],
            "down_proj": [config.shared_intermediate_size // 2, config.hidden_size],
        }
        for name, global_weight in global_weights.items():
            with self.subTest(name=name):
                local_weights = []
                for rank in range(2):
                    config.tensor_parallel_rank = rank
                    actions = GraniteMoeHybridModel._get_tensor_parallel_mappings(config, is_split=True)
                    local = actions[f"layers.0.shared_mlp.{name}.weight"](global_weight)
                    self.assertEqual(list(local.shape), local_shapes[name])
                    local_weights.append(local)
                config.tensor_parallel_rank = 0
                actions = GraniteMoeHybridModel._get_tensor_parallel_mappings(config, is_split=False)
                merged = actions[f"layers.0.shared_mlp.{name}.weight"](local_weights)
                self.assertTrue(paddle.allclose(merged.astype("float32"), global_weight, atol=1e-6))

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

    def test_pp_embedding_no_rope_identity_rotation(self):
        config = self._config(position_embedding_type=None)
        pipe = self._embedding_pipe(config)
        input_ids = ids_tensor([2, 4], config.vocab_size, dtype=paddle.int64)
        attention_mask = paddle.ones([2, 4], dtype="int32")
        outputs = pipe((input_ids, attention_mask))
        self.assertEqual(len(outputs), 4)
        cos, sin = outputs[3][0], outputs[3][1]
        self.assertEqual(list(cos.shape), [1, 1, config.head_dim])
        self.assertTrue(bool((cos == 1.0).all()))
        self.assertTrue(bool((sin == 0.0).all()))

    @parameterized.expand(
        [
            (position_embedding_type, recompute)
            for position_embedding_type in ("rope", None)
            for recompute in (False, True)
        ]
    )
    def test_pipeline_stages_match_regular_model(self, position_embedding_type, with_recompute):
        config = self._config(position_embedding_type=position_embedding_type)
        if with_recompute:
            config.recompute_granularity = "full"
            config.recompute_method = "uniform"
            config.recompute_num_layers = 1
        paddle.seed(0)
        model = GraniteMoeHybridForCausalLM(config)
        model.train()

        embed = self._embedding_pipe(config)
        embed.embed_tokens.set_state_dict(model.model.embed_tokens.state_dict())
        decoder_layer_pipe = make_decoder_layer_pipe(GraniteMoeHybridDecoderLayer)
        layers = [decoder_layer_pipe(config, i) for i in range(config.num_hidden_layers)]
        for index, layer in enumerate(layers):
            layer.set_state_dict(model.model.layers[index].state_dict())
        norm = RMSNormPipe(config)
        norm.set_state_dict(model.model.norm.state_dict())
        head = GraniteMoeHybridLMHeadPipe(config)
        head.set_state_dict(model.lm_head.state_dict())

        input_ids = paddle.to_tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        seq_len = 4
        # FlashMask convention: start index is the first masked query row for each key column.
        row_indices = paddle.full([2, 1, seq_len], seq_len, dtype="int32")
        row_indices[1, 0, seq_len - 1] = seq_len - 1
        block_mask = paddle.tril(paddle.ones([2, seq_len, seq_len], dtype="bool")).unsqueeze(1)
        block_mask[1, :, :, seq_len - 1] = False

        for attention_mask in (row_indices, block_mask):
            with self.subTest(mask_shape=attention_mask.shape):
                states = embed((input_ids, attention_mask))
                for layer in layers:
                    states = layer(states)
                logits = head(norm(states))
                if attention_mask.ndim == 4:
                    expected = model(input_ids, attention_mask=attention_mask, return_dict=True).logits
                else:
                    expected = model(input_ids, attn_mask_startend_row_indices=attention_mask, return_dict=True).logits
                paddle.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-6)


class GraniteMoeHybridCompatibilityTest(unittest.TestCase):
    @classmethod
    @require_package("transformers", "torch")
    def setUpClass(cls):
        import torch
        from transformers import GraniteMoeHybridConfig as HFGraniteMoeHybridConfig
        from transformers import (
            GraniteMoeHybridForCausalLM as HFGraniteMoeHybridForCausalLM,
        )

        cls.torch_model_paths = {}
        for tie_word_embeddings in (False, True):
            for attention_bias in (False, True):
                torch.manual_seed(0)
                config = HFGraniteMoeHybridConfig(
                    vocab_size=128,
                    hidden_size=64,
                    intermediate_size=128,
                    shared_intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=64,
                    attention_multiplier=0.5,
                    embedding_multiplier=2.0,
                    logits_scaling=2.0,
                    residual_multiplier=1.0,
                    tie_word_embeddings=tie_word_embeddings,
                    attention_bias=attention_bias,
                    layer_types=["attention"] * 2,
                    num_local_experts=0,
                    num_experts_per_tok=0,
                    fuse_rms_norm=False,
                )
                model = HFGraniteMoeHybridForCausalLM(config)
                if attention_bias:
                    with torch.no_grad():
                        for name, parameter in model.named_parameters():
                            if name.endswith(".bias"):
                                parameter.copy_(torch.randn_like(parameter) * 0.02 + 0.1)
                path = tempfile.TemporaryDirectory().name
                model.save_pretrained(path)
                cls.torch_model_paths[(tie_word_embeddings, attention_bias)] = path

    @require_package("transformers", "torch")
    def _load_pair(self, tie_word_embeddings, attention_bias):
        import torch
        from transformers import (
            GraniteMoeHybridForCausalLM as HFGraniteMoeHybridForCausalLM,
        )

        path = self.torch_model_paths[(tie_word_embeddings, attention_bias)]
        torch_model = HFGraniteMoeHybridForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
        torch_model.eval()
        paddle_model = GraniteMoeHybridForCausalLM.from_pretrained(
            path, dtype="float32", load_checkpoint_format="flex_checkpoint"
        )
        paddle_model.eval()
        return torch_model, paddle_model

    def _assert_weights_equal(self, torch_model, paddle_model):
        paddle_state = paddle_model.state_dict()
        transposed = (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "up_gate_proj.weight",
            "down_proj.weight",
        )
        renamed = {
            "shared_mlp.input_linear.weight": "shared_mlp.up_gate_proj.weight",
            "shared_mlp.output_linear.weight": "shared_mlp.down_proj.weight",
        }
        missing, mismatched = [], []
        for name, tensor in torch_model.state_dict().items():
            for hf_name, pf_name in renamed.items():
                if name.endswith(hf_name):
                    name = name[: -len(hf_name)] + pf_name
                    break
            if name not in paddle_state:
                missing.append(name)
                continue
            expected = tensor.detach().float().numpy()
            if name.endswith(transposed):
                expected = expected.T
            actual = paddle_state[name].astype("float32").numpy()
            if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-6):
                mismatched.append(name)
        self.assertEqual(missing, [])
        self.assertEqual(mismatched, [])

    def _assert_attention_bias(self, paddle_model, attention_bias):
        state_dict = paddle_model.state_dict()
        for layer_idx in range(2):
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                key = f"model.layers.{layer_idx}.self_attn.{proj_name}.bias"
                if attention_bias:
                    self.assertIn(key, state_dict)
                    self.assertTrue(bool((state_dict[key] != 0).any()))
                else:
                    self.assertNotIn(key, state_dict)

    @require_package("transformers", "torch")
    def test_converter_from_hf_weights_and_logits(self):
        import torch

        input_ids = np.random.RandomState(0).randint(10, 100, [2, 8])
        for tie_word_embeddings in (False, True):
            for attention_bias in (False, True):
                with self.subTest(tie_word_embeddings=tie_word_embeddings, attention_bias=attention_bias):
                    torch_model, paddle_model = self._load_pair(tie_word_embeddings, attention_bias)
                    self._assert_weights_equal(torch_model, paddle_model)
                    self._assert_attention_bias(paddle_model, attention_bias)
                    with torch.no_grad():
                        torch_logits = torch_model(torch.tensor(input_ids), return_dict=False)[0].float().numpy()
                    paddle_logits = (
                        paddle_model(paddle.to_tensor(input_ids), return_dict=True).logits.astype("float32").numpy()
                    )
                    np.testing.assert_allclose(paddle_logits, torch_logits, rtol=1e-4, atol=1e-4)

    @require_package("transformers", "torch")
    def test_inverse_converter_roundtrip(self):
        import torch
        from safetensors import safe_open
        from transformers import (
            GraniteMoeHybridForCausalLM as HFGraniteMoeHybridForCausalLM,
        )

        input_ids = np.random.RandomState(0).randint(10, 100, [2, 8])
        for tie_word_embeddings in (False, True):
            for attention_bias in (False, True):
                with self.subTest(tie_word_embeddings=tie_word_embeddings, attention_bias=attention_bias):
                    _, paddle_model = self._load_pair(tie_word_embeddings, attention_bias)
                    paddle_logits = (
                        paddle_model(paddle.to_tensor(input_ids), return_dict=True).logits.astype("float32").numpy()
                    )
                    with tempfile.TemporaryDirectory() as tmpdir:
                        paddle_model.save_pretrained(tmpdir, save_checkpoint_format="flex_checkpoint")
                        saved_keys = set()
                        for filename in os.listdir(tmpdir):
                            if filename.endswith(".safetensors"):
                                with safe_open(os.path.join(tmpdir, filename), framework="np") as handle:
                                    saved_keys |= set(handle.keys())
                        hf_model = HFGraniteMoeHybridForCausalLM.from_pretrained(tmpdir, torch_dtype=torch.float32)
                        hf_model.eval()
                        with torch.no_grad():
                            hf_logits = hf_model(torch.tensor(input_ids), return_dict=False)[0].float().numpy()
                    self.assertEqual(saved_keys, set(hf_model.state_dict().keys()))
                    np.testing.assert_allclose(hf_logits, paddle_logits, rtol=1e-4, atol=1e-4)


class GraniteMoeHybridPipelineTest(unittest.TestCase):
    def _config(self):
        return GraniteMoeHybridConfig(
            vocab_size=99,
            hidden_size=32,
            intermediate_size=64,
            shared_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            fuse_rms_norm=False,
        )

    def test_embed_cls_binds_without_instance(self):
        self.assertIsInstance(GraniteMoeHybridForCausalLMPipe.__dict__.get("_embed_cls"), staticmethod)
        pipe_probe = object.__new__(GraniteMoeHybridForCausalLMPipe)
        config = self._config()
        self.assertIsInstance(pipe_probe._embed_cls(config), GraniteMoeHybridEmbedding)
        self.assertIsInstance(pipe_probe._rotary_emb_cls(config), GraniteMoeHybridRotaryEmbedding)

    @require_gpu(min_gpus=2)
    def test_pipeline_model_construction(self):
        # PADDLEFORMERS_TESTING=1 python -m paddle.distributed.launch --gpus 0,1 --log_dir tmp/granite_pp \
        #     python -m pytest tests/transformers/granitemoehybrid/test_modeling.py -k test_pipeline_model_construction
        from paddle.distributed import fleet

        if paddle.distributed.get_world_size() != 2:
            self.skipTest("Launch with 2 distributed workers for PP=2.")
        paddle.set_device(f"gpu:{paddle.distributed.ParallelEnv().dev_id}")
        if getattr(fleet.fleet, "_hcg", None) is None:
            strategy = fleet.DistributedStrategy()
            strategy.hybrid_configs = dict(dp_degree=1, mp_degree=1, pp_degree=2, sharding_degree=1)
            strategy.pipeline_configs = dict(micro_batch_size=1, accumulate_steps=1)
            fleet.init(is_collective=True, strategy=strategy)

        for tie_word_embeddings in (False, True):
            for position_embedding_type in ("rope", None):
                with self.subTest(
                    tie_word_embeddings=tie_word_embeddings,
                    position_embedding_type=position_embedding_type,
                ):
                    config = self._config()
                    config.tie_word_embeddings = tie_word_embeddings
                    config.position_embedding_type = position_embedding_type
                    pipe = GraniteMoeHybridForCausalLMPipe(config)
                    stages = pipe.run_function
                    self.assertTrue(stages)
                    has_embedding = any(isinstance(stage, EmbeddingPipe) for stage in stages)
                    has_lm_head = any(isinstance(stage, GraniteMoeHybridLMHeadPipe) for stage in stages)
                    self.assertEqual(has_embedding, pipe._stage_id == 0)
                    self.assertEqual(has_lm_head, pipe._stage_id == pipe._num_stages - 1)
                    self.assertTrue(list(pipe.parameters()))


class GraniteMoeHybridTokenizerTest(unittest.TestCase):
    def test_dedicated_tokenizer_module_removed(self):
        import paddleformers.transformers.granitemoehybrid as module

        self.assertFalse(hasattr(module, "GraniteMoeHybridTokenizer"))
        with self.assertRaises(ImportError):
            importlib.import_module("paddleformers.transformers.granitemoehybrid.tokenizer")

    @require_package("tokenizers")
    def test_auto_tokenizer_from_checkpoint_config(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {"[PAD]": 0, "[UNK]": 1, "<s>": 2, "</s>": 3, "hello": 4, "world": 5}
        tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        with tempfile.TemporaryDirectory() as tmpdir:
            tokenizer.save(os.path.join(tmpdir, "tokenizer.json"))
            with open(os.path.join(tmpdir, "config.json"), "w") as handle:
                json.dump({"model_type": "granitemoehybrid"}, handle)
            with open(os.path.join(tmpdir, "tokenizer_config.json"), "w") as handle:
                json.dump(
                    {
                        "tokenizer_class": "PreTrainedTokenizerFast",
                        "unk_token": "[UNK]",
                        "pad_token": "[PAD]",
                        "bos_token": "<s>",
                        "eos_token": "</s>",
                        "model_max_length": 64,
                    },
                    handle,
                )
            loaded = AutoTokenizer.from_pretrained(tmpdir)
        encoded = loaded("hello world")["input_ids"]
        self.assertEqual(loaded.decode(encoded), "hello world")
        self.assertEqual(loaded.pad_token, "[PAD]")
        self.assertEqual(loaded.unk_token, "[UNK]")
        self.assertEqual(loaded.eos_token, "</s>")


class GraniteMoeHybridGenerationD2STest(GenerationD2STestMixin, unittest.TestCase):
    internal_testing_model = None
