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

import inspect
import os
import tempfile
import unittest

import numpy as np
import paddle

from paddleformers.transformers import (
    Florence2Config,
    Florence2ForConditionalGeneration,
    Florence2VisionModel,
)
from tests.testing_utils import require_package, slow
from tests.transformers.test_configuration_common import ConfigTester
from tests.transformers.test_generation_utils import GenerationTesterMixin
from tests.transformers.test_modeling_common import (
    ModelTesterMixin,
    floats_tensor,
    ids_tensor,
)


class Florence2ModelTester:
    def __init__(
        self,
        parent,
        batch_size=2,
        seq_length=5,
        decoder_seq_length=4,
        image_size=32,
        vocab_size=100,
        hidden_size=32,
        encoder_layers=2,
        decoder_layers=2,
        num_attention_heads=4,
        is_training=False,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.decoder_seq_length = decoder_seq_length
        self.image_size = image_size
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = encoder_layers
        self.expected_num_hidden_layers = encoder_layers + 1
        self.is_training = is_training

        self.image_feature_length = 2
        self.encoder_seq_length = seq_length + self.image_feature_length
        self.decoder_key_length = decoder_seq_length

    def get_config(self):
        return Florence2Config(
            vision_config={
                "depths": [1, 1, 1, 1],
                "dim_embed": [16, 32, 64, 128],
                "num_heads": [2, 4, 8, 16],
                "num_groups": [2, 4, 8, 16],
                "window_size": 4,
                "projection_dim": self.hidden_size,
                "drop_path_rate": 0.0,
                "image_feature_source": ["spatial_avg_pool", "temporal_avg_pool"],
            },
            text_config={
                "vocab_size": self.vocab_size,
                "d_model": self.hidden_size,
                "encoder_layers": self.encoder_layers,
                "decoder_layers": self.decoder_layers,
                "encoder_attention_heads": self.num_attention_heads,
                "decoder_attention_heads": self.num_attention_heads,
                "encoder_ffn_dim": self.hidden_size * 2,
                "decoder_ffn_dim": self.hidden_size * 2,
                "max_position_embeddings": 128,
                "dropout": 0.0,
                "attention_dropout": 0.0,
                "activation_dropout": 0.0,
                "use_cache": True,
            },
            projection_dim=self.hidden_size,
            vocab_size=self.vocab_size,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )

    def prepare_config_and_inputs(self):
        config = self.get_config()
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size, dtype=paddle.int64)
        decoder_input_ids = ids_tensor([self.batch_size, self.decoder_seq_length], self.vocab_size, dtype=paddle.int64)
        labels = ids_tensor([self.batch_size, self.decoder_seq_length], self.vocab_size, dtype=paddle.int64)
        attention_mask = paddle.ones([self.batch_size, self.seq_length], dtype="int64")
        pixel_values = floats_tensor([self.batch_size, 3, self.image_size, self.image_size])
        return config, input_ids, attention_mask, decoder_input_ids, labels, pixel_values

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, attention_mask, decoder_input_ids, _, pixel_values = self.prepare_config_and_inputs()
        inputs_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "pixel_values": pixel_values,
            "use_cache": False,
        }
        return config, inputs_dict

    def create_and_check_model(self, config, input_ids, attention_mask, decoder_input_ids, labels, pixel_values):
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        with paddle.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                pixel_values=pixel_values,
                use_cache=False,
            )
            loss_outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                labels=labels,
                use_cache=False,
            )

        self.parent.assertEqual(
            list(outputs.logits.shape), [self.batch_size, self.decoder_seq_length, self.vocab_size]
        )
        self.parent.assertEqual(loss_outputs.loss.ndim, 0)


class Florence2ModelTest(ModelTesterMixin, GenerationTesterMixin, unittest.TestCase):
    base_model_class = Florence2ForConditionalGeneration
    all_model_classes = (Florence2ForConditionalGeneration,)
    all_generative_model_classes = {Florence2ForConditionalGeneration: (None, "florence2")}
    is_encoder_decoder = True
    has_attentions = False
    test_mismatched_shapes = False

    def setUp(self):
        self.model_tester = Florence2ModelTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=Florence2Config,
            common_properties=["vocab_size"],
            vocab_size=100,
            projection_dim=32,
        )

    def test_config(self):
        self.config_tester.create_and_test_config_common_properties()
        self.config_tester.create_and_test_config_to_json_string()
        self.config_tester.create_and_test_config_to_json_file()
        self.config_tester.create_and_test_config_from_and_save_pretrained()
        self.config_tester.create_and_test_config_with_num_classes()
        self.config_tester.create_and_test_config_with_num_labels()
        self.config_tester.check_config_can_be_init_without_params()

    def test_florence2_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)

    def test_save_load(self):
        super().test_save_load()

    def test_determinism(self):
        super().test_determinism()

    def test_hidden_states_output(self):
        super().test_hidden_states_output()

    def test_resize_tokens_embeddings(self):
        super().test_resize_tokens_embeddings()

    def _get_generation_inputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        input_ids = inputs_dict["input_ids"][:1].clone()
        attention_mask = inputs_dict["attention_mask"][:1].clone()
        pixel_values = inputs_dict["pixel_values"][:1].clone()
        return config, input_ids, attention_mask, pixel_values

    def test_greedy_generate(self):
        config, input_ids, attention_mask, pixel_values = self._get_generation_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        with paddle.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                max_new_tokens=3,
                decode_strategy="greedy_search",
            )[0]

        self.assertEqual(generated.shape[0], input_ids.shape[0])
        self.assertGreaterEqual(generated.shape[1], 1)

    def test_beam_search_generate(self):
        config, input_ids, attention_mask, pixel_values = self._get_generation_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        with paddle.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                max_new_tokens=3,
                decode_strategy="beam_search",
                num_beams=2,
            )[0]

        self.assertEqual(generated.shape[0], input_ids.shape[0])
        self.assertGreaterEqual(generated.shape[1], 1)

    def test_sample_generate(self):
        config, input_ids, attention_mask, pixel_values = self._get_generation_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        paddle.seed(1234)
        with paddle.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                max_new_tokens=3,
                decode_strategy="sampling",
                top_k=10,
            )[0]

        self.assertEqual(generated.shape[0], input_ids.shape[0])
        self.assertGreaterEqual(generated.shape[1], 1)

    def test_forward_without_input_ids(self):
        config, _, _, decoder_input_ids, _, pixel_values = self.model_tester.prepare_config_and_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        with paddle.no_grad():
            outputs = model(
                pixel_values=pixel_values[:1],
                decoder_input_ids=decoder_input_ids[:1],
                use_cache=False,
            )

        self.assertEqual(list(outputs.logits.shape), [1, self.model_tester.decoder_seq_length, config.vocab_size])

    def test_generate_without_input_ids(self):
        config, _, _, pixel_values = self._get_generation_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        with paddle.no_grad():
            generated = model.generate(
                pixel_values=pixel_values,
                max_new_tokens=3,
                decode_strategy="greedy_search",
            )[0]

        self.assertEqual(generated.shape[0], pixel_values.shape[0])
        self.assertGreaterEqual(generated.shape[1], 1)

    def test_generation_cache_updates_and_matches_full_decode(self):
        (
            config,
            input_ids,
            attention_mask,
            decoder_input_ids,
            _,
            pixel_values,
        ) = self.model_tester.prepare_config_and_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()
        input_ids = input_ids[:1]
        attention_mask = attention_mask[:1]
        pixel_values = pixel_values[:1]
        decoder_input_ids = decoder_input_ids[:1, :2]

        with paddle.no_grad():
            full_outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                decoder_input_ids=decoder_input_ids,
                use_cache=True,
            )
            first_outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                decoder_input_ids=decoder_input_ids[:, :1],
                use_cache=True,
            )

            model_kwargs = model.language_model.update_model_kwargs_for_generation(
                first_outputs,
                {},
                is_encoder_decoder=True,
            )
            prepared = model.language_model.prepare_inputs_for_generation(
                decoder_input_ids,
                encoder_output=first_outputs.encoder_last_hidden_state,
                attention_mask=paddle.ones(first_outputs.encoder_last_hidden_state.shape[:2], dtype="int64"),
                **model_kwargs,
            )
            cached_outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                decoder_input_ids=decoder_input_ids[:, 1:],
                past_key_values=first_outputs.past_key_values,
                use_cache=True,
            )

        self.assertIsNotNone(first_outputs.past_key_values)
        self.assertIs(model_kwargs["past_key_values"], first_outputs.past_key_values)
        self.assertEqual(list(prepared["decoder_input_ids"].shape), [1, 1])
        paddle.testing.assert_close(cached_outputs.logits[:, -1], full_outputs.logits[:, -1], atol=1e-5, rtol=1e-5)

    @unittest.skip("Group beam search coverage is not required for Florence2")
    def test_group_beam_search_generate(self):
        pass

    def test_paddleformers_sft_labels(self):
        model = Florence2ForConditionalGeneration(self.model_tester.get_config())
        input_ids = paddle.to_tensor([[10, 11, 12, 20, 21, 2]])
        labels = paddle.to_tensor([[-100, -100, 20, 21, 2, -100]])
        source_ids, decoder_labels, source_mask = model._split_sft_inputs(input_ids, labels, None)
        self.assertEqual(source_ids.tolist(), [[10, 11, 12]])
        self.assertEqual(decoder_labels.tolist(), [[20, 21, 2]])
        self.assertEqual(source_mask.tolist(), [[1, 1, 1]])
        self.assertTrue(model._is_sft_inputs(input_ids, labels))

    def test_seq2seq_labels_with_source_length_are_not_resplit(self):
        model = Florence2ForConditionalGeneration(self.model_tester.get_config())
        model.eval()
        input_ids = paddle.to_tensor([[10, 11, 12, 13]])
        labels = paddle.to_tensor([[0, 20, 21, 2]])
        loss = model(input_ids=input_ids, labels=labels).loss
        expected = model.language_model(
            inputs_embeds=model.get_input_embeddings()(input_ids), labels=labels, return_dict=True
        ).loss
        paddle.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)
        self.assertFalse(model._is_sft_inputs(input_ids, labels))

    def test_sft_rows_with_several_responses_are_rejected(self):
        # Packed / padding-free / multi-turn rows hold more than one supervised span.
        model = Florence2ForConditionalGeneration(self.model_tester.get_config())
        input_ids = paddle.to_tensor([[10, 11, 20, 2, 12, 13, 21, 2]])
        labels = paddle.to_tensor([[-100, 20, 2, -100, -100, 21, 2, -100]])
        self.assertTrue(model._is_sft_inputs(input_ids, labels))
        with self.assertRaisesRegex(ValueError, "packing"):
            model(input_ids=input_ids, labels=labels)

    def test_sft_batch_with_different_lengths(self):
        # Rows of different prompt/response lengths exercise the padding branches of `_split_sft_inputs`.
        model = Florence2ForConditionalGeneration(self.model_tester.get_config())
        model.train()
        input_ids = paddle.to_tensor([[0, 10, 2, 0, 20, 2, 1, 1], [0, 10, 11, 2, 0, 30, 31, 2]])
        labels = paddle.to_tensor([[-100, -100, 0, 20, 2, -100, -100, -100], [-100, -100, -100, 0, 30, 31, 2, -100]])
        self.assertTrue(model._is_sft_inputs(input_ids, labels))
        source_ids, decoder_labels, source_mask = model._split_sft_inputs(input_ids, labels, None)
        self.assertEqual(source_ids.tolist(), [[0, 10, 2, 1], [0, 10, 11, 2]])
        self.assertEqual(source_mask.tolist(), [[1, 1, 1, 0], [1, 1, 1, 1]])
        self.assertEqual(decoder_labels.tolist(), [[0, 20, 2, -100], [0, 30, 31, 2]])

        pixel_values = floats_tensor([2, 3, self.model_tester.image_size, self.model_tester.image_size])
        loss = model(input_ids=input_ids, labels=labels, pixel_values=pixel_values).loss
        self.assertTrue(bool(paddle.isfinite(loss)))
        loss.backward()
        self.assertIsNotNone(model.image_projection.grad)
        self.assertIsNotNone(model.image_pos_embed.row_embeddings.weight.grad)
        self.assertIsNotNone(model.vision_tower.convs[0].proj.weight.grad)

    def test_sft_rows_without_supervised_tokens_are_ignored(self):
        # A row whose response was truncated away has only -100 labels and must not contribute to the loss.
        model = Florence2ForConditionalGeneration(self.model_tester.get_config())
        model.eval()
        input_ids = paddle.to_tensor([[0, 10, 2, 0, 20, 2], [0, 10, 11, 12, 13, 14]])
        labels = paddle.to_tensor([[-100, -100, 0, 20, 2, -100], [-100] * 6])
        self.assertTrue(model._is_sft_inputs(input_ids, labels))
        source_ids, decoder_labels, source_mask = model._split_sft_inputs(input_ids, labels, None)
        self.assertEqual(source_ids.tolist(), [[0, 10, 2], [0, 1, 1]])
        self.assertEqual(source_mask.tolist(), [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(decoder_labels.tolist(), [[0, 20, 2], [-100, -100, -100]])

        pixel_values = floats_tensor([2, 3, self.model_tester.image_size, self.model_tester.image_size])
        with paddle.no_grad():
            loss = model(input_ids=input_ids, labels=labels, pixel_values=pixel_values).loss
            supervised_loss = model(input_ids=input_ids[:1], labels=labels[:1], pixel_values=pixel_values[:1]).loss
            unsupervised_loss = model(input_ids=input_ids[1:], labels=labels[1:], pixel_values=pixel_values[1:]).loss
        paddle.testing.assert_close(loss, supervised_loss, atol=1e-5, rtol=1e-5)
        self.assertEqual(float(unsupervised_loss), 0.0)

    def test_over_long_sequences_are_rejected(self):
        # Positions come from a learned table, so sequences past its size must fail with a clear error instead of
        # an out-of-range embedding lookup.
        config = self.model_tester.get_config()
        max_positions = config.text_config.max_position_embeddings
        num_image_tokens = self.model_tester.image_feature_length
        model = Florence2ForConditionalGeneration(config)
        model.eval()
        pixel_values = floats_tensor([1, 3, self.model_tester.image_size, self.model_tester.image_size])
        input_ids = ids_tensor([1, max_positions], config.vocab_size, dtype=paddle.int64)
        decoder_input_ids = ids_tensor([1, max_positions + 1], config.vocab_size, dtype=paddle.int64)

        with paddle.no_grad():
            with self.assertRaisesRegex(
                ValueError, f"encoder sequence has {max_positions + num_image_tokens} positions"
            ):
                model(input_ids=input_ids, pixel_values=pixel_values, decoder_input_ids=decoder_input_ids[:, :2])
            with self.assertRaisesRegex(ValueError, f"decoder sequence has {max_positions + 1} positions"):
                model(input_ids=input_ids[:, :4], pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
            # Exactly at the limit on both sides still works.
            logits = model(
                input_ids=input_ids[:, : max_positions - num_image_tokens],
                pixel_values=pixel_values,
                decoder_input_ids=decoder_input_ids[:, :max_positions],
            ).logits
        self.assertEqual(list(logits.shape), [1, max_positions, config.vocab_size])

    def test_pixel_values_with_precomputed_encoder_inputs_are_rejected(self):
        config, input_ids, _, decoder_input_ids, _, pixel_values = self.model_tester.prepare_config_and_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()
        with paddle.no_grad():
            inputs_embeds = model.get_input_embeddings()(input_ids)
            encoder_output = model.get_encoder()(input_ids=input_ids)
            with self.assertRaisesRegex(ValueError, "pixel_values"):
                model(inputs_embeds=inputs_embeds, pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
            with self.assertRaisesRegex(ValueError, "pixel_values"):
                model(encoder_outputs=encoder_output, pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
            with self.assertRaisesRegex(ValueError, "pixel_values"):
                model.generate(inputs_embeds=inputs_embeds, pixel_values=pixel_values, max_new_tokens=2)

    def test_hf_encoder_outputs_alias(self):
        config, input_ids, attention_mask, decoder_input_ids, _, _ = self.model_tester.prepare_config_and_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()
        with paddle.no_grad():
            encoder_output = model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask)
            expected = model(
                attention_mask=attention_mask, decoder_input_ids=decoder_input_ids, encoder_output=encoder_output
            ).logits
            actual = model(
                attention_mask=attention_mask, decoder_input_ids=decoder_input_ids, encoder_outputs=encoder_output
            ).logits
        paddle.testing.assert_close(actual, expected)

    def test_generate_keeps_base_signature(self):
        params = list(inspect.signature(Florence2ForConditionalGeneration.generate).parameters.values())
        self.assertEqual([param.name for param in params[1:3]], ["input_ids", "generation_config"])
        self.assertTrue(
            all(params[index].kind is inspect.Parameter.KEYWORD_ONLY for index in range(6, 9)),
            "multimodal inputs must be keyword-only",
        )
        config, input_ids, attention_mask, _, _, pixel_values = self.model_tester.prepare_config_and_inputs()
        model = Florence2ForConditionalGeneration(config)
        model.eval()
        generated = model.generate(
            input_ids,
            None,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            max_new_tokens=2,
            decode_strategy="greedy_search",
        )[0]
        self.assertEqual(generated.shape[0], input_ids.shape[0])
        self.assertTrue(generated.stop_gradient)

    def test_loss_ignores_padded_labels(self):
        model = Florence2ForConditionalGeneration(self.model_tester.get_config())
        model.eval()
        input_ids = paddle.to_tensor([[10, 11, 12, 13]])
        loss = model(input_ids=input_ids, labels=paddle.to_tensor([[0, 20, 2]])).loss
        padded_loss = model(input_ids=input_ids, labels=paddle.to_tensor([[0, 20, 2, -100, -100]])).loss
        paddle.testing.assert_close(padded_loss, loss, atol=1e-6, rtol=1e-6)

    def test_lora_target_modules_and_freeze_config(self):
        import re

        from paddleformers.cli.utils.llm_utils import get_lora_target_modules
        from paddleformers.cli.utils.mllm_utils import (
            freeze_model_parameters,
            get_multimodel_lora_target_modules,
        )

        model = Florence2ForConditionalGeneration(self.model_tester.get_config())
        targets = get_lora_target_modules(model)
        linear_names = {name for name, layer in model.named_sublayers() if isinstance(layer, paddle.nn.Linear)}
        matched = {name for name, _ in model.named_sublayers() if any(re.fullmatch(t, name) for t in targets)}
        # Every Linear layer of the vision tower and the BART encoder-decoder, and nothing else.
        self.assertEqual(matched, linear_names)
        for target in targets:
            self.assertTrue(any(re.fullmatch(target, name) for name in linear_names), target)

        lora_targets = get_multimodel_lora_target_modules(model, targets, "freeze_vision freeze_aligner")
        self.assertEqual(lora_targets, [t for t in targets if t.startswith("language_model")])

        freeze_model_parameters(model, "freeze_vision freeze_aligner")
        for name, param in model.named_parameters():
            self.assertEqual(param.stop_gradient, not name.startswith("language_model"), name)


class Florence2VisionModelTest(unittest.TestCase):
    def test_from_pretrained_uses_vision_config(self):
        vision_config = Florence2ModelTester(self).get_config().vision_config
        self.assertIs(Florence2VisionModel.config_class, type(vision_config))
        model = Florence2VisionModel(vision_config)
        model.eval()
        pixel_values = floats_tensor([1, 3, 32, 32])
        with paddle.no_grad():
            expected = model(pixel_values)

        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save_pretrained(tmpdirname, save_safetensors=False, save_checkpoint_format="")
            loaded = Florence2VisionModel.from_pretrained(tmpdirname, convert_from_hf=False, load_checkpoint_format="")
            loaded.eval()
            with paddle.no_grad():
                actual = loaded(pixel_values)

        self.assertEqual(list(actual.shape), [1, expected.shape[1], vision_config.dim_embed[-1]])
        self.assertLessEqual(np.max(np.abs(expected.numpy() - actual.numpy())), 1e-5)


class Florence2ModelIntegrationTest(unittest.TestCase):
    @slow
    @require_package("PIL", "torch", "transformers")
    def test_pretrained_hf_logits_and_generation_parity(self):
        import torch
        from PIL import Image
        from transformers import AutoModelForCausalLM, AutoProcessor

        model_name_or_path = os.environ.get("FLORENCE2_PRETRAINED_MODEL", "microsoft/Florence-2-base")
        image = Image.new("RGB", (32, 32), color=(64, 128, 192))
        prompt = "<CAPTION>"

        torch_processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
        torch_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        ).eval()
        torch_inputs = torch_processor(text=prompt, images=image, return_tensors="pt")
        torch_decoder_input_ids = torch.tensor([[torch_model.config.decoder_start_token_id]], dtype=torch.long)
        with torch.no_grad():
            torch_logits = torch_model(
                **torch_inputs,
                decoder_input_ids=torch_decoder_input_ids,
                return_dict=True,
            ).logits
            torch_tokens = torch_model.generate(**torch_inputs, max_new_tokens=4, do_sample=False, num_beams=1)

        paddle_model = Florence2ForConditionalGeneration.from_pretrained(
            model_name_or_path,
            download_hub="huggingface",
            convert_from_hf=True,
            dtype="float32",
            load_checkpoint_format="",
        ).eval()
        paddle_inputs = {
            key: paddle.to_tensor(value.detach().cpu().numpy())
            for key, value in torch_inputs.items()
            if key in {"input_ids", "attention_mask", "pixel_values"}
        }
        paddle_decoder_input_ids = paddle.to_tensor([[paddle_model.config.decoder_start_token_id]], dtype="int64")
        with paddle.no_grad():
            paddle_logits = paddle_model(
                **paddle_inputs,
                decoder_input_ids=paddle_decoder_input_ids,
                return_dict=True,
            ).logits
            paddle_tokens = paddle_model.generate(
                **paddle_inputs,
                max_new_tokens=4,
                decode_strategy="greedy_search",
            )[0]

        self.assertLessEqual(
            np.max(
                np.abs(
                    paddle_logits.detach().cpu().reshape([-1])[:16].astype("float32").numpy()
                    - torch_logits.detach().cpu().reshape(-1)[:16].float().numpy()
                )
            ),
            1e-2,
        )
        self.assertEqual(
            paddle_tokens.detach().cpu().numpy().tolist()[0][:4],
            torch_tokens.detach().cpu().numpy().tolist()[0][:4],
        )


class Florence2ModelLocalPretrainedTest(unittest.TestCase):
    def test_local_save_load_consistency(self):
        config, inputs_dict = Florence2ModelTester(self).prepare_config_and_inputs_for_common()
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        with paddle.no_grad():
            expected = model(**inputs_dict).logits

        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save_pretrained(tmpdirname, save_safetensors=False, save_checkpoint_format="")
            loaded = Florence2ForConditionalGeneration.from_pretrained(
                tmpdirname, convert_from_hf=False, load_checkpoint_format=""
            )
            loaded.eval()
            with paddle.no_grad():
                actual = loaded(**inputs_dict).logits

        self.assertLessEqual(np.max(np.abs(expected.numpy() - actual.numpy())), 1e-5)

    def test_aoa_config_matches_transpose_rule(self):
        config = Florence2ModelTester(self).get_config()
        model = Florence2ForConditionalGeneration(config)
        expected = {
            key
            for key, value in model.state_dict().items()
            if value.ndim == 2
            and any(
                key.endswith(f".{name}.weight") for name in Florence2ForConditionalGeneration.transpose_weight_keys
            )
        }
        self.assertEqual(set(Florence2ForConditionalGeneration._hf_transposed_weight_keys(config)), expected)

    def test_flex_checkpoint_save_load_consistency(self):
        config, inputs_dict = Florence2ModelTester(self).prepare_config_and_inputs_for_common()
        model = Florence2ForConditionalGeneration(config)
        model.eval()

        with paddle.no_grad():
            expected = model(**inputs_dict).logits

        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save_pretrained(tmpdirname, save_checkpoint_format="flex_checkpoint")
            loaded = Florence2ForConditionalGeneration.from_pretrained(
                tmpdirname, convert_from_hf=True, load_checkpoint_format="flex_checkpoint"
            )
            loaded.eval()
            with paddle.no_grad():
                actual = loaded(**inputs_dict).logits

        self.assertIs(
            loaded.language_model.model.encoder.embed_tokens.weight, loaded.language_model.model.shared.weight
        )
        self.assertLessEqual(np.max(np.abs(expected.numpy() - actual.numpy())), 1e-5)


if __name__ == "__main__":
    unittest.main()
