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

import glob
import os
import tempfile
import unittest
from unittest import mock

import paddle
import paddle.nn.functional as F

from paddleformers.nn.lm_head import LMHead as GeneralLMHead
from paddleformers.nn.pp_model import GeneralModelForCausalLMPipe
from paddleformers.transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForCausalLMPipe,
    IndexConfig,
    IndexForCausalLM,
    IndexForCausalLMPipe,
    IndexModel,
)
from paddleformers.transformers.index.modeling import NormHead
from paddleformers.transformers.llama.modeling import LlamaModel


class IndexModelTest(unittest.TestCase):
    def setUp(self):
        self.config = IndexConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=32,
            pad_token_id=0,
            eos_token_id=2,
        )
        self.input_ids = paddle.to_tensor([[1, 4, 5, 2], [1, 6, 0, 0]], dtype="int64")
        self.mask = paddle.to_tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype="int64")

    def test_config_and_auto_routing(self):
        self.assertIs(IndexModel.base_model_class, IndexModel)
        self.assertIs(LlamaModel.base_model_class, LlamaModel)
        config = IndexConfig(norm_head=1, rope_scaling={"type": "linear", "factor": 2.0})
        self.assertEqual(config.model_type, "index")
        self.assertEqual(config.max_length, 4096)
        self.assertTrue(config.norm_head)
        self.assertEqual(AutoModelForCausalLMPipe._name_mapping["IndexModel_Import_Class"], "IndexForCausalLMPipe")
        self.assertEqual(AutoModelForCausalLMPipe._name_mapping["IndexForCausalLMPipe"], "index")
        with tempfile.TemporaryDirectory() as directory:
            IndexForCausalLM(self.config).save_pretrained(directory)
            self.assertIsInstance(AutoConfig.from_pretrained(directory), IndexConfig)
            self.assertIsInstance(AutoModel.from_pretrained(directory), IndexModel)
            self.assertIsInstance(AutoModelForCausalLM.from_pretrained(directory), IndexForCausalLM)

    def test_registration_isolation(self):
        self.assertIs(IndexModel.base_model_class, IndexModel)
        self.assertIs(LlamaModel.base_model_class, LlamaModel)
        self.assertNotEqual(IndexModel.config_class, LlamaModel.config_class)

    def test_loss_aligned_labels_ignore_index_and_loss_mask(self):
        model = IndexForCausalLM(self.config)
        logits = model(self.input_ids, return_dict=True).logits
        labels = paddle.to_tensor([[-100, 4, 5, 2], [1, -100, 0, -100]], dtype="int64")
        result = model(self.input_ids, labels=labels, return_dict=True)
        self.assertEqual(result.logits.shape, [2, 4, 32])
        expected_tokens = []
        for batch_idx in range(2):
            for token_idx in range(4):
                if labels[batch_idx, token_idx].item() != -100:
                    expected_tokens.append(
                        F.cross_entropy(
                            logits[batch_idx, token_idx].unsqueeze(0),
                            labels[batch_idx, token_idx].unsqueeze(0),
                        )
                    )
        expected = paddle.mean(paddle.stack(expected_tokens))
        self.assertTrue(paddle.allclose(result.loss, expected, atol=1e-6))

        loss_mask = paddle.to_tensor([[0, 1, 0, 0], [0, 0, 1, 0]], dtype="int64")
        masked = model(self.input_ids, labels=self.input_ids, loss_mask=loss_mask, return_dict=True)
        expected_masked = paddle.mean(
            paddle.stack(
                [
                    F.cross_entropy(logits[0, 1].unsqueeze(0), self.input_ids[0, 1].unsqueeze(0)),
                    F.cross_entropy(logits[1, 2].unsqueeze(0), self.input_ids[1, 2].unsqueeze(0)),
                ]
            )
        )
        self.assertTrue(paddle.allclose(masked.loss, expected_masked, atol=1e-6))

        empty = model(
            self.input_ids,
            labels=self.input_ids,
            loss_mask=paddle.zeros_like(self.input_ids),
            return_dict=True,
        )
        self.assertTrue(paddle.isnan(empty.loss))
        all_ignore = model(self.input_ids, labels=paddle.full_like(self.input_ids, -100), return_dict=True)
        self.assertTrue(paddle.isnan(all_ignore.loss))

    def test_norm_head_true_false(self):
        config = IndexConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            norm_head=True,
            pad_token_id=0,
        )
        norm_model = IndexForCausalLM(config)
        self.assertIsInstance(norm_model.lm_head, NormHead)
        self.assertIsInstance(norm_model.lm_head, GeneralLMHead)
        result = norm_model(self.input_ids, labels=self.input_ids, return_dict=True)
        result.loss.backward()
        self.assertTrue(paddle.isfinite(norm_model.lm_head.weight.grad).all())
        self.assertIsNotNone(norm_model.lm_head.weight.grad)

        norm_model.eval()
        hidden = paddle.randn([1, 4, 16])
        norm_model.lm_head(hidden)
        row_norm = paddle.linalg.norm(norm_model.lm_head.weight, axis=-1)
        self.assertTrue(paddle.allclose(row_norm, paddle.ones_like(row_norm), atol=1e-5))
        self.assertFalse(norm_model.lm_head.first_flag)

        plain_model = IndexForCausalLM(self.config)
        self.assertNotIsInstance(plain_model.lm_head, NormHead)
        self.assertIsInstance(plain_model.lm_head, GeneralLMHead)
        self.assertEqual(plain_model(self.input_ids, return_dict=True).logits.shape, [2, 4, 32])

    def test_fused_head_and_loss(self):
        fused_config = IndexConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            norm_head=True,
            use_fused_head_and_loss_fn=True,
            pad_token_id=0,
        )
        model = IndexForCausalLM(fused_config)
        result = model(self.input_ids, labels=self.input_ids, return_dict=True)
        self.assertIsInstance(result.logits, tuple)
        self.assertTrue(paddle.isfinite(result.loss))
        head = NormHead(fused_config)
        fused_output = head(paddle.randn([1, 4, 16]))
        self.assertIsInstance(fused_output, tuple)
        self.assertEqual(len(fused_output), 4)
        self.assertTrue(fused_output[3])
        row_norm = paddle.linalg.norm(fused_output[1], axis=-1)
        self.assertTrue(paddle.allclose(row_norm, paddle.ones_like(row_norm), atol=1e-5))

    def test_fused_head_and_loss_inference_fallback(self):
        for norm_head in [True, False]:
            fused_config = IndexConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                norm_head=norm_head,
                use_fused_head_and_loss_fn=True,
                pad_token_id=0,
                eos_token_id=2,
            )
            model = IndexForCausalLM(fused_config)
            model.eval()
            result = model(self.input_ids, return_dict=True)
            self.assertIsInstance(result.logits, paddle.Tensor)
            self.assertEqual(result.logits.shape, [2, 4, 32])
            generated = model.generate(self.input_ids[:1, :2], max_new_tokens=2, use_cache=True)
            self.assertEqual(generated[0].shape[0], 1)

    def test_tied_embeddings(self):
        tied_config = IndexConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            tie_word_embeddings=True,
        )
        tied_model = IndexForCausalLM(tied_config)
        self.assertIs(tied_model.lm_head.weight, tied_model.model.embed_tokens.weight)
        self.assertEqual(tied_model(self.input_ids, return_dict=True).logits.shape, [2, 4, 32])

        tied_norm_config = IndexConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            tie_word_embeddings=True,
            norm_head=True,
        )
        tied_norm_model = IndexForCausalLM(tied_norm_config)
        self.assertIs(tied_norm_model.lm_head.weight, tied_norm_model.model.embed_tokens.weight)
        logits = tied_norm_model(self.input_ids, return_dict=True).logits
        self.assertEqual(logits.shape, [2, 4, 32])
        self.assertTrue(paddle.isfinite(logits).all())

    def test_padding_and_causal_masks_match(self):
        model = IndexModel(self.config)
        model.eval()
        result_2d = model(self.input_ids, attention_mask=self.mask)[0]
        causal = paddle.tril(paddle.ones([2, 4, 4], dtype="int64")) * self.mask.unsqueeze(1)
        result_4d = model(self.input_ids, attention_mask=causal.unsqueeze(1))[0]
        self.assertTrue(paddle.allclose(result_2d[self.mask.astype("bool")], result_4d[self.mask.astype("bool")]))

    def test_cache_return_dict_false_and_incremental(self):
        model = IndexForCausalLM(self.config)
        model.eval()
        base_outputs = model.model(self.input_ids[:, :3], use_cache=True, return_dict=False)
        self.assertIsNotNone(base_outputs[1])
        full = model(self.input_ids[:, :3], use_cache=True, return_dict=False)
        cached = model(self.input_ids[:, 3:], past_key_values=full[1], use_cache=True, return_dict=False)
        direct = model(self.input_ids, use_cache=False, return_dict=False)
        self.assertTrue(paddle.allclose(cached[0], direct[0][:, -1:], atol=1e-5))
        self.assertIsNotNone(cached[1])

    def test_aoa_lm_head_layout(self):
        base = IndexModel._gen_aoa_config(self.config)["aoa_statements"]
        base_inverse = IndexModel._gen_inv_aoa_config(self.config)["aoa_statements"]
        self.assertIn("model.embed_tokens.weight -> embed_tokens.weight", base)
        self.assertIn("embed_tokens.weight -> model.embed_tokens.weight", base_inverse)
        self.assertNotIn("lm_head.weight", " ".join(base))
        self.assertNotIn("lm_head.weight", " ".join(base_inverse))
        normal = IndexForCausalLM._gen_aoa_config(self.config)["aoa_statements"]
        normal_inverse = IndexForCausalLM._gen_inv_aoa_config(self.config)["aoa_statements"]
        self.assertIn("lm_head.weight -> lm_head.weight", normal)
        self.assertIn("lm_head.weight -> lm_head.weight", normal_inverse)
        self.assertIn(
            "model.layers.$LAYER_ID.self_attn.q_proj.weight^T -> model.layers.$LAYER_ID.self_attn.q_proj.weight",
            normal,
        )
        tied_config = IndexConfig(tie_word_embeddings=True)
        tied = IndexForCausalLM._gen_aoa_config(tied_config)["aoa_statements"]
        tied_inverse = IndexForCausalLM._gen_inv_aoa_config(tied_config)["aoa_statements"]
        self.assertIn("model.embed_tokens.weight -> lm_head.weight", tied)
        self.assertNotIn("lm_head.weight -> lm_head.weight", tied_inverse)
        norm_config = IndexConfig(norm_head=True)
        norm = IndexForCausalLM._gen_aoa_config(norm_config)["aoa_statements"]
        norm_inverse = IndexForCausalLM._gen_inv_aoa_config(norm_config)["aoa_statements"]
        self.assertIn("lm_head.weight -> lm_head.weight", norm)
        self.assertIn("lm_head.weight -> lm_head.weight", norm_inverse)

        pp_config = IndexForCausalLMPipe._gen_aoa_config(self.config)["aoa_statements"]
        pp_inverse = IndexForCausalLMPipe._gen_inv_aoa_config(self.config)["aoa_statements"]
        self.assertEqual(pp_config, normal)
        self.assertEqual(pp_inverse, normal_inverse)

    def test_attn_mask_alias_and_priority(self):
        model = IndexForCausalLM(self.config)
        indices = paddle.zeros([2, 1, 4, 1], dtype="int32")
        with mock.patch.object(model.model, "forward", wraps=model.model.forward) as model_forward:
            model(self.input_ids, attn_mask_start_row_indices=indices)
        self.assertIs(model_forward.call_args.kwargs["attn_mask_startend_row_indices"], indices)

        alias = paddle.ones([2, 1, 4, 1], dtype="int32")
        standard = paddle.zeros([2, 1, 4, 1], dtype="int32")
        with mock.patch.object(model.model, "forward", wraps=model.model.forward) as model_forward:
            model(
                self.input_ids,
                attn_mask_start_row_indices=alias,
                attn_mask_startend_row_indices=standard,
            )
        self.assertIs(model_forward.call_args.kwargs["attn_mask_startend_row_indices"], standard)

        with mock.patch.object(model.model, "forward", wraps=model.model.forward) as model_forward:
            model(self.input_ids, attention_mask=self.mask, attn_mask_startend_row_indices=standard)
        self.assertIsNone(model_forward.call_args.kwargs["attention_mask"])
        self.assertIs(model_forward.call_args.kwargs["attn_mask_startend_row_indices"], standard)

    def test_pp_class_bindings(self):
        from paddleformers.transformers.index.modeling import (
            IndexCriterionLayerPipe,
            IndexDecoderLayer,
            IndexLMHeadPipe,
            IndexRotaryEmbedding,
        )

        self.assertTrue(issubclass(IndexForCausalLMPipe, GeneralModelForCausalLMPipe))
        self.assertIs(IndexForCausalLMPipe.config_class, IndexConfig)
        self.assertIs(IndexForCausalLMPipe._decoder_layer_cls, IndexDecoderLayer)
        self.assertIs(IndexForCausalLMPipe._rotary_emb_cls, IndexRotaryEmbedding)
        self.assertIs(IndexForCausalLMPipe._lmhead_pipe_cls, IndexLMHeadPipe)
        self.assertIs(IndexForCausalLMPipe._criterion_pipe_cls, IndexCriterionLayerPipe)
        self.assertEqual(IndexForCausalLMPipe._tied_weights_keys, ["lm_head.weight"])
        self.assertEqual(IndexForCausalLMPipe.transpose_weight_keys, IndexForCausalLM.transpose_weight_keys)
        self.assertTrue(issubclass(IndexLMHeadPipe, NormHead))
        head_config = IndexConfig(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            norm_head=True,
        )
        head = IndexLMHeadPipe(head_config)
        self.assertIs(head.embedding_weight, head.weight)

    def test_fused_and_plain_loss_and_grad_alignment(self):
        base_config = dict(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            norm_head=True,
            pad_token_id=0,
        )
        plain_model = IndexForCausalLM(IndexConfig(**base_config))
        fused_model = IndexForCausalLM(IndexConfig(**base_config, use_fused_head_and_loss_fn=True))
        fused_model.set_state_dict(plain_model.state_dict())
        labels = paddle.to_tensor([[-100, 4, 5, 2], [1, -100, 0, -100]], dtype="int64")
        plain_result = plain_model(self.input_ids, labels=labels, return_dict=True)
        fused_result = fused_model(self.input_ids, labels=labels, return_dict=True)
        self.assertTrue(paddle.allclose(plain_result.loss, fused_result.loss, atol=1e-7))
        plain_result.loss.backward()
        fused_result.loss.backward()
        plain_params = dict(plain_model.named_parameters())
        fused_params = dict(fused_model.named_parameters())
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ]:
            self.assertIsNotNone(plain_params[name].grad)
            self.assertIsNotNone(fused_params[name].grad)
            self.assertTrue(paddle.allclose(plain_params[name].grad, fused_params[name].grad, atol=1e-7))

    def test_norm_head_eval_cache_tied_and_reload(self):
        config = IndexConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            norm_head=True,
            tie_word_embeddings=True,
        )
        model = IndexForCausalLM(config)
        model.eval()
        embedding_before = model.model.embed_tokens.weight.numpy().copy()
        with paddle.no_grad():
            first_logits = model(self.input_ids, return_dict=True).logits.numpy()
        self.assertTrue((model.model.embed_tokens.weight.numpy() == embedding_before).all())
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        expected_weight = F.normalize(model.lm_head.weight, axis=-1)
        self.assertTrue(paddle.allclose(model.lm_head._norm_weight_cache, expected_weight, atol=1e-6))
        with paddle.no_grad():
            second_logits = model(self.input_ids, return_dict=True).logits.numpy()
        self.assertTrue((first_logits == second_logits).all())

        model.train()
        model(self.input_ids, labels=self.input_ids)
        self.assertTrue(model.lm_head.first_flag)
        model.eval()
        with paddle.no_grad():
            third_logits = model(self.input_ids, return_dict=True).logits.numpy()
        self.assertTrue(paddle.allclose(paddle.to_tensor(first_logits), paddle.to_tensor(third_logits), atol=1e-6))

        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            loaded = IndexForCausalLM.from_pretrained(directory)
            loaded.eval()
            with paddle.no_grad():
                loaded_logits = loaded(self.input_ids, return_dict=True).logits.numpy()
        self.assertTrue(paddle.allclose(paddle.to_tensor(first_logits), paddle.to_tensor(loaded_logits), atol=1e-5))

    def test_missing_untied_lm_head_weight_detected(self):
        model = IndexForCausalLM(self.config)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            for file_name in glob.glob(os.path.join(directory, "*safetensors*")) + glob.glob(
                os.path.join(directory, "saved_signal*")
            ):
                os.remove(file_name)
            state_dict = model.state_dict()
            state_dict.pop("lm_head.weight")
            paddle.save(state_dict, os.path.join(directory, "model_state.pdparams"))
            with mock.patch("paddleformers.transformers.model_utils.logger.warning") as warning:
                loaded = IndexForCausalLM.from_pretrained(directory, load_checkpoint_format="pdparams")
            messages = " ".join(str(call) for call in warning.call_args_list)
            self.assertIn("lm_head.weight", messages)
        self.assertFalse(loaded.config.tie_word_embeddings)

    def test_pp_criterion_pipe_loss_mask(self):
        from paddleformers.nn.criterion.interface import CriterionLayer
        from paddleformers.transformers.index.modeling import IndexCriterionLayerPipe

        criterion = CriterionLayer(self.config)
        pipe = IndexCriterionLayerPipe(self.config)
        logits = paddle.randn([2, 4, 32])
        labels = paddle.to_tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype="int64")
        loss_mask = paddle.to_tensor([[1, 0, 1, 0], [0, 1, 0, 1]], dtype="int64")
        expected, _ = criterion(logits, labels, loss_mask)
        actual = pipe(logits, (labels, loss_mask))
        self.assertTrue(paddle.allclose(expected, actual, atol=1e-6))

    def test_save_load_and_generation(self):
        model = IndexForCausalLM(self.config)
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            loaded = IndexForCausalLM.from_pretrained(directory)
            self.assertTrue(paddle.allclose(model(self.input_ids)[0], loaded(self.input_ids)[0]))
        generated = model.generate(self.input_ids[:1, :2], max_new_tokens=2, use_cache=True)
        self.assertEqual(generated[0].shape[0], 1)
        self.assertGreaterEqual(generated[0].shape[1], 1)
        self.assertLessEqual(generated[0].shape[1], 2)


if __name__ == "__main__":
    unittest.main()
