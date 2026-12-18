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
import json
import math
import os
import re
import tempfile
import unittest
from unittest.mock import patch

import paddle
import paddle.nn.functional as F

from paddleformers.cli.utils.llm_utils import get_lora_target_modules
from paddleformers.transformers.auto.configuration import CONFIG_MAPPING
from paddleformers.transformers.auto.modeling import AutoModel, AutoModelForCausalLM
from paddleformers.transformers.telechat.configuration import TelechatConfig
from paddleformers.transformers.telechat.modeling import (
    TelechatAttention,
    TelechatForCausalLM,
    TelechatModel,
    TelechatRotaryEmbedding,
    apply_rotary_pos_emb,
    rotate_half,
)
from tests.testing_utils import require_package


def _config(**kwargs):
    # Unit tests run on CPU as well; disable the GPU-only fused RMSNorm kernel.
    kwargs.setdefault("fuse_rms_norm", False)
    return TelechatConfig(**kwargs)


def _reference_loss(logits, labels, loss_mask=None, ignored_index=-100):
    token_loss = F.cross_entropy(
        logits.astype("float32").reshape([-1, logits.shape[-1]]),
        labels.reshape([-1]),
        reduction="none",
        ignore_index=ignored_index,
    )
    if loss_mask is None:
        valid = labels.reshape([-1]) != ignored_index
        loss_mask = valid.astype("float32")
    else:
        loss_mask = loss_mask.reshape([-1]).astype("float32")
    return (token_loss * loss_mask).sum() / loss_mask.sum()


class TelechatConfigTest(unittest.TestCase):
    def test_defaults(self):
        config = _config()
        self.assertEqual(config.n_layer, 16)
        self.assertEqual(config.n_head, 32)
        self.assertEqual(config.num_key_value_heads, 32)
        self.assertEqual(config.ffn_hidden_size, 5460)
        self.assertEqual(config.base_seqlen, 4096)
        self.assertEqual(config.training_seqlen, 8192)
        self.assertFalse(config.use_cache)
        self.assertFalse(config.embed_layernorm)

    def test_standard_attribute_aliases(self):
        config = _config()
        self.assertEqual(config.num_hidden_layers, 16)
        self.assertEqual(config.num_attention_heads, 32)
        self.assertEqual(config.intermediate_size, 5460)
        self.assertEqual(config.rms_norm_eps, 1e-5)

        alias_config = _config(
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            rms_norm_eps=1e-6,
        )
        self.assertEqual(alias_config.n_layer, 2)
        self.assertEqual(alias_config.n_head, 4)
        self.assertEqual(alias_config.ffn_hidden_size, 128)
        self.assertEqual(alias_config.layer_norm_epsilon, 1e-6)
        self.assertEqual(alias_config.num_key_value_heads, 4)

    def test_num_key_value_heads_default_and_serialization(self):
        self.assertEqual(_config(n_head=8).num_key_value_heads, 8)
        config = _config(n_head=8, num_key_value_heads=2)
        self.assertEqual(config.num_key_value_heads, 2)
        restored = _config(**config.to_dict())
        self.assertEqual(restored.num_key_value_heads, 2)
        self.assertEqual(restored.n_head, 8)
        self.assertEqual(restored.intermediate_size, config.intermediate_size)


class TelechatModelTest(unittest.TestCase):
    def setUp(self):
        paddle.seed(42)
        self.config = _config(vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=2, n_head=4)
        self.input_ids = paddle.randint(0, 64, shape=[2, 5], dtype="int64")

    def test_rotary_embedding_preserves_input_dtype(self):
        config = _config(
            vocab_size=64,
            hidden_size=64,
            ffn_hidden_size=128,
            n_layer=2,
            n_head=4,
            base_seqlen=8,
            training_seqlen=8,
        )
        rotary_emb = TelechatRotaryEmbedding(config)
        for dtype in ("float32", "float16"):
            x = paddle.randn([2, 5, config.hidden_size], dtype=dtype)
            position_ids = paddle.arange(5, dtype="int64").unsqueeze(0).expand([2, 5])
            cos, sin = rotary_emb(x, position_ids)
            self.assertEqual(cos.dtype, x.dtype)
            self.assertEqual(sin.dtype, x.dtype)

    def test_apply_rotary_pos_emb_preserves_dtype(self):
        for dtype in ("float32", "float16", "bfloat16"):
            q = paddle.randn([1, 4, 3, 8], dtype=dtype)
            k = paddle.randn([1, 2, 3, 8], dtype=dtype)
            cos = paddle.randn([1, 3, 8], dtype="float32")
            sin = paddle.randn([1, 3, 8], dtype="float32")

            q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin)

            self.assertEqual(q_embed.dtype, q.dtype)
            self.assertEqual(k_embed.dtype, k.dtype)
            self.assertEqual(list(q_embed.shape), list(q.shape))
            self.assertEqual(list(k_embed.shape), list(k.shape))

            cos_ = cos.unsqueeze(1)
            sin_ = sin.unsqueeze(1)
            expected_q = ((q.astype("float32") * cos_) + (rotate_half(q.astype("float32")) * sin_)).astype(dtype)
            expected_k = ((k.astype("float32") * cos_) + (rotate_half(k.astype("float32")) * sin_)).astype(dtype)
            self.assertTrue(bool(paddle.allclose(q_embed.astype("float32"), expected_q.astype("float32"), atol=0.0)))
            self.assertTrue(bool(paddle.allclose(k_embed.astype("float32"), expected_k.astype("float32"), atol=0.0)))

    def test_rotary_embedding_matches_base_formula_within_training_seqlen(self):
        config = _config(
            vocab_size=64,
            hidden_size=64,
            ffn_hidden_size=128,
            n_layer=2,
            n_head=4,
            base_seqlen=8,
            training_seqlen=8,
        )
        rotary_emb = TelechatRotaryEmbedding(config)
        x = paddle.zeros([1])
        position_ids = paddle.arange(8, dtype="int64").unsqueeze(0)
        cos, sin = rotary_emb(x, position_ids)
        inv_freq = 1.0 / (10000.0 ** (paddle.arange(0, 16, 2, dtype="float32") / 16))
        freqs = position_ids.astype("float32").unsqueeze(-1) * inv_freq.reshape([1, 1, -1])
        emb = paddle.concat((freqs, freqs), axis=-1)
        self.assertTrue(bool(paddle.allclose(cos, emb.cos(), atol=1e-6)))
        self.assertTrue(bool(paddle.allclose(sin, emb.sin(), atol=1e-6)))

    def test_rotary_embedding_applies_ntk_scaling_beyond_training_seqlen(self):
        config = _config(
            vocab_size=64,
            hidden_size=64,
            ffn_hidden_size=128,
            n_layer=2,
            n_head=4,
            training_seqlen=8,
            base_seqlen=8,
        )
        rotary_emb = TelechatRotaryEmbedding(config)
        x = paddle.zeros([1])
        position_ids = paddle.arange(16, dtype="int64").unsqueeze(0)
        cos, sin = rotary_emb(x, position_ids)

        head_dim = config.hidden_size // config.n_head
        ntk_alpha = 2 ** math.ceil(math.log(16 / config.base_seqlen, 2) + 1) - 1
        mscale = 0.1 * math.log(16 / config.training_seqlen) + 1.0
        base = 10000.0 * ntk_alpha ** (head_dim / (head_dim - 2))
        inv_freq = 1.0 / (base ** (paddle.arange(0, head_dim, 2, dtype="float32") / head_dim))
        freqs = position_ids.astype("float32").unsqueeze(-1) * inv_freq.reshape([1, 1, -1])
        emb = paddle.concat((freqs, freqs), axis=-1)
        self.assertGreater(ntk_alpha, 1)
        self.assertTrue(bool(paddle.allclose(cos, mscale * emb.cos(), atol=1e-6)))
        self.assertTrue(bool(paddle.allclose(sin, mscale * emb.sin(), atol=1e-6)))

    def test_rotary_embedding_uses_explicit_total_sequence_length(self):
        config = _config(
            vocab_size=64,
            hidden_size=64,
            ffn_hidden_size=128,
            n_layer=2,
            n_head=4,
            training_seqlen=8,
            base_seqlen=8,
        )
        rotary_emb = TelechatRotaryEmbedding(config)
        x = paddle.zeros([1])
        position_ids = paddle.arange(4, 8, dtype="int64").unsqueeze(0)
        short_cos, _ = rotary_emb(x, position_ids, seq_len=4)
        long_cos, _ = rotary_emb(x, position_ids, seq_len=16)
        self.assertFalse(bool(paddle.allclose(short_cos, long_cos)))

    def test_attention_returns_output_and_weights(self):
        config = _config(**self.config.to_dict())
        config._attn_implementation = "eager"
        attention = TelechatAttention(config, layer_idx=0)
        hidden_states = paddle.randn([2, 5, self.config.hidden_size])
        position_ids = paddle.arange(5, dtype="int64").unsqueeze(0).expand([2, 5])
        position_embeddings = TelechatRotaryEmbedding(config)(hidden_states, position_ids)
        output, weights = attention(hidden_states, position_embeddings=position_embeddings)
        self.assertEqual(list(output.shape), [2, 5, self.config.hidden_size])
        self.assertEqual(list(weights.shape), [2, self.config.n_head, 5, 5])

    def test_gqa_head_configurations_and_cache_layout(self):
        for n_head, num_key_value_heads in ((4, 4), (4, 2), (4, 1), (64, 8)):
            with self.subTest(n_head=n_head, num_key_value_heads=num_key_value_heads):
                head_dim = 8
                config = _config(
                    vocab_size=64,
                    hidden_size=n_head * head_dim,
                    ffn_hidden_size=n_head * head_dim * 2,
                    n_layer=1,
                    n_head=n_head,
                    num_key_value_heads=num_key_value_heads,
                    _attn_implementation="eager",
                )
                model = TelechatForCausalLM(config)
                model.eval()
                input_ids = paddle.randint(0, 64, shape=[2, 5], dtype="int64")
                outputs = model(input_ids, use_cache=True, return_dict=True)
                cache = outputs.past_key_values.layers[0]
                self.assertEqual(list(cache.keys.shape), [2, num_key_value_heads, 5, head_dim])
                self.assertEqual(list(cache.values.shape), [2, num_key_value_heads, 5, head_dim])
                self.assertEqual(
                    model.model.layers[0].self_attention.num_key_value_groups, n_head // num_key_value_heads
                )

    def test_gqa_sdpa_matches_eager(self):
        for n_head, num_key_value_heads in ((4, 2), (4, 1)):
            with self.subTest(n_head=n_head, num_key_value_heads=num_key_value_heads):
                logits = {}
                for backend in ("sdpa", "eager"):
                    config = _config(
                        vocab_size=64,
                        hidden_size=64,
                        ffn_hidden_size=128,
                        n_layer=2,
                        n_head=n_head,
                        num_key_value_heads=num_key_value_heads,
                        _attn_implementation=backend,
                    )
                    paddle.seed(42)
                    model = TelechatForCausalLM(config)
                    model.eval()
                    logits[backend] = model(self.input_ids, return_dict=True).logits
                self.assertTrue(bool(paddle.allclose(logits["sdpa"], logits["eager"], atol=1e-5)))

    def test_invalid_head_configurations_raise(self):
        with self.assertRaises(ValueError):
            TelechatAttention(_config(hidden_size=64, n_head=4, num_key_value_heads=3), layer_idx=0)
        with self.assertRaises(ValueError):
            TelechatAttention(_config(hidden_size=65, n_head=4), layer_idx=0)
        with self.assertRaises(ValueError):
            TelechatAttention(_config(hidden_size=64, n_head=4, tensor_model_parallel_size=3), layer_idx=0)
        with self.assertRaises(ValueError):
            TelechatAttention(
                _config(hidden_size=64, n_head=4, num_key_value_heads=1, tensor_model_parallel_size=2),
                layer_idx=0,
            )

    def test_attention_mask_2d_3d_4d_equivalence(self):
        model = TelechatModel(self.config)
        model.eval()
        attention_mask = paddle.to_tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype="int64")
        result_2d = model(self.input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state

        causal_mask = paddle.tril(paddle.ones([2, 5, 5], dtype="bool"))
        attn_mask_3d = causal_mask & attention_mask.astype("bool").unsqueeze(-1)
        result_3d = model(self.input_ids, attention_mask=attn_mask_3d, return_dict=True).last_hidden_state
        result_4d = model(self.input_ids, attention_mask=attn_mask_3d.unsqueeze(1), return_dict=True).last_hidden_state

        valid = attention_mask.astype("bool")
        self.assertTrue(bool(paddle.allclose(result_2d[valid], result_3d[valid], atol=1e-5)))
        self.assertTrue(bool(paddle.allclose(result_2d[valid], result_4d[valid], atol=1e-5)))

        all_ones = paddle.ones_like(attention_mask)
        result_ones = model(self.input_ids, attention_mask=all_ones, return_dict=True).last_hidden_state
        result_none = model(self.input_ids, return_dict=True).last_hidden_state
        self.assertTrue(bool(paddle.allclose(result_ones, result_none, atol=1e-5)))

    def test_embedding_layernorm(self):
        config = _config(**self.config.to_dict())
        config.embed_layernorm = True
        model = TelechatModel(config)
        model.eval()
        self.assertIsNotNone(model.embed_tokens.embed_layernorm)
        self.assertIn("embed_tokens.embed_layernorm.weight", model.state_dict())

        embeddings = model.embed_tokens.word_embeddings(self.input_ids)
        expected = model.embed_tokens.embed_layernorm(embeddings)
        self.assertTrue(bool(paddle.allclose(model.embed_tokens(self.input_ids), expected, atol=1e-6)))

        without_norm = TelechatModel(self.config)
        self.assertIsNone(without_norm.embed_tokens.embed_layernorm)
        self.assertNotIn("embed_tokens.embed_layernorm.weight", without_norm.state_dict())

    def test_hidden_dropout_applied_in_training_mode(self):
        config = _config(vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=2, n_head=4, hidden_dropout=0.5)
        model = TelechatForCausalLM(config)
        model.train()
        first = model(self.input_ids, return_dict=True).logits
        second = model(self.input_ids, return_dict=True).logits
        self.assertFalse(bool(paddle.allclose(first, second)))

        model.eval()
        eval_first = model(self.input_ids, return_dict=True).logits
        eval_second = model(self.input_ids, return_dict=True).logits
        self.assertTrue(bool(paddle.allclose(eval_first, eval_second)))

    def test_apply_residual_connection_post_layernorm_changes_forward(self):
        model_default = TelechatForCausalLM(self.config)
        model_default.eval()
        paddle.seed(42)
        model_post = TelechatForCausalLM(
            _config(
                vocab_size=64,
                hidden_size=64,
                ffn_hidden_size=128,
                n_layer=2,
                n_head=4,
                apply_residual_connection_post_layernorm=True,
            )
        )
        model_post.eval()
        output_default = model_default(self.input_ids, return_dict=True).logits
        output_post = model_post(self.input_ids, return_dict=True).logits
        self.assertFalse(bool(paddle.allclose(output_default, output_post)))

    def test_attention_backend_routing(self):
        outputs = {}
        for backend in ("sdpa", "eager"):
            config = _config(**self.config.to_dict())
            config._attn_implementation = backend
            paddle.seed(42)
            model = TelechatForCausalLM(config)
            model.eval()
            outputs[backend] = model(self.input_ids, return_dict=True).logits
        self.assertTrue(bool(paddle.allclose(outputs["sdpa"], outputs["eager"], atol=1e-5)))

    def test_attention_uses_local_heads_for_tensor_parallel_config(self):
        config = _config(
            vocab_size=64,
            hidden_size=64,
            ffn_hidden_size=128,
            n_layer=2,
            n_head=4,
            num_key_value_heads=2,
            tensor_model_parallel_size=2,
        )

        def create_linear(in_features, out_features, **kwargs):
            if kwargs["tp_plan"] == "colwise":
                out_features //= config.tensor_model_parallel_size
            else:
                in_features //= config.tensor_model_parallel_size
            return paddle.nn.Linear(in_features, out_features, bias_attr=kwargs["has_bias"])

        with patch("paddleformers.transformers.telechat.modeling.GeneralLinear.create", side_effect=create_linear):
            attention = TelechatAttention(config, layer_idx=0)
        hidden_states = paddle.randn([2, 5, config.hidden_size])
        position_ids = paddle.arange(5, dtype="int64").unsqueeze(0).tile([2, 1])
        position_embeddings = TelechatRotaryEmbedding(config)(hidden_states, position_ids)
        output, _ = attention(hidden_states, position_embeddings=position_embeddings)

        self.assertEqual(attention.num_heads, 2)
        self.assertEqual(attention.num_key_value_heads, 1)
        self.assertEqual(list(output.shape), [2, 5, 64])

    def test_lm_head_vocab_parallel_sharding(self):
        from paddleformers.nn.lm_head import LMHead as GeneralLMHead

        config = _config(
            vocab_size=96, hidden_size=64, ffn_hidden_size=128, n_layer=2, n_head=4, tensor_model_parallel_size=2
        )
        jitted_head = GeneralLMHead(config)
        self.assertTrue(jitted_head.vocab_parallel)
        self.assertEqual(list(jitted_head.weight.shape), [48, 64])

        config.vocab_size = 97
        with self.assertRaises(ValueError):
            GeneralLMHead(config)

    def test_forward_shape_and_auto_config(self):
        self.assertIs(CONFIG_MAPPING["telechat"], TelechatConfig)
        model = TelechatModel(self.config)
        result = model(self.input_ids, return_dict=True)
        self.assertEqual(list(result.last_hidden_state.shape), [2, 5, 64])

    def test_loss_matches_reference(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        labels = self.input_ids.clone()
        loss_mask = paddle.to_tensor([[1, 1, 0, 1, 1], [1, 1, 1, 1, 1]], dtype="float32")
        output = model(self.input_ids, labels=labels, loss_mask=loss_mask, return_dict=True)
        expected = _reference_loss(output.logits, labels, loss_mask=loss_mask)
        self.assertTrue(bool(paddle.allclose(output.loss, expected, atol=1e-5)))

    def test_loss_variants_match_reference(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        labels = self.input_ids.clone()
        labels[:, 2] = -100
        labels[:, 4] = -100
        reference_loss = model(self.input_ids, labels=labels, return_dict=True).loss

        variants = {
            "filtered": _config(**self.config.to_dict()),
            "subbatch": _config(**self.config.to_dict()),
            "fused_head": _config(**self.config.to_dict()),
        }
        variants["filtered"].use_filtered_label_loss = True
        variants["filtered"].use_fused_head_and_loss_fn = True
        variants["subbatch"].loss_subbatch_sequence_length = 2
        variants["fused_head"].use_fused_head_and_loss_fn = True

        for name, config in variants.items():
            with self.subTest(variant=name):
                variant_model = TelechatForCausalLM(config)
                variant_model.set_state_dict(model.state_dict())
                variant_model.eval()
                loss = variant_model(self.input_ids, labels=labels, return_dict=True).loss
                self.assertTrue(bool(paddle.allclose(loss, reference_loss, atol=1e-5)))

    def test_aoa_config_covers_all_checkpoint_weights(self):
        forward = TelechatForCausalLM._gen_aoa_config(self.config)["aoa_statements"]
        inverse = TelechatForCausalLM._gen_inv_aoa_config(self.config)["aoa_statements"]
        for statements in (forward, inverse):
            joined = "\n".join(statements)
            for key in (
                "word_embeddings.weight",
                "self_attention.query.weight",
                "self_attention.key_value.weight",
                "self_attention.dense.weight",
                "self_attention.dense.bias",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
                "mlp.down_proj.bias",
                "ln_f.weight",
                "lm_head.weight",
            ):
                self.assertIn(key, joined)
            self.assertNotIn("word_embeddings_layernorm", joined)

        config = _config(**self.config.to_dict())
        config.embed_layernorm = True
        config.tie_word_embeddings = True
        forward = TelechatForCausalLM._gen_aoa_config(config)["aoa_statements"]
        self.assertIn("transformer.word_embeddings_layernorm.weight", "\n".join(forward))
        self.assertIn("transformer.word_embeddings.weight -> lm_head.weight", forward)
        inverse = TelechatForCausalLM._gen_inv_aoa_config(config)["aoa_statements"]
        self.assertIn("transformer.word_embeddings_layernorm.weight", "\n".join(inverse))
        self.assertNotIn("lm_head.weight^T -> lm_head.weight", inverse)

    def test_auto_model_routing(self):
        self.assertIsInstance(AutoModel.from_config(self.config), TelechatModel)
        causal_lm_config = _config(**self.config.to_dict())
        causal_lm_config.architectures = ["TelechatForCausalLM"]
        causal_lm_config.dtype = "float32"
        self.assertIsInstance(AutoModelForCausalLM.from_config(causal_lm_config), TelechatForCausalLM)

    def test_pipe_class_registration(self):
        import paddleformers.transformers as transformers_module
        from paddleformers.transformers.telechat.modeling import (
            TelechatDecoderLayer,
            TelechatEmbedding,
            TelechatForCausalLMPipe,
        )

        self.assertIs(TelechatForCausalLMPipe._decoder_layer_cls, TelechatDecoderLayer)
        self.assertIs(TelechatForCausalLMPipe._embed_cls, TelechatEmbedding)
        self.assertIs(TelechatForCausalLMPipe.config_class, TelechatConfig)
        self.assertNotIn("_tied_weights_keys", TelechatForCausalLMPipe.__dict__)
        self.assertTrue(hasattr(transformers_module, "TelechatForCausalLMPipe"))

    def test_lora_target_modules(self):
        self.assertEqual(
            get_lora_target_modules(TelechatForCausalLM(self.config)),
            [
                ".*query.*",
                ".*key_value.*",
                ".*dense.*",
                ".*gate_proj.*",
                ".*up_proj.*",
                ".*down_proj.*",
            ],
        )

    def test_tied_word_embeddings_forward(self):
        config = _config(
            vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=2, n_head=4, tie_word_embeddings=True
        )
        model = TelechatForCausalLM(config)
        model.eval()
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.word_embeddings.weight)
        output = model(self.input_ids, labels=self.input_ids, return_dict=True)
        self.assertEqual(list(output.logits.shape), [2, 5, 64])
        self.assertTrue(bool(paddle.isfinite(output.loss)))

    def test_cached_decode_matches_full_forward(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        prompt = self.input_ids[:, :3]
        next_token = self.input_ids[:, 3:4]
        cached = model(prompt, use_cache=True, return_dict=True)
        decode = model(next_token, past_key_values=cached.past_key_values, use_cache=True, return_dict=True)
        full = model(paddle.concat([prompt, next_token], axis=-1), use_cache=False, return_dict=True)
        self.assertTrue(bool(paddle.allclose(decode.logits[:, -1], full.logits[:, -1], atol=1e-5)))

    def test_state_dict_has_no_duplicate_projection_keys(self):
        model = TelechatForCausalLM(self.config)
        state_keys = list(model.state_dict().keys())
        self.assertEqual(len(state_keys), len(set(state_keys)))
        for layer_idx in range(self.config.n_layer):
            prefix = f"model.layers.{layer_idx}.mlp"
            down_keys = [key for key in state_keys if key.startswith(f"{prefix}.down_proj")]
            self.assertEqual(sorted(down_keys), [f"{prefix}.down_proj.bias", f"{prefix}.down_proj.weight"])

    def test_embedding_type_and_weight_access(self):
        model = TelechatForCausalLM(self.config)
        embedding = model.model.embed_tokens.word_embeddings
        self.assertIsInstance(embedding, paddle.nn.Embedding)
        self.assertIs(model.model.embed_tokens.weight, embedding.weight)
        self.assertIs(model.get_input_embeddings(), embedding)

    def test_resize_token_embeddings(self):
        config = _config(
            vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=2, n_head=4, tie_word_embeddings=True
        )
        model = TelechatForCausalLM(config)
        model.eval()
        new_embeddings = model.resize_token_embeddings(72)
        self.assertEqual(config.vocab_size, 72)
        self.assertEqual(list(new_embeddings.weight.shape), [72, 64])
        self.assertIs(model.get_input_embeddings(), new_embeddings)
        self.assertIs(model.lm_head.weight, new_embeddings.weight)
        output = model(self.input_ids, return_dict=True)
        self.assertEqual(list(output.logits.shape), [2, 5, 72])

    def test_aoa_statements_match_state_dict(self):
        model = TelechatForCausalLM(self.config)
        state_keys = set(model.state_dict().keys())

        def expand(statements, source_side):
            names = set()
            for statement in statements:
                name = statement.split(" -> ")[source_side].split(",")[0].strip()
                name = name.replace("^T", "").strip()
                if "$LAYER_ID" in name:
                    for layer_idx in range(self.config.n_layer):
                        names.add(name.replace("$LAYER_ID", str(layer_idx)))
                else:
                    names.add(name)
            return names

        forward = TelechatForCausalLM._gen_aoa_config(self.config)["aoa_statements"]
        inverse = TelechatForCausalLM._gen_inv_aoa_config(self.config)["aoa_statements"]
        self.assertTrue(expand(forward, 1).issubset(state_keys))
        self.assertTrue(expand(inverse, 0).issubset(state_keys))

    def test_lora_target_modules_match_expected_parameters(self):
        model = TelechatForCausalLM(self.config)
        patterns = get_lora_target_modules(model)
        self.assertEqual(len(patterns), 6)
        matched = [key for key in model.state_dict() if any(re.fullmatch(pattern, key) for pattern in patterns)]
        self.assertTrue(matched)
        for key in matched:
            self.assertRegex(key, r"self_attention\.(query|key_value|dense)|mlp\.(gate_proj|up_proj|down_proj)")
        self.assertFalse(any("embed_tokens" in key or "lm_head" in key for key in matched))

    def test_decoder_layer_returns_tensor(self):
        from paddleformers.transformers.telechat.modeling import TelechatDecoderLayer

        layer = TelechatDecoderLayer(self.config, layer_idx=0)
        layer.eval()
        hidden_states = paddle.randn([2, 5, self.config.hidden_size])
        position_ids = paddle.arange(5, dtype="int64").unsqueeze(0).expand([2, 5])
        position_embeddings = TelechatRotaryEmbedding(self.config)(hidden_states, position_ids)
        output = layer(
            hidden_states,
            position_embeddings=position_embeddings,
        )
        self.assertIsInstance(output, paddle.Tensor)
        self.assertEqual(list(output.shape), [2, 5, self.config.hidden_size])

    def test_attention_scaling_is_standard(self):
        attention = TelechatAttention(self.config, layer_idx=0)
        head_dim = self.config.hidden_size // self.config.n_head
        self.assertAlmostEqual(attention.scaling, head_dim**-0.5, places=8)

    def test_config_save_load_roundtrip(self):
        config = _config(
            vocab_size=64,
            hidden_size=64,
            ffn_hidden_size=128,
            n_layer=2,
            n_head=4,
            num_key_value_heads=2,
            base_seqlen=4096,
            use_cache=False,
        )
        with tempfile.TemporaryDirectory() as tmpdirname:
            config.save_pretrained(tmpdirname)
            restored = TelechatConfig.from_pretrained(tmpdirname)
        self.assertEqual(restored.n_layer, 2)
        self.assertEqual(restored.n_head, 4)
        self.assertEqual(restored.num_key_value_heads, 2)
        self.assertEqual(restored.ffn_hidden_size, 128)
        self.assertEqual(restored.intermediate_size, 128)
        self.assertEqual(restored.layer_norm_epsilon, 1e-5)
        self.assertEqual(restored.rms_norm_eps, 1e-5)
        self.assertFalse(restored.use_cache)
        self.assertEqual(restored.base_seqlen, 4096)

    def test_auto_model_for_causal_lm_pipe_mapping(self):
        from paddleformers.transformers.auto.modeling import get_name_mapping

        name_mapping = get_name_mapping("ForCausalLMPipe")
        self.assertEqual(name_mapping["TelechatForCausalLMPipe"], "telechat")

    def test_tensor_parallel_split_merge_roundtrip(self):
        import numpy as np

        from paddleformers.transformers.conversion_utils import split_or_merge_func
        from paddleformers.transformers.telechat.modeling import TelechatPretrainedModel

        config = _config(
            vocab_size=64,
            hidden_size=64,
            ffn_hidden_size=128,
            n_layer=1,
            n_head=4,
            num_key_value_heads=2,
            tensor_model_parallel_size=2,
        )
        actions = TelechatPretrainedModel._get_tensor_parallel_mappings(config, is_split=True)
        split_fn = split_or_merge_func(True, tensor_model_parallel_size=2, tensor_parallel_rank=None)
        merge_fn = split_or_merge_func(False, tensor_model_parallel_size=2, tensor_parallel_rank=None)
        shapes = {
            "embed_tokens.word_embeddings.weight": (64, 64),
            "layers.0.self_attention.query.weight": (64, 64),
            "layers.0.self_attention.key_value.weight": (64, 64),
            "layers.0.self_attention.dense.weight": (64, 64),
            "layers.0.mlp.gate_proj.weight": (64, 128),
            "layers.0.mlp.up_proj.weight": (64, 128),
            "layers.0.mlp.down_proj.weight": (128, 64),
            "lm_head.weight": (64, 64),
        }
        rng = np.random.RandomState(0)
        for key, shape in shapes.items():
            self.assertIn(key, actions)
            is_column = actions[key].keywords["is_column"]
            full = rng.randn(*shape).astype("float32")
            shards = split_fn(full, is_column=is_column)
            self.assertEqual(len(shards), 2)
            merged = merge_fn(shards, is_column=is_column)
            np.testing.assert_allclose(merged, full, atol=0.0)

        kv = rng.randn(64, 64).astype("float32")
        kv_shards = split_fn(kv, is_column=True)
        head_dim = config.hidden_size // config.n_head
        np.testing.assert_allclose(kv_shards[0], kv[:, : 2 * head_dim])
        np.testing.assert_allclose(kv_shards[1], kv[:, 2 * head_dim :])

    def test_embedding_pipe_uses_telechat_embedding_and_rotary(self):
        from paddleformers.nn.pp_model import EmbeddingPipe
        from paddleformers.transformers.telechat.modeling import TelechatEmbedding

        config = _config(vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=1, n_head=4, embed_layernorm=True)
        pipe = EmbeddingPipe(config, embed_cls=TelechatEmbedding, rotary_emb_cls=TelechatRotaryEmbedding)
        pipe.eval()
        outputs = pipe((self.input_ids,))
        self.assertIsInstance(pipe.embed_tokens, TelechatEmbedding)
        self.assertEqual(list(outputs[0].shape), [2, 5, 64])
        standalone = TelechatEmbedding(config)
        standalone.set_state_dict(pipe.embed_tokens.state_dict())
        standalone.eval()
        self.assertTrue(bool(paddle.allclose(outputs[0], standalone(self.input_ids), atol=1e-6)))

    def test_recompute_matches_plain_loss_and_gradient(self):
        model = TelechatForCausalLM(self.config)
        model.train()
        labels = self.input_ids.clone()
        loss_plain = model(self.input_ids, labels=labels, return_dict=True).loss
        loss_plain.backward()
        grad_plain = model.model.layers[0].self_attention.query.weight.grad.clone()
        model.clear_gradients()

        recompute_config = _config(**self.config.to_dict())
        recompute_config.recompute_granularity = "full"
        recompute_config.recompute_method = "uniform"
        recompute_config.recompute_num_layers = 1
        recompute_model = TelechatForCausalLM(recompute_config)
        recompute_model.set_state_dict(model.state_dict())
        recompute_model.train()
        loss_recompute = recompute_model(self.input_ids, labels=labels, return_dict=True).loss
        loss_recompute.backward()
        grad_recompute = recompute_model.model.layers[0].self_attention.query.weight.grad

        self.assertTrue(bool(paddle.allclose(loss_plain, loss_recompute, atol=1e-6)))
        self.assertTrue(bool(paddle.allclose(grad_plain, grad_recompute, atol=1e-6)))

    def test_decoder_layer_exposes_config_for_pipeline(self):
        from paddleformers.transformers.telechat.modeling import TelechatDecoderLayer

        layer = TelechatDecoderLayer(self.config, layer_idx=0)
        self.assertIs(layer.config, self.config)
        self.assertEqual(layer.layer_idx, 0)

    def test_pp_seg_method_uses_framework_default(self):
        config = _config(vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=2, n_head=4)
        self.assertFalse(hasattr(config, "pp_seg_method"))

    def test_for_causal_lm_defaults_to_no_cache_during_training(self):
        config = _config(vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=1, n_head=4, use_cache=True)
        model = TelechatForCausalLM(config)
        model.train()
        output = model(self.input_ids, return_dict=True)
        self.assertIsNone(output.past_key_values)

        cached = model(self.input_ids, use_cache=True, return_dict=True)
        self.assertIsNotNone(cached.past_key_values)

    def test_apply_rope_fusion_is_rejected(self):
        config = _config(
            vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=1, n_head=4, apply_rope_fusion=True
        )
        with self.assertRaises(ValueError):
            TelechatForCausalLM(config)

    def test_pipeline_parameter_prefix_matches_model_prefix(self):
        model = TelechatForCausalLM(self.config)
        for key in model.state_dict():
            if key == "lm_head.weight":
                continue
            self.assertTrue(key.startswith("model."), key)
        forward = TelechatForCausalLM._gen_aoa_config(self.config)["aoa_statements"]
        targets = [statement.split(" -> ")[1] for statement in forward]
        for target in targets:
            if target.startswith("lm_head."):
                continue
            self.assertTrue(target.startswith("model."), target)

    def test_generation_inherits_public_prepare_inputs(self):
        self.assertNotIn("prepare_inputs_for_generation", TelechatForCausalLM.__dict__)

    def test_empty_cache_matches_no_cache(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        from paddleformers.transformers.cache_utils import DynamicCache

        empty_cache = DynamicCache(config=self.config)
        with_cache = model(self.input_ids, past_key_values=empty_cache, use_cache=True, return_dict=True).logits
        without_cache = model(self.input_ids, use_cache=False, return_dict=True).logits
        self.assertTrue(bool(paddle.allclose(with_cache, without_cache, atol=1e-5)))

    def test_left_padded_generation_matches_single_samples(self):
        config = _config(
            vocab_size=64, hidden_size=64, ffn_hidden_size=128, n_layer=2, n_head=4, pad_token_id=3, eos_token_id=63
        )
        model = TelechatForCausalLM(config)
        model.eval()
        sample0 = paddle.to_tensor([[1, 10, 20, 30]], dtype="int64")
        sample1 = paddle.to_tensor([[1, 40]], dtype="int64")
        left_padded = paddle.to_tensor([[3, 3, 1, 10, 20, 30], [3, 3, 3, 3, 1, 40]], dtype="int64")
        attention_mask = paddle.to_tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1]], dtype="int64")

        expected0 = model.generate(sample0, max_new_tokens=3, decode_strategy="greedy_search", use_cache=True)
        expected1 = model.generate(sample1, max_new_tokens=3, decode_strategy="greedy_search", use_cache=True)
        batched = model.generate(
            left_padded,
            attention_mask=attention_mask,
            max_new_tokens=3,
            decode_strategy="greedy_search",
            use_cache=True,
        )
        expected0 = expected0[0] if isinstance(expected0, tuple) else expected0
        expected1 = expected1[0] if isinstance(expected1, tuple) else expected1
        batched = batched[0] if isinstance(batched, tuple) else batched
        self.assertTrue(bool(paddle.equal_all(batched[0:1], expected0)))
        self.assertTrue(bool(paddle.equal_all(batched[1:2], expected1)))

    def test_explicit_position_ids_generation_matches_default(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        prompt = self.input_ids[:, :3]
        default = model.generate(prompt, max_new_tokens=2, decode_strategy="greedy_search", use_cache=True)
        explicit = model.generate(
            prompt,
            position_ids=paddle.arange(3, dtype="int64").unsqueeze(0).expand([2, 3]),
            max_new_tokens=2,
            decode_strategy="greedy_search",
            use_cache=True,
        )
        default = default[0] if isinstance(default, tuple) else default
        explicit = explicit[0] if isinstance(explicit, tuple) else explicit
        self.assertTrue(bool(paddle.equal_all(default, explicit)))

    def test_inputs_embeds_forward_matches_input_ids(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        prompt = self.input_ids[:, :3]
        embeds = model.get_input_embeddings()(prompt)
        out_ids = model(prompt, use_cache=False, return_dict=True).logits
        out_embeds = model(inputs_embeds=embeds, use_cache=False, return_dict=True).logits
        self.assertTrue(bool(paddle.allclose(out_ids, out_embeds, atol=1e-6)))

    def test_public_prepare_inputs_for_generation(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        prompt = self.input_ids[:, :3]
        attention_mask = paddle.ones_like(prompt, dtype="int64")

        prefill = model(prompt, use_cache=True, return_dict=True)
        next_token = paddle.to_tensor([[5], [6]], dtype="int64")
        full_ids = paddle.concat([prompt, next_token], axis=1)
        full_mask = paddle.concat([attention_mask, paddle.ones([2, 1], dtype="int64")], axis=1)

        model_inputs = model.prepare_inputs_for_generation(
            full_ids,
            past_key_values=prefill.past_key_values,
            attention_mask=full_mask,
            use_cache=True,
        )
        self.assertEqual(list(model_inputs["input_ids"].shape), [2, 1])
        self.assertEqual(model_inputs["use_cache"], True)
        self.assertEqual(list(model_inputs["position_ids"].shape), [2, 1])
        self.assertTrue(bool(paddle.equal_all(model_inputs["position_ids"], paddle.full([2, 1], 3, dtype="int64"))))

        empty_cache_inputs = model.prepare_inputs_for_generation(prompt, attention_mask=attention_mask, use_cache=True)
        self.assertEqual(list(empty_cache_inputs["input_ids"].shape), [2, 3])
        expected_position_ids = attention_mask.long().cumsum(-1) - 1
        self.assertTrue(bool(paddle.equal_all(empty_cache_inputs["position_ids"], expected_position_ids)))

    def test_init_weights_reuses_public_pretrained_initialization(self):
        from paddleformers.transformers.model_utils import PretrainedModel
        from paddleformers.transformers.telechat.modeling import TelechatPretrainedModel

        self.assertIs(TelechatPretrainedModel._init_weights, PretrainedModel._init_weights)
        model = TelechatForCausalLM(self.config)
        for name, param in model.named_parameters():
            self.assertTrue(bool(paddle.all(paddle.isfinite(param))), name)

    def test_generate(self):
        model = TelechatForCausalLM(self.config)
        model.eval()
        for kwargs in (
            {"decode_strategy": "greedy_search", "use_cache": True},
            {"decode_strategy": "greedy_search", "use_cache": False},
            {"decode_strategy": "sampling", "top_k": 1, "use_cache": True},
            {"decode_strategy": "beam_search", "num_beams": 2, "use_cache": True},
        ):
            with self.subTest(**{k: v for k, v in kwargs.items() if k != "use_cache"}):
                generated = model.generate(self.input_ids[:, :3], max_new_tokens=2, **kwargs)
                if isinstance(generated, tuple):
                    generated = generated[0]
                self.assertEqual(generated.shape[0], 2)
                self.assertGreaterEqual(generated.shape[1], 1)
                self.assertLessEqual(generated.shape[1], 2)

    def test_save_load_flex_checkpoint_roundtrip(self):
        config = _config(vocab_size=48, hidden_size=64, ffn_hidden_size=128, n_layer=1, n_head=4)
        model = TelechatForCausalLM(config)
        model.eval()
        inputs = paddle.randint(0, 48, shape=[2, 5], dtype="int64")
        expected = model(inputs, return_dict=True).logits
        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save_pretrained(tmpdirname, save_checkpoint_format="flex_checkpoint")
            self.assertTrue(os.path.exists(os.path.join(tmpdirname, "config.json")))

            from safetensors.numpy import load_file

            saved_state = {}
            for filename in glob.glob(os.path.join(tmpdirname, "*.safetensors")):
                saved_state.update(load_file(filename))
            self.assertEqual(saved_state["transformer.word_embeddings.weight"].shape, (48, 64))
            self.assertEqual(saved_state["transformer.h.0.self_attention.query.weight"].shape, (64, 64))
            self.assertEqual(saved_state["transformer.h.0.self_attention.key_value.weight"].shape, (128, 64))
            self.assertEqual(saved_state["transformer.h.0.self_attention.dense.weight"].shape, (64, 64))
            self.assertEqual(saved_state["transformer.h.0.mlp.gate_proj.weight"].shape, (128, 64))
            self.assertEqual(saved_state["transformer.h.0.mlp.down_proj.weight"].shape, (64, 128))
            self.assertEqual(saved_state["lm_head.weight"].shape, (48, 64))

            reloaded = TelechatForCausalLM.from_pretrained(
                tmpdirname, dtype="float32", load_checkpoint_format="flex_checkpoint"
            )
            reloaded.eval()
            self.assertEqual(set(reloaded.state_dict().keys()), set(model.state_dict().keys()))
            actual = reloaded(inputs, return_dict=True).logits
        self.assertTrue(bool(paddle.allclose(expected, actual, atol=1e-6)))


@require_package("torch", "safetensors")
class TelechatConversionTest(unittest.TestCase):
    """HF to Paddle and Paddle to HF conversion tests using a TeleChat reference."""

    @classmethod
    def setUpClass(cls):
        import torch
        import torch.nn.functional as torch_F
        from torch import nn

        cls.torch = torch

        class TorchRMSNorm(nn.Module):
            def __init__(self, hidden_size, eps):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(hidden_size))
                self.variance_epsilon = eps

            def forward(self, hidden_states):
                input_dtype = hidden_states.dtype
                hidden_states = hidden_states.float()
                variance = hidden_states.pow(2).mean(-1, keepdim=True)
                hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
                return self.weight * hidden_states.to(input_dtype)

        class TorchMLP(nn.Module):
            def __init__(self, hidden_size, ffn_hidden_size):
                super().__init__()
                self.gate_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
                self.up_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
                self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=True)

            def forward(self, hidden_states):
                return self.down_proj(torch_F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))

        class TorchAttention(nn.Module):
            def __init__(self, hidden_size, n_head, num_key_value_heads, eps, training_seqlen, base_seqlen):
                super().__init__()
                self.hidden_size = hidden_size
                self.n_head = n_head
                self.num_key_value_heads = num_key_value_heads
                self.head_dim = hidden_size // n_head
                self.num_key_value_groups = n_head // num_key_value_heads
                self.training_seqlen = training_seqlen
                self.base_seqlen = base_seqlen
                self.query = nn.Linear(hidden_size, n_head * self.head_dim, bias=False)
                self.key_value = nn.Linear(hidden_size, 2 * num_key_value_heads * self.head_dim, bias=False)
                self.dense = nn.Linear(n_head * self.head_dim, hidden_size, bias=True)

            def _rope(self, position_ids, dtype):
                seq_len = max(position_ids.shape[-1], self.training_seqlen)
                context_value = math.log(seq_len / self.base_seqlen, 2) + 1
                ntk_alpha = max(2 ** math.ceil(context_value) - 1, 1)
                mscale = (
                    1.0 if seq_len / self.training_seqlen <= 1 else 0.1 * math.log(seq_len / self.training_seqlen) + 1
                )
                base = 10000.0 * ntk_alpha ** (self.head_dim / (self.head_dim - 2))
                inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
                freqs = position_ids.float().unsqueeze(-1) * inv_freq.reshape([1, 1, -1])
                emb = torch.cat((freqs, freqs), dim=-1)
                return (mscale * emb.cos()).to(dtype).unsqueeze(1), (mscale * emb.sin()).to(dtype).unsqueeze(1)

            def forward(self, hidden_states, position_ids):
                batch_size, seq_len, _ = hidden_states.shape
                query_states = (
                    self.query(hidden_states)
                    .reshape([batch_size, seq_len, self.n_head, self.head_dim])
                    .transpose(1, 2)
                )
                key_value_states = self.key_value(hidden_states).reshape(
                    [batch_size, seq_len, self.num_key_value_heads, 2, self.head_dim]
                )
                key_states = key_value_states[:, :, :, 0, :].transpose(1, 2)
                value_states = key_value_states[:, :, :, 1, :].transpose(1, 2)
                cos, sin = self._rope(position_ids, query_states.dtype)

                def rotate_half(x):
                    x1 = x[..., : x.shape[-1] // 2]
                    x2 = x[..., x.shape[-1] // 2 :]
                    return torch.cat((-x2, x1), dim=-1)

                query_states = (query_states * cos) + (rotate_half(query_states) * sin)
                key_states = (key_states * cos) + (rotate_half(key_states) * sin)
                key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
                value_states = value_states.repeat_interleave(self.num_key_value_groups, dim=1)

                attn_weights = torch.matmul(query_states, key_states.transpose(-1, -2)) * (self.head_dim**-0.5)
                causal_mask = torch.tril(torch.ones([seq_len, seq_len], dtype=torch.bool))
                attn_weights = attn_weights.masked_fill(~causal_mask, torch.finfo(attn_weights.dtype).min)
                attn_weights = torch.softmax(attn_weights, dim=-1)
                attn_output = torch.matmul(attn_weights, value_states)
                attn_output = attn_output.transpose(1, 2).reshape([batch_size, seq_len, -1])
                return self.dense(attn_output)

        class TorchBlock(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.input_layernorm = TorchRMSNorm(config["hidden_size"], config["layer_norm_epsilon"])
                self.self_attention = TorchAttention(
                    config["hidden_size"],
                    config["n_head"],
                    config["num_key_value_heads"],
                    config["layer_norm_epsilon"],
                    config["training_seqlen"],
                    config["base_seqlen"],
                )
                self.post_attention_layernorm = TorchRMSNorm(config["hidden_size"], config["layer_norm_epsilon"])
                self.mlp = TorchMLP(config["hidden_size"], config["ffn_hidden_size"])

            def forward(self, hidden_states, position_ids):
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                hidden_states = residual + self.self_attention(hidden_states, position_ids)
                residual = hidden_states
                hidden_states = self.post_attention_layernorm(hidden_states)
                return residual + self.mlp(hidden_states)

        class TorchTelechat(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
                self.transformer = nn.Module()
                self.transformer.word_embeddings = nn.Embedding(config["vocab_size"], config["hidden_size"])
                if config["embed_layernorm"]:
                    self.transformer.word_embeddings_layernorm = TorchRMSNorm(
                        config["hidden_size"], config["layer_norm_epsilon"]
                    )
                self.transformer.h = nn.ModuleList([TorchBlock(config) for _ in range(config["n_layer"])])
                self.transformer.ln_f = TorchRMSNorm(config["hidden_size"], config["layer_norm_epsilon"])
                self.lm_head = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)

            def forward(self, input_ids):
                position_ids = torch.arange(input_ids.shape[1], dtype=torch.int64).unsqueeze(0)
                hidden_states = self.transformer.word_embeddings(input_ids)
                if self.config["embed_layernorm"]:
                    hidden_states = self.transformer.word_embeddings_layernorm(hidden_states)
                for block in self.transformer.h:
                    hidden_states = block(hidden_states, position_ids)
                return self.lm_head(self.transformer.ln_f(hidden_states))

        cls.torch_model_cls = TorchTelechat
        cls.torch = torch

    def _make_config(self, embed_layernorm=False):
        return {
            "model_type": "telechat",
            "architectures": ["TelechatForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 16,
            "ffn_hidden_size": 32,
            "n_layer": 1,
            "n_head": 2,
            "num_key_value_heads": 2,
            "layer_norm_epsilon": 1e-5,
            "initializer_range": 0.02,
            "hidden_dropout": 0.0,
            "attention_dropout": 0.0,
            "use_cache": False,
            "training_seqlen": 8192,
            "base_seqlen": 4096,
            "embed_layernorm": embed_layernorm,
            "apply_residual_connection_post_layernorm": False,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": False,
            "fuse_rms_norm": False,
        }

    def _save_hf_reference(self, directory, config_dict):
        from safetensors.torch import save_file

        torch = self.torch
        torch.manual_seed(42)
        model = self.torch_model_cls(config_dict)
        model.eval()
        with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_dict, f)
        save_file(
            {key: value.contiguous() for key, value in model.state_dict().items()},
            os.path.join(directory, "model.safetensors"),
        )
        return model

    def _load_saved_safetensors(self, directory):
        from safetensors.torch import load_file

        state_dict = {}
        for filename in glob.glob(os.path.join(directory, "*.safetensors")):
            state_dict.update(load_file(filename))
        return state_dict

    @require_package("torch", "safetensors")
    def test_hf_to_paddle_and_back(self):
        import numpy as np

        torch = self.torch
        for embed_layernorm in (False, True):
            with self.subTest(embed_layernorm=embed_layernorm), tempfile.TemporaryDirectory() as hf_dir:
                config_dict = self._make_config(embed_layernorm=embed_layernorm)
                torch_model = self._save_hf_reference(hf_dir, config_dict)
                input_ids = np.random.RandomState(0).randint(1, 32, [1, 6])
                with torch.no_grad():
                    torch_logits = torch_model(torch.tensor(input_ids)).float().numpy()

                paddle_model = TelechatForCausalLM.from_pretrained(
                    hf_dir, dtype="float32", load_checkpoint_format="flex_checkpoint"
                )
                paddle_model.eval()
                paddle_logits = paddle_model(paddle.to_tensor(input_ids), return_dict=True).logits.numpy()
                np.testing.assert_allclose(paddle_logits, torch_logits, atol=1e-4, rtol=1e-4)

                torch_state = torch_model.state_dict()
                paddle_state = paddle_model.state_dict()
                self.assertEqual(
                    list(paddle_state["model.embed_tokens.word_embeddings.weight"].shape),
                    list(torch_state["transformer.word_embeddings.weight"].shape),
                )
                np.testing.assert_allclose(
                    paddle_state["model.embed_tokens.word_embeddings.weight"].numpy(),
                    torch_state["transformer.word_embeddings.weight"].numpy(),
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    paddle_state["lm_head.weight"].numpy(), torch_state["lm_head.weight"].numpy(), atol=1e-6
                )
                np.testing.assert_allclose(
                    paddle_state["model.layers.0.mlp.down_proj.bias"].numpy(),
                    torch_state["transformer.h.0.mlp.down_proj.bias"].numpy(),
                    atol=1e-6,
                )
                if embed_layernorm:
                    np.testing.assert_allclose(
                        paddle_state["model.embed_tokens.embed_layernorm.weight"].numpy(),
                        torch_state["transformer.word_embeddings_layernorm.weight"].numpy(),
                        atol=1e-6,
                    )

                with tempfile.TemporaryDirectory() as paddle_dir:
                    paddle_model.save_pretrained(paddle_dir, save_checkpoint_format="flex_checkpoint")
                    saved_state = self._load_saved_safetensors(paddle_dir)
                    for key in (
                        "transformer.word_embeddings.weight",
                        "transformer.h.0.self_attention.query.weight",
                        "transformer.h.0.self_attention.key_value.weight",
                        "transformer.h.0.self_attention.dense.bias",
                        "transformer.h.0.mlp.down_proj.bias",
                        "transformer.ln_f.weight",
                        "lm_head.weight",
                    ):
                        self.assertIn(key, saved_state)
                    torch_reloaded = self.torch_model_cls(config_dict)
                    torch_reloaded.load_state_dict(saved_state)
                    torch_reloaded.eval()
                    with torch.no_grad():
                        reloaded_logits = torch_reloaded(torch.tensor(input_ids)).float().numpy()
                    np.testing.assert_allclose(reloaded_logits, paddle_logits, atol=1e-4, rtol=1e-4)

                    paddle_reloaded = TelechatForCausalLM.from_pretrained(
                        paddle_dir, dtype="float32", load_checkpoint_format="flex_checkpoint"
                    )
                    paddle_reloaded.eval()
                    np.testing.assert_allclose(
                        paddle_reloaded(paddle.to_tensor(input_ids), return_dict=True).logits.numpy(),
                        paddle_logits,
                        atol=1e-5,
                        rtol=1e-5,
                    )


class _CharTokenizer:
    """Deterministic tokenizer used to verify exact chat-template text."""

    eos_token = "<_end>"
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 3

    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(char) for char in text]

    def decode(self, ids):
        return "".join(chr(int(i) - 1000) for i in ids)

    def convert_tokens_to_ids(self, token):
        return {"eos_token": self.eos_token_id, "bos_token": self.bos_token_id}.get(token, 0)


class TelechatTemplateTest(unittest.TestCase):
    def setUp(self):
        from paddleformers.datasets.template.template import TEMPLATES

        self.template = TEMPLATES["telechat"]
        self.tokenizer = _CharTokenizer()

    def _decode_pair(self, messages, system=None):
        prompt_ids, response_ids = self.template.encode_oneturn(self.tokenizer, messages, system=system)
        return self.tokenizer.decode(prompt_ids), self.tokenizer.decode(response_ids)

    def test_single_turn_without_system(self):
        prompt, response = self._decode_pair(
            [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]
        )
        self.assertEqual(prompt, "<_user>你好<_bot>")
        self.assertEqual(response, "你好！")

    def test_single_turn_with_system(self):
        prompt, response = self._decode_pair(
            [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}],
            system="你是TeleChat助手。",
        )
        self.assertEqual(prompt, "<_system>你是TeleChat助手。<_user>你好<_bot>")
        self.assertEqual(response, "你好！")

    def test_empty_system_does_not_add_system_marker(self):
        prompt, _ = self._decode_pair(
            [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}], system=""
        )
        self.assertEqual(prompt, "<_user>你好<_bot>")
        self.assertNotIn("<_system>", prompt)

    def test_multiturn_history_and_end_marker(self):
        prompt, response = self._decode_pair(
            [
                {"role": "user", "content": "第一问"},
                {"role": "assistant", "content": "第一答"},
                {"role": "user", "content": "第二问"},
                {"role": "assistant", "content": "第二答"},
            ]
        )
        self.assertEqual(prompt, "<_user>第一问<_bot>第一答<_end><_user>第二问<_bot>")
        self.assertEqual(response, "第二答")

    def test_prompt_response_boundary_and_label_mask(self):
        prompt_ids, response_ids = self.template.encode_oneturn(
            self.tokenizer,
            [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "答案"}],
            system="系统",
        )
        self.assertTrue(prompt_ids)
        self.assertTrue(response_ids)
        self.assertNotEqual(prompt_ids[-1], response_ids[0])
        labels = [-100] * len(prompt_ids) + response_ids
        self.assertEqual(labels[: len(prompt_ids)], [-100] * len(prompt_ids))
        self.assertEqual(labels[len(prompt_ids) :], response_ids)


if __name__ == "__main__":
    unittest.main()
