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
from pathlib import Path

import numpy as np
import paddle
import paddle.nn.functional as F

from paddleformers.transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    SmolLM3Config,
    SmolLM3ForCausalLM,
    SmolLM3Model,
)
from paddleformers.transformers.smollm3.modeling import SmolLM3Attention
from tests.transformers.smollm3.reference import reference_weights, weights_sha256


def tiny_smollm3_config(**kwargs):
    values = dict(
        vocab_size=99,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        use_cache=True,
        fuse_rms_norm=False,
        _attn_implementation="eager",
    )
    values.update(kwargs)
    return SmolLM3Config(**values)


class SmolLM3ModelingTest(unittest.TestCase):
    def setUp(self):
        paddle.seed(23)
        self.ids = paddle.to_tensor([[1, 5, 8, 12, 23, 9], [1, 4, 15, 6, 7, 13]])

    def test_nope_schedule_and_validation(self):
        self.assertEqual(SmolLM3Config().no_rope_layers, [1, 1, 1, 0] * 9)
        config = tiny_smollm3_config(no_rope_layers=[0, 1, 0, 1], no_rope_layer_interval=0)
        self.assertEqual(config.no_rope_layers, [0, 1, 0, 1])
        for kwargs in [
            {"no_rope_layers": [1]},
            {"no_rope_layers": [1, 2, 0, 1]},
            {"no_rope_layer_interval": 0},
            {"num_key_value_heads": 3},
            {"head_dim": 16},
            {"layer_types": ["full_attention"]},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                tiny_smollm3_config(**kwargs)

    def test_auto_config_without_architectures(self):
        config = tiny_smollm3_config(rope_theta=5e6)
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            path = os.path.join(tmpdir, "config.json")
            with open(path) as f:
                values = json.load(f)
            values.pop("architectures", None)
            with open(path, "w") as f:
                json.dump(values, f)
            loaded = AutoConfig.from_pretrained(tmpdir)
        self.assertIsInstance(loaded, SmolLM3Config)
        self.assertEqual(loaded.architectures, ["SmolLM3ForCausalLM"])
        self.assertIsInstance(AutoModel.from_config(loaded), SmolLM3Model)
        self.assertEqual(loaded.rope_parameters["rope_theta"], 5e6)
        self.assertEqual(loaded.no_rope_layers, config.no_rope_layers)

    def test_auto_model_and_inputs_embeds(self):
        config = tiny_smollm3_config()
        model = AutoModel.from_config(config).eval()
        self.assertIsInstance(model, SmolLM3Model)
        output = model(self.ids, output_hidden_states=True, return_dict=True)
        embedded = model(inputs_embeds=model.embed_tokens(self.ids), return_dict=True)
        np.testing.assert_allclose(output.last_hidden_state.numpy(), embedded.last_hidden_state.numpy(), atol=1e-6)
        self.assertEqual(len(output.hidden_states), config.num_hidden_layers + 1)
        with self.assertRaises(ValueError):
            model(self.ids, inputs_embeds=model.embed_tokens(self.ids))
        with self.assertRaises(ValueError):
            model()

    def test_lora_projection_targets(self):
        from paddleformers.cli.utils.llm_utils import get_lora_target_modules
        from paddleformers.peft import LoRAConfig, LoRAModel

        model = SmolLM3ForCausalLM(tiny_smollm3_config()).eval()
        expected = model(self.ids, return_dict=True).logits.detach()
        adapted = LoRAModel(
            model,
            LoRAConfig(r=2, lora_alpha=4, target_modules=get_lora_target_modules(model), dtype="float32"),
        )
        adapted.mark_only_lora_as_trainable()
        output = adapted(self.ids, return_dict=True)
        np.testing.assert_allclose(expected.numpy(), output.logits.numpy(), atol=1e-6)
        trainable = [
            (name, parameter) for name, parameter in adapted.named_parameters() if not parameter.stop_gradient
        ]
        self.assertEqual(len(trainable), model.config.num_hidden_layers * 7 * 2)
        self.assertTrue(all("lora_A" in name or "lora_B" in name for name, _ in trainable))
        output.logits.mean().backward()
        self.assertTrue(all(parameter.grad is not None for _, parameter in trainable))
        self.assertTrue(all(bool(paddle.isfinite(parameter.grad).all()) for _, parameter in trainable))

    def test_nope_bypasses_rotary(self):
        config = tiny_smollm3_config()
        hidden = paddle.randn([2, 6, config.hidden_size])
        identity = (paddle.ones([2, 6, config.head_dim]), paddle.zeros([2, 6, config.head_dim]))
        altered = (paddle.randn([2, 6, config.head_dim]), paddle.randn([2, 6, config.head_dim]))
        for layer_idx, has_rope in enumerate(config.no_rope_layers):
            with self.subTest(layer_idx=layer_idx):
                attn = SmolLM3Attention(config, layer_idx).eval()
                reference = attn(hidden, position_embeddings=identity)[0]
                output = attn(hidden, position_embeddings=altered)[0]
                if has_rope:
                    self.assertGreater(float((reference - output).abs().max()), 1e-5)
                else:
                    np.testing.assert_array_equal(reference.numpy(), output.numpy())

    def test_causal_and_padding_masks(self):
        model = SmolLM3ForCausalLM(tiny_smollm3_config()).eval()
        full = model(self.ids, return_dict=True).logits
        prefix = model(self.ids[:, :3], return_dict=True).logits
        np.testing.assert_allclose(full[:, :3].numpy(), prefix.numpy(), atol=1e-6)
        padded = paddle.concat([paddle.zeros([2, 2], dtype="int64"), self.ids], axis=1)
        mask = (padded != 0).astype("int64")
        positions = paddle.clip(mask.cumsum(-1) - 1, min=0)
        result = model(padded, attention_mask=mask, position_ids=positions, return_dict=True).logits
        np.testing.assert_allclose(result[:, 2:].numpy(), full.numpy(), atol=1e-6)

    def test_cache_incremental_and_tuple_output(self):
        model = SmolLM3ForCausalLM(tiny_smollm3_config()).eval()
        full = model(self.ids, use_cache=False, return_dict=True).logits
        prefill = model(self.ids[:, :4], use_cache=True, return_dict=True)
        self.assertEqual(prefill.past_key_values.get_seq_length(), 4)
        cached = model(self.ids[:, 4:], past_key_values=prefill.past_key_values, use_cache=True, return_dict=True)
        np.testing.assert_allclose(cached.logits.numpy(), full[:, 4:].numpy(), atol=1e-6)
        self.assertEqual(cached.past_key_values.get_seq_length(), 6)
        tuple_output = model.model(self.ids, use_cache=True, return_dict=False)
        self.assertEqual(tuple_output[1].get_seq_length(), 6)

    def test_loss_targets_and_tied_embedding_gradients(self):
        model = SmolLM3ForCausalLM(tiny_smollm3_config())
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        labels = paddle.concat([self.ids[:, 1:], paddle.full([2, 1], -100, dtype="int64")], axis=1)
        labels[:, :2] = -100
        output = model(self.ids, labels=labels, use_cache=False, return_dict=True)
        token_loss = F.cross_entropy(
            output.logits.reshape([-1, 99]), labels.flatten(), ignore_index=-100, reduction="none"
        )
        expected = token_loss.sum() / (labels != -100).sum()
        np.testing.assert_allclose(output.loss.numpy(), expected.numpy(), atol=1e-6)
        output.loss.backward()
        self.assertTrue(bool(paddle.isfinite(model.model.embed_tokens.weight.grad).all()))
        self.assertGreater(float(model.model.embed_tokens.weight.grad.abs().max()), 0)
        np.testing.assert_array_equal(model.lm_head.weight.grad.numpy(), model.model.embed_tokens.weight.grad.numpy())

    def test_loss_mask(self):
        model = SmolLM3ForCausalLM(tiny_smollm3_config()).eval()
        labels = self.ids.clone()
        mask = paddle.zeros_like(labels, dtype="float32")
        mask[:, -1] = 1
        output = model(self.ids, labels=labels, loss_mask=mask, use_cache=False, return_dict=True)
        expected = F.cross_entropy(output.logits[:, -1], labels[:, -1])
        np.testing.assert_allclose(output.loss.numpy(), expected.numpy(), atol=1e-6)

    def test_save_reload_and_aoa_mapping(self):
        for tied in (True, False):
            with self.subTest(tied=tied):
                config = tiny_smollm3_config(tie_word_embeddings=tied, attention_bias=True, mlp_bias=True)
                model = SmolLM3ForCausalLM(config).eval()
                expected = model(self.ids, return_dict=True).logits.numpy()
                with tempfile.TemporaryDirectory() as tmpdir:
                    model.save_pretrained(tmpdir)
                    loaded = AutoModelForCausalLM.from_pretrained(tmpdir).eval()
                    self.assertIsInstance(loaded, SmolLM3ForCausalLM)
                    np.testing.assert_allclose(loaded(self.ids, return_dict=True).logits.numpy(), expected, atol=1e-6)
                    self.assertEqual(loaded.lm_head.weight is loaded.model.embed_tokens.weight, tied)
                forward = model._gen_aoa_config(config)["aoa_statements"]
                inverse = model._gen_inv_aoa_config(config)["aoa_statements"]
                if tied:
                    self.assertIn("model.embed_tokens.weight -> lm_head.weight", forward)
                    self.assertIn("lm_head.weight -> _", inverse)
                else:
                    self.assertIn("lm_head.weight -> lm_head.weight", forward)
                self.assertTrue(any("q_proj.weight^T" in value for value in forward))
                self.assertTrue(any("q_proj.bias" in value for value in forward))

    def test_sdpa_matches_eager(self):
        config = tiny_smollm3_config()
        model = SmolLM3ForCausalLM(config).eval()
        expected = model(self.ids, use_cache=False, return_dict=True).logits.numpy()
        config._attn_implementation = "sdpa"
        result = model(self.ids, use_cache=False, return_dict=True).logits.numpy()
        np.testing.assert_allclose(result, expected, atol=1e-6)

    @unittest.skipUnless(paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0, "requires CUDA")
    def test_bf16_attention_reference_rounding(self):
        from paddleformers.nn.attention.eager_attention import eager_attention_forward

        fixture = Path(__file__).resolve().parents[2] / "fixtures/smollm3/bf16_softmax.json"
        values = json.loads(fixture.read_text())
        previous = paddle.get_flags(["FLAGS_use_accuracy_compatible_kernel"])
        previous_device = paddle.get_device()
        try:
            paddle.set_device("gpu:0")
            paddle.set_flags({"FLAGS_use_accuracy_compatible_kernel": True})
            module = SmolLM3Attention(tiny_smollm3_config(), 0).eval()
            # Feed fixed scores through the model's eager path using an additive mask.
            length = len(values["scores"])
            query = paddle.zeros([1, 4, 1, 8], dtype="bfloat16")
            key = paddle.zeros([1, 2, length, 8], dtype="bfloat16")
            mask = paddle.to_tensor(values["scores"], dtype="float32").astype("bfloat16").reshape([1, 1, 1, -1])
            _, probabilities = eager_attention_forward(module, query, key, key, attention_mask=mask, scaling=1.0)
            expected = np.asarray(values["probabilities_bf16"], dtype="float32")
            for head in range(4):
                np.testing.assert_array_equal(probabilities[0, head, 0].float().cpu().numpy(), expected)
        finally:
            paddle.set_flags(previous)
            paddle.set_device(previous_device)

    def check_transformers_reference(self, dtype):
        fixture = Path(__file__).resolve().parents[2] / "fixtures/smollm3/tiny_model_reference.json"
        values = json.loads(fixture.read_text())
        weights = reference_weights(values["config"], values["weight_seed"])
        self.assertEqual(weights_sha256(weights), values["weights_sha256"])
        model = SmolLM3ForCausalLM(
            SmolLM3Config(**values["config"], fuse_rms_norm=False, _attn_implementation="eager")
        ).eval()
        state = {}
        for name in model.state_dict():
            value = weights["model.embed_tokens.weight" if name == "lm_head.weight" else name]
            if "_proj.weight" in name:
                value = value.T
            state[name] = paddle.to_tensor(value.copy())
        model.set_state_dict(state)
        model.to(dtype=dtype)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        ids = paddle.to_tensor(values["input_ids"], dtype="int64")
        positions = paddle.to_tensor(values["position_ids"], dtype="int64")
        expected = values["reference"][dtype]
        atol = 1e-6 if dtype == "float32" else 1e-2
        with paddle.no_grad():
            full = model(ids, position_ids=positions, use_cache=False, return_dict=True).logits
            np.testing.assert_allclose(full.float().cpu().numpy(), expected["logits"], rtol=0, atol=atol)
            length = values["prefill_length"]
            prefill = model(ids[:, :length], position_ids=positions[:, :length], use_cache=True, return_dict=True)
            cached = model(
                ids[:, length:],
                position_ids=positions[:, length:],
                past_key_values=prefill.past_key_values,
                use_cache=True,
                return_dict=True,
            )
            self.assertEqual(cached.past_key_values.get_seq_length(), ids.shape[1])
            np.testing.assert_allclose(
                cached.logits.float().cpu().numpy(), expected["cached_logits"], rtol=0, atol=atol
            )
            for cache in (False, True):
                with self.subTest(dtype=dtype, cache=cache):
                    generated = model.generate(
                        ids,
                        attention_mask=paddle.ones_like(ids),
                        max_new_tokens=10,
                        decode_strategy="greedy_search",
                        use_cache=cache,
                        eos_token_id=None,
                        pad_token_id=model.config.pad_token_id,
                    )[0]
                    np.testing.assert_array_equal(generated.cpu().numpy(), expected["generated"][str(cache)])

    def test_float32_transformers_reference(self):
        self.check_transformers_reference("float32")

    @unittest.skipUnless(paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0, "requires CUDA")
    def test_bf16_transformers_reference(self):
        previous = paddle.get_flags(["FLAGS_use_accuracy_compatible_kernel"])
        previous_device = paddle.get_device()
        try:
            paddle.set_device("gpu:0")
            paddle.set_flags({"FLAGS_use_accuracy_compatible_kernel": True})
            self.check_transformers_reference("bfloat16")
        finally:
            paddle.set_flags(previous)
            paddle.set_device(previous_device)

    def test_generation_cache_matches_recompute(self):
        model = SmolLM3ForCausalLM(tiny_smollm3_config()).eval()
        kwargs = dict(input_ids=self.ids[:1], decode_strategy="greedy_search", max_new_tokens=10, eos_token_id=None)
        cached = model.generate(**kwargs, use_cache=True)[0]
        uncached = model.generate(**kwargs, use_cache=False)[0]
        np.testing.assert_array_equal(cached.numpy(), uncached.numpy())
        self.assertEqual(list(cached.shape), [1, 10])

    def test_recompute_gradients_match(self):
        config = tiny_smollm3_config(use_cache=False)
        model = SmolLM3ForCausalLM(config)
        labels = paddle.concat([self.ids[:, 1:], paddle.full([2, 1], -100, dtype="int64")], axis=1)
        plain = model(self.ids, labels=labels, return_dict=True).loss
        plain.backward()
        expected = model.model.layers[3].self_attn.q_proj.weight.grad.numpy().copy()
        model.clear_gradients()
        config.recompute_granularity = "full"
        config.recompute_method = "uniform"
        config.recompute_num_layers = 1
        recomputed = model(self.ids, labels=labels, return_dict=True).loss
        recomputed.backward()
        np.testing.assert_allclose(recomputed.numpy(), plain.numpy(), atol=1e-6)
        np.testing.assert_allclose(model.model.layers[3].self_attn.q_proj.weight.grad.numpy(), expected, atol=1e-6)

    def test_optimizer_checkpoint_resume(self):
        labels = paddle.concat([self.ids[:, 1:], paddle.full([2, 1], -100, dtype="int64")], axis=1)

        def step(current_model, current_optimizer):
            loss = current_model(self.ids, labels=labels, return_dict=True).loss
            loss.backward()
            current_optimizer.step()
            current_optimizer.clear_grad()
            return float(loss)

        with paddle.utils.unique_name.guard():
            model = SmolLM3ForCausalLM(tiny_smollm3_config(use_cache=False))
            optimizer = paddle.optimizer.AdamW(learning_rate=1e-5, parameters=model.parameters(), weight_decay=0.0)
            step(model, optimizer)
            with tempfile.TemporaryDirectory() as tmpdir:
                model.save_pretrained(tmpdir)
                paddle.save(optimizer.state_dict(), os.path.join(tmpdir, "optimizer.pdopt"))
                # Recreate parameter names as a fresh training process would.
                with paddle.utils.unique_name.guard():
                    resumed = SmolLM3ForCausalLM.from_pretrained(tmpdir)
                    resumed_optimizer = paddle.optimizer.AdamW(
                        learning_rate=1e-5, parameters=resumed.parameters(), weight_decay=0.0
                    )
                    resumed_optimizer.set_state_dict(paddle.load(os.path.join(tmpdir, "optimizer.pdopt")))
                    actual_loss = step(resumed, resumed_optimizer)
                expected_loss = step(model, optimizer)
        self.assertAlmostEqual(actual_loss, expected_loss, places=5)
        for key, value in model.state_dict().items():
            np.testing.assert_allclose(resumed.state_dict()[key].numpy(), value.numpy(), atol=1e-6)
        self.assertIs(resumed.lm_head.weight, resumed.model.embed_tokens.weight)

    def test_sliding_window_configuration_and_forward(self):
        config = tiny_smollm3_config(use_sliding_window=True, sliding_window=3)
        self.assertEqual(config.layer_types, ["full_attention"] * 3 + ["sliding_attention"])
        model = SmolLM3ForCausalLM(config).eval()
        result = model(self.ids, use_cache=False, return_dict=True).logits
        self.assertTrue(bool(paddle.isfinite(result).all()))


if __name__ == "__main__":
    unittest.main()
