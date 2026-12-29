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

import numpy as np
import paddle

from paddleformers.transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    FalconH1Config,
    FalconH1ForCausalLM,
)
from paddleformers.transformers.falcon_h1.modeling import _segment_sum, _ssd_scan


def tiny_config(**kwargs):
    config = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        mamba_d_ssm=32,
        mamba_n_heads=4,
        mamba_d_head=8,
        mamba_n_groups=2,
        mamba_d_state=8,
        mamba_chunk_size=4,
        fuse_rms_norm=False,
        _attn_implementation="eager",
        return_dict=True,
    )
    config.update(kwargs)
    return FalconH1Config(**config)


class FalconH1Test(unittest.TestCase):
    def setUp(self):
        paddle.seed(29)
        self.ids = paddle.to_tensor([[1, 13, 29, 48, 55, 33, 22, 11, 5], [1, 23, 6, 9, 18, 25, 31, 42, 56]])

    def test_ssd_against_independent_recurrence(self):
        rng = np.random.default_rng(29)
        x = rng.normal(size=[2, 11, 4, 3]).astype("float32")
        dt = rng.uniform(0.01, 0.2, size=[2, 11, 4]).astype("float32")
        a = -rng.uniform(0.2, 2, size=[4]).astype("float32")
        b = rng.normal(size=[2, 11, 4, 5]).astype("float32")
        c = rng.normal(size=[2, 11, 4, 5]).astype("float32")
        initial = rng.normal(size=[2, 4, 3, 5]).astype("float32")
        state, expected = initial.copy(), []
        for i in range(x.shape[1]):
            state = state * np.exp(dt[:, i, :, None, None] * a[None, :, None, None])
            state += dt[:, i, :, None, None] * x[:, i, :, :, None] * b[:, i, :, None, :]
            expected.append(np.sum(state * c[:, i, :, None, :], axis=-1))
        for chunk in [1, 4, 7, 128]:
            with self.subTest(chunk=chunk):
                output, final = _ssd_scan(
                    *[paddle.to_tensor(value) for value in (x, dt, a, b, c)], chunk, paddle.to_tensor(initial)
                )
                np.testing.assert_allclose(output.numpy(), np.stack(expected, axis=1), atol=2e-6, rtol=1e-5)
                np.testing.assert_allclose(final.numpy(), state, atol=2e-6, rtol=1e-5)

    def test_causal_prefix_invariance(self):
        model = FalconH1ForCausalLM(tiny_config()).eval()
        with paddle.no_grad():
            full = model(self.ids, use_cache=False).logits
            prefix = model(self.ids[:, :5], use_cache=False).logits
        np.testing.assert_allclose(full[:, :5].numpy(), prefix.numpy(), atol=1e-6, rtol=1e-5)

    @unittest.skipUnless(paddle.device.get_device().startswith("gpu"), "CINN check requires a CUDA device")
    def test_cinn_segment_sum_checkpoint_chunk_size(self):
        values = -paddle.rand([1, 24, 1, 128])
        with paddle.no_grad():
            expected = paddle.exp(_segment_sum(values)).numpy()
            compiled = paddle.jit.to_static(_segment_sum, full_graph=True, backend="CINN")
            actual = paddle.exp(compiled(values)).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)

    def test_cache_prefill_single_and_multiple_tokens(self):
        model = FalconH1ForCausalLM(tiny_config()).eval()
        with paddle.no_grad():
            expected = model(self.ids, use_cache=False).logits
            prefix = model(self.ids[:, :5], use_cache=True)
            cache = prefix.past_key_values
            one = model(self.ids[:, 5:6], past_key_values=cache, use_cache=True).logits
            multiple = model(self.ids[:, 6:], past_key_values=cache, use_cache=True).logits
            np.testing.assert_allclose(one.numpy(), expected[:, 5:6].numpy(), atol=1e-6, rtol=1e-5)
            np.testing.assert_allclose(multiple.numpy(), expected[:, 6:].numpy(), atol=1e-6, rtol=1e-5)
            self.assertEqual(cache.get_seq_length(), 9)
            cache.reset()
            self.assertEqual(cache.get_seq_length(), 0)
            reset = model(self.ids, past_key_values=cache, use_cache=True).logits
            np.testing.assert_array_equal(reset.numpy(), expected.numpy())

    def test_cache_reorder_preserves_all_branches(self):
        model = FalconH1ForCausalLM(tiny_config()).eval()
        with paddle.no_grad():
            expected = model(self.ids, use_cache=False).logits
            cache = model(self.ids[:, :5], use_cache=True).past_key_values
            order = paddle.to_tensor([1, 0, 1])
            cache.reorder_cache(order)
            suffix = model(self.ids[order, 5:], past_key_values=cache, use_cache=True).logits
            np.testing.assert_allclose(suffix.numpy(), expected[order, 5:].numpy(), atol=1e-6, rtol=1e-5)

    def test_left_padding_valid_tokens(self):
        model = FalconH1ForCausalLM(tiny_config()).eval()
        padded = self.ids.clone()
        padded[0, :3] = 0
        mask = paddle.ones_like(padded)
        mask[0, :3] = 0
        positions = paddle.clip(paddle.cumsum(mask, axis=-1) - 1, min=0)
        with paddle.no_grad():
            batched = model(padded, attention_mask=mask, position_ids=positions, use_cache=False).logits
            single = model(self.ids[:1, 3:], use_cache=False).logits
        np.testing.assert_allclose(batched[:1, 3:].numpy(), single.numpy(), atol=1e-6, rtol=1e-5)

    def test_next_token_loss_and_gradients(self):
        model = FalconH1ForCausalLM(tiny_config())
        labels = paddle.concat([self.ids[:, 1:], paddle.full([2, 1], -100, "int64")], axis=1)
        result = model(self.ids, labels=labels, use_cache=False)
        expected = paddle.nn.functional.cross_entropy(result.logits[:, :-1], self.ids[:, 1:].unsqueeze(-1))
        np.testing.assert_allclose(result.loss.numpy(), expected.numpy(), atol=1e-6)
        result.loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(paddle.isfinite(parameter.grad).all()), name)

    def test_standard_training_mask_and_packed_rejection(self):
        from paddleformers.datasets.collate import gen_self_attn_mask

        model = FalconH1ForCausalLM(tiny_config()).eval()
        mask = np.concatenate([gen_self_attn_mask([list(range(9))], 9, False)] * 2)
        with paddle.no_grad():
            expected = model(self.ids, use_cache=False).logits
            actual = model(self.ids, attention_mask=paddle.to_tensor(mask), use_cache=False).logits
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        packed = gen_self_attn_mask([list(range(4)), list(range(5))], 9, False)
        with self.assertRaisesRegex(ValueError, "packed masks"):
            model(self.ids[:1], attention_mask=paddle.to_tensor(packed), use_cache=False)
        with self.assertRaisesRegex(
            NotImplementedError, "use_attn_mask_startend_row_indices: false and packing: false"
        ):
            model(self.ids, attn_mask_startend_row_indices=paddle.zeros([2, 1, 9, 1], dtype="int32"))

    def test_standard_lora_targets_cover_both_branches(self):
        from paddleformers.cli.utils.llm_utils import get_lora_target_modules
        from paddleformers.peft import LoRAConfig, LoRAModel

        base = FalconH1ForCausalLM(tiny_config())
        model = LoRAModel(base, LoRAConfig(r=2, target_modules=get_lora_target_modules(base)))
        model.mark_only_lora_as_trainable()
        trainable = [name for name, p in model.named_parameters() if not p.stop_gradient]
        for component in ("self_attn.q_proj", "mamba.in_proj", "mamba.out_proj", "feed_forward.gate_proj"):
            self.assertTrue(any(component in name for name in trainable), component)
        model(self.ids, labels=self.ids, use_cache=False).loss.backward()
        for name, parameter in model.named_parameters():
            if not parameter.stop_gradient:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(bool(paddle.isfinite(parameter.grad).all()), name)

    def test_standard_save_and_auto_reload(self):
        model = FalconH1ForCausalLM(tiny_config()).eval()
        with paddle.no_grad():
            expected = model(self.ids, use_cache=False).logits.numpy()
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            self.assertIsInstance(AutoConfig.from_pretrained(folder), FalconH1Config)
            reloaded = AutoModelForCausalLM.from_pretrained(folder).eval()
            with paddle.no_grad():
                np.testing.assert_array_equal(reloaded(self.ids, use_cache=False).logits.numpy(), expected)

    def test_grouped_gated_norm_sequence_length_one(self):
        for before_gate in (False, True):
            with self.subTest(before_gate=before_gate):
                model = FalconH1ForCausalLM(
                    tiny_config(mamba_rms_norm=True, mamba_norm_before_gate=before_gate)
                ).eval()
                with paddle.no_grad():
                    full = model(self.ids[:, :5], use_cache=False).logits
                    prefix = model(self.ids[:, :4], use_cache=True)
                    last = model(self.ids[:, 4:5], past_key_values=prefix.past_key_values, use_cache=True).logits
                self.assertEqual(list(last.shape), [2, 1, 64])
                np.testing.assert_allclose(last.numpy(), full[:, -1:].numpy(), atol=1e-6, rtol=1e-5)

    def test_invalid_dimensions(self):
        for kwargs in (
            dict(num_attention_heads=3),
            dict(mamba_n_groups=3),
            dict(mamba_d_head=7),
            dict(head_dim=3),
            dict(mamba_n_heads=0),
            dict(num_attention_heads=0),
            dict(num_key_value_heads=0),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                tiny_config(**kwargs)

    def test_recompute_preserves_output_and_gradients(self):
        eager = FalconH1ForCausalLM(tiny_config()).train()
        recomputed = FalconH1ForCausalLM(tiny_config(recompute_granularity="full")).train()
        recomputed.set_state_dict(eager.state_dict())
        labels = paddle.concat([self.ids[:, 1:], paddle.full([2, 1], -100, "int64")], axis=1)
        a = eager(self.ids, labels=labels, use_cache=False)
        b = recomputed(self.ids, labels=labels, use_cache=True)
        self.assertIsNone(b.past_key_values)
        np.testing.assert_allclose(a.logits.numpy(), b.logits.numpy(), atol=1e-6, rtol=1e-5)
        a.loss.backward()
        b.loss.backward()
        for (name, left), (_, right) in zip(eager.named_parameters(), recomputed.named_parameters()):
            np.testing.assert_allclose(left.grad.numpy(), right.grad.numpy(), atol=1e-6, rtol=1e-5, err_msg=name)


if __name__ == "__main__":
    unittest.main()
