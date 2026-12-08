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
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import paddle
import paddle.nn.functional as F
from safetensors.numpy import save_file

from paddleformers.transformers import (
    InternVisionModel,
    InternVLChatConfig,
    InternVLChatModel,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLMDeprecated,
)
from tests.transformers.test_configuration_common import ConfigTester


class InternVLModelTest(unittest.TestCase):
    @staticmethod
    def _to_hf_layout_state_dict(model):
        hf_transpose_keys = set(model.transpose_weight_keys)
        hf_transpose_keys.add("gate")
        state_dict = {}
        for key, value in model.state_dict().items():
            array = value.numpy()
            if array.ndim == 2 and any(
                key.endswith(f".{transpose_key}.weight") or key == f"{transpose_key}.weight"
                for transpose_key in hf_transpose_keys
            ):
                array = array.T.copy()
            state_dict[key] = array
        return state_dict

    def get_config(self):
        return InternVLChatConfig(
            vision_config={
                "image_size": 28,
                "patch_size": 14,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "qkv_bias": True,
                "qk_normalization": False,
                "norm_type": "layer_norm",
                "drop_path_rate": 0.0,
            },
            llm_config={
                "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": 200,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000,
                "attention_dropout": 0.0,
                "attention_bias": False,
                "hidden_act": "silu",
                "use_cache": False,
                "bos_token_id": 0,
                "eos_token_id": 2,
                "pad_token_id": 1,
            },
            force_image_size=28,
            downsample_ratio=0.5,
            ps_version="v2",
            img_context_token_id=151,
        )

    def get_inputs(self):
        return {
            "input_ids": paddle.to_tensor([[10, 151, 11, 12]], dtype="int64"),
            "pixel_values": paddle.randn([1, 3, 28, 28]),
        }

    def get_moe_config(self):
        config = self.get_config()
        llm_config = config.llm_config.to_dict()
        llm_config.update(
            {
                "model_type": "qwen3_moe",
                "architectures": ["Qwen3MoeForCausalLM"],
                "decoder_sparse_step": 1,
                "moe_intermediate_size": 8,
                "num_experts_per_tok": 1,
                "num_experts": 2,
                "norm_topk_prob": False,
                "output_router_logits": False,
            }
        )
        return self.get_config_with_llm_config(config, llm_config)

    @staticmethod
    def get_config_with_llm_config(config, llm_config):
        return InternVLChatConfig(
            vision_config=config.vision_config.to_dict(),
            llm_config=llm_config,
            force_image_size=config.force_image_size,
            downsample_ratio=config.downsample_ratio,
            ps_version=config.ps_version,
            img_context_token_id=config.img_context_token_id,
        )

    def test_config(self):
        config = self.get_config()
        config_tester = ConfigTester(
            self,
            config_class=InternVLChatConfig,
            has_text_modality=True,
            common_properties=[],
            vision_config=config.vision_config.to_dict(),
            llm_config=config.llm_config.to_dict(),
            force_image_size=config.force_image_size,
            downsample_ratio=config.downsample_ratio,
            ps_version=config.ps_version,
            img_context_token_id=config.img_context_token_id,
        )
        config_tester.create_and_test_config_from_and_save_pretrained()

    def test_config_save_load_keeps_llm_config_class(self):
        for config in (self.get_config(), self.get_moe_config()):
            serialized = config.to_dict()
            self.assertIsInstance(serialized["llm_config"], dict)
            self.assertIsInstance(serialized["vision_config"], dict)
            self.assertNotIn("_unsavable_keys", serialized)
            with tempfile.TemporaryDirectory() as tmp_dir:
                config.save_pretrained(tmp_dir)
                loaded = InternVLChatConfig.from_pretrained(tmp_dir)
            self.assertIs(type(loaded.llm_config), type(config.llm_config))
            self.assertEqual(loaded.llm_config.to_dict(), config.llm_config.to_dict())

    @staticmethod
    def get_llm_config_dict(config, model_type=None, architectures=None):
        # Only the keys that are given end up in the dict, like in a checkpoint's config.json.
        llm_config = config.llm_config.to_dict()
        llm_config.pop("model_type", None)
        llm_config.pop("architectures", None)
        if model_type is not None:
            llm_config["model_type"] = model_type
        if architectures is not None:
            llm_config["architectures"] = architectures
        return llm_config

    def test_config_rejects_unsupported_llm_type(self):
        config = self.get_config()
        unsupported = [
            {"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"]},
            # Other Qwen3 families share the `Qwen3` prefix but are not the Qwen3 / Qwen3-MoE language models.
            {"model_type": "qwen3_next", "architectures": ["Qwen3NextForCausalLM"]},
            {"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"]},
            {"model_type": "qwen3_vl_text", "architectures": ["Qwen3VLTextModel"]},
            # `model_type` is authoritative, a supported architecture name does not override it.
            {"model_type": "gpt_oss", "architectures": ["Qwen3ForCausalLM"]},
            {"model_type": None, "architectures": ["GptOssForCausalLM"]},
            {"model_type": None, "architectures": ["Qwen3NextForCausalLM"]},
            {"model_type": None, "architectures": ["Qwen3ForCausalLM", "Qwen3MoeForCausalLM"]},
            # Same for the families sharing the `Qwen2` prefix.
            {"model_type": "qwen2_vl", "architectures": ["Qwen2VLForConditionalGeneration"]},
            {"model_type": "qwen2_5_vl_text", "architectures": ["Qwen2_5_VLTextModel"]},
            {"model_type": "qwen2_moe", "architectures": ["Qwen2MoeForCausalLM"]},
            {"model_type": None, "architectures": ["Qwen2VLForConditionalGeneration"]},
            {"model_type": None, "architectures": ["Qwen2MoeForCausalLM"]},
            {"model_type": None, "architectures": ["Qwen2ForCausalLM", "Qwen3ForCausalLM"]},
            # InternVL3-9B: InternLM language models are not supported yet.
            {"model_type": "internlm2", "architectures": ["InternLM2ForCausalLM"]},
            {"model_type": None, "architectures": ["InternLM2ForCausalLM"]},
        ]
        for overrides in unsupported:
            with self.subTest(**overrides):
                with self.assertRaises(ValueError):
                    self.get_config_with_llm_config(config, self.get_llm_config_dict(config, **overrides))
        with self.assertRaisesRegex(ValueError, "InternVL3-9B.*not supported yet"):
            self.get_config_with_llm_config(config, self.get_llm_config_dict(config, model_type="internlm2"))

    def test_config_llm_type_dispatch(self):
        from paddleformers.transformers import Qwen2Config, Qwen3Config

        config = self.get_config()
        supported = [
            ({"model_type": None, "architectures": None}, Qwen3Config),
            ({"model_type": "qwen3", "architectures": None}, Qwen3Config),
            ({"model_type": "qwen3_moe", "architectures": None}, Qwen3MoeConfig),
            ({"model_type": None, "architectures": ["Qwen3ForCausalLM"]}, Qwen3Config),
            ({"model_type": None, "architectures": ["Qwen3MoeForCausalLM"]}, Qwen3MoeConfig),
            ({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLMDeprecated"]}, Qwen3Config),
            ({"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLMPipe"]}, Qwen3MoeConfig),
            ({"model_type": "qwen2", "architectures": None}, Qwen2Config),
            ({"model_type": None, "architectures": ["Qwen2ForCausalLM"]}, Qwen2Config),
            ({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLMDeprecated"]}, Qwen2Config),
        ]
        for overrides, expected_class in supported:
            with self.subTest(**overrides):
                actual = self.get_config_with_llm_config(config, self.get_llm_config_dict(config, **overrides))
                self.assertIs(type(actual.llm_config), expected_class)

    def test_config_keeps_top_level_special_token_ids(self):
        # The HF checkpoints set `pad_token_id` only at the top level, the language model config has none.
        llm_config = self.get_config().llm_config.to_dict()
        llm_config.pop("pad_token_id")
        config = InternVLChatConfig(llm_config=llm_config, pad_token_id=7, eos_token_id=8)

        self.assertIsNone(config.llm_config.pad_token_id)
        self.assertEqual(config.pad_token_id, 7)
        # The language model's ids win when it defines them.
        self.assertEqual(config.eos_token_id, 2)
        self.assertEqual(config.bos_token_id, 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            config.save_pretrained(tmp_dir)
            loaded = InternVLChatConfig.from_pretrained(tmp_dir)
        self.assertEqual(loaded.pad_token_id, 7)
        self.assertEqual(loaded.eos_token_id, 2)
        self.assertEqual(loaded.bos_token_id, 0)

    def test_forward_and_loss(self):
        model = InternVLChatModel(self.get_config()).eval()
        inputs = self.get_inputs()
        labels = paddle.to_tensor([[-100, -100, 11, 12]], dtype="int64")
        with paddle.no_grad():
            outputs = model(**inputs, labels=labels, use_cache=False)
        self.assertEqual(list(outputs.logits.shape), [1, 4, 200])
        self.assertEqual(outputs.loss.ndim, 0)
        flat_logits = outputs.logits.reshape([-1, 200])
        flat_labels = labels.reshape([-1])
        valid_mask = flat_labels != -100
        safe_labels = paddle.where(valid_mask, flat_labels, paddle.zeros_like(flat_labels))
        token_loss = F.cross_entropy(flat_logits, safe_labels, reduction="none")
        expected_loss = (token_loss * valid_mask.astype(token_loss.dtype)).sum() / valid_mask.astype(
            token_loss.dtype
        ).sum()
        paddle.testing.assert_close(outputs.loss, expected_loss)

    def test_bfloat16_vision_model_accepts_float32_pixel_values(self):
        model = InternVisionModel(self.get_config().vision_config).eval()
        model.to(dtype="bfloat16")
        pixel_values = paddle.randn([1, 3, 28, 28], dtype="float32")

        with paddle.no_grad():
            outputs = model(pixel_values=pixel_values)

        self.assertEqual(outputs.last_hidden_state.dtype, paddle.bfloat16)

    def test_qwen3_moe_config_model_and_conversion_dispatch(self):
        config = self.get_moe_config()
        model = InternVLChatModel(config).eval()

        self.assertIsInstance(config.llm_config, Qwen3MoeConfig)
        self.assertIsInstance(model.language_model, Qwen3MoeForCausalLMDeprecated)

        mappings = InternVLChatModel._get_fuse_or_split_param_mappings(config)
        self.assertIn(
            (
                "language_model.model.layers.0.mlp.experts.0.gate_proj.weight",
                "language_model.model.layers.0.mlp.experts.0.up_proj.weight",
                "language_model.model.layers.0.mlp.experts.0.up_gate_proj.weight",
            ),
            mappings,
        )
        aoa_statements = InternVLChatModel._gen_aoa_config(config)["aoa_statements"]
        self.assertTrue(
            any(
                "language_model.model.layers.$LAYER_ID.mlp.experts.$EXPERT_ID.gate_proj.weight" in statement
                and "up_gate_proj.weight" in statement
                for statement in aoa_statements
            )
        )

        with paddle.no_grad():
            outputs = model(**self.get_inputs(), use_cache=False)

        self.assertEqual(list(outputs.logits.shape), [1, 4, 200])
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            reloaded_config = InternVLChatConfig.from_pretrained(tmpdir, local_files_only=True)
        self.assertIsInstance(reloaded_config.llm_config, Qwen3MoeConfig)

    def test_qwen3_moe_hf_checkpoint_transposes_router_gate(self):
        config = self.get_moe_config()
        model = InternVLChatModel(config).eval()
        gate_key = "language_model.model.layers.0.mlp.gate.weight"
        expected_gate = model.state_dict()[gate_key]

        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            save_file(
                self._to_hf_layout_state_dict(model),
                f"{tmpdir}/model.safetensors",
                metadata={"format": "pt"},
            )
            reloaded = InternVLChatModel.from_pretrained(tmpdir, load_checkpoint_format="").eval()

        actual_gate = reloaded.state_dict()[gate_key]
        self.assertEqual(list(actual_gate.shape), list(expected_gate.shape))
        paddle.testing.assert_close(actual_gate, expected_gate, atol=0.0, rtol=0.0)

    def test_language_model_aoa_statements_prefix_only_key_names(self):
        prefix = InternVLChatModel._prefix_language_model_aoa_statement
        self.assertEqual(
            prefix("model.layers.$LAYER_ID.mlp.gate.weight^T -> model.layers.$LAYER_ID.mlp.gate.weight"),
            "language_model.model.layers.$LAYER_ID.mlp.gate.weight^T -> language_model.model.layers.$LAYER_ID.mlp.gate.weight",
        )
        self.assertEqual(
            prefix("lm_head.weight -> lm_head.weight"),
            "language_model.lm_head.weight -> language_model.lm_head.weight",
        )
        # Already prefixed keys and `model.` inside a key name are left alone.
        for statement in (
            "language_model.model.norm.weight -> language_model.model.norm.weight",
            "vision_model.embeddings.class_embedding -> vision_model.embeddings.class_embedding",
            "mlp1.1.weight^T -> mlp1.1.weight",
        ):
            self.assertEqual(prefix(statement), statement)

        # Every language model key in the generated rules is prefixed exactly once.
        dense_config = self.get_config()
        tied_llm_config = dense_config.llm_config.to_dict()
        tied_llm_config["tie_word_embeddings"] = True
        for config in (
            dense_config,
            self.get_config_with_llm_config(dense_config, tied_llm_config),
            self.get_moe_config(),
        ):
            for aoa_config in (
                InternVLChatModel._gen_aoa_config(config),
                InternVLChatModel._gen_inv_aoa_config(config),
            ):
                for statement in aoa_config["aoa_statements"]:
                    keys = [
                        term.strip().split(" ")[0]
                        for side in statement.split("->")
                        for term in side.split(",")
                        if "." in term and "=" not in term
                    ]
                    for key in keys:
                        self.assertTrue(
                            key.startswith(
                                ("language_model.model.", "language_model.lm_head.", "vision_model.", "mlp1.")
                            )
                            and "language_model.language_model" not in key,
                            statement,
                        )

    def test_save_load(self):
        paddle.seed(42)
        model = InternVLChatModel(self.get_config()).eval()
        inputs = self.get_inputs()
        with paddle.no_grad():
            expected = model(**inputs, use_cache=False).logits
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir, save_checkpoint_format="")
            reloaded = InternVLChatModel.from_pretrained(tmpdir, load_checkpoint_format="").eval()
            with paddle.no_grad():
                actual = reloaded(**inputs, use_cache=False).logits
        paddle.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_determinism(self):
        paddle.seed(42)
        model = InternVLChatModel(self.get_config()).eval()
        inputs = self.get_inputs()
        with paddle.no_grad():
            first = model(**inputs, use_cache=False).logits
            second = model(**inputs, use_cache=False).logits
        paddle.testing.assert_close(second, first, atol=0.0, rtol=0.0)

    def test_cache_is_reused_for_generation_steps(self):
        model = InternVLChatModel(self.get_config()).eval()
        inputs = self.get_inputs()
        with paddle.no_grad():
            outputs = model(**inputs, use_cache=True)
        self.assertIsNotNone(outputs.past_key_values)
        self.assertEqual(outputs.past_key_values.get_seq_length(), inputs["input_ids"].shape[1])

        next_input_ids = paddle.concat([inputs["input_ids"], paddle.to_tensor([[13]], dtype="int64")], axis=-1)
        attention_mask = paddle.ones_like(next_input_ids)
        prepared = model.prepare_inputs_for_generation(
            next_input_ids,
            past_key_values=outputs.past_key_values,
            attention_mask=attention_mask,
            visual_features=paddle.randn([1, 1, 16]),
            use_cache=True,
        )

        self.assertEqual(list(prepared["input_ids"].shape), [1, 1])
        self.assertIsNone(prepared["visual_features"])
        self.assertIs(prepared["past_key_values"], outputs.past_key_values)

    def test_import_without_paddlefleet(self):
        # PaddleFleet is an optional extra; InternVL3.5 must stay importable without it.
        script = textwrap.dedent(
            """
            import sys

            sys.modules["paddlefleet"] = None  # behave as if PaddleFleet is not installed

            from paddleformers.utils.import_utils import is_paddlefleet_available

            assert not is_paddlefleet_available()
            try:
                import paddleformers.transformers.gpt_provider  # noqa: F401
            except ImportError:
                pass
            else:
                raise AssertionError("PaddleFleet is still importable")

            from paddleformers.transformers import InternVLChatConfig, InternVLChatModel, InternVLProcessor  # noqa: F401
            """
        )
        repo_root = str(Path(__file__).resolve().parents[3])
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [repo_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=repo_root, env=env, capture_output=True, text=True, timeout=600
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    def test_chat_model_rejects_output_hidden_states(self):
        model = InternVLChatModel(self.get_config()).eval()

        with self.assertRaises(TypeError):
            model(**self.get_inputs(), use_cache=False, output_hidden_states=True)

    def test_chat_model_rejects_output_attentions(self):
        model = InternVLChatModel(self.get_config()).eval()

        with self.assertRaises(TypeError):
            model(**self.get_inputs(), use_cache=False, output_attentions=True)

    def test_precomputed_visual_features_are_used_as_is(self):
        model = InternVLChatModel(self.get_config()).eval()
        visual_features = paddle.randn([1, 1, 16])
        image_flags = paddle.to_tensor([[0]], dtype="int64")

        self.assertIs(model._get_visual_features(None, visual_features, image_flags), visual_features)
        self.assertIsNone(model._get_visual_features(None, None, image_flags))

    def test_vision_model_output_hidden_states(self):
        config = self.get_config()
        model = InternVisionModel(config.vision_config).eval()
        pixel_values = self.get_inputs()["pixel_values"]

        with paddle.no_grad():
            outputs = model(pixel_values=pixel_values, output_hidden_states=True)

        self.assertIsNotNone(outputs.hidden_states)
        self.assertEqual(len(outputs.hidden_states), config.vision_config.num_hidden_layers + 1)
        self.assertEqual(list(outputs.hidden_states[0].shape), [1, 5, config.vision_config.hidden_size])
        self.assertEqual(list(outputs.hidden_states[-1].shape), [1, 5, config.vision_config.hidden_size])

    def test_resize_tokens_embeddings(self):
        model = InternVLChatModel(self.get_config()).eval()
        old_input_embeddings = model.get_input_embeddings().weight.detach().clone()
        old_output_embeddings = model.get_output_embeddings().weight.detach().clone()

        model.resize_token_embeddings(205)

        self.assertEqual(model.config.vocab_size, 205)
        self.assertEqual(model.config.llm_config.vocab_size, 205)
        self.assertEqual(list(model.get_input_embeddings().weight.shape), [205, 16])
        self.assertEqual(list(model.get_output_embeddings().weight.shape), [205, 16])
        paddle.testing.assert_close(model.get_input_embeddings().weight[:200], old_input_embeddings)
        paddle.testing.assert_close(model.get_output_embeddings().weight[:200], old_output_embeddings)

    def test_resize_tokens_embeddings_keeps_tied_weights(self):
        config = self.get_config()
        llm_config = config.llm_config.to_dict()
        llm_config["tie_word_embeddings"] = True
        model = InternVLChatModel(self.get_config_with_llm_config(config, llm_config)).eval()

        model.resize_token_embeddings(205)

        self.assertEqual(list(model.get_output_embeddings().weight.shape), [205, 16])
        self.assertIs(model.get_output_embeddings().weight, model.get_input_embeddings().weight)

    def test_greedy_generate(self):
        model = InternVLChatModel(self.get_config()).eval()
        with paddle.no_grad():
            output_ids, _ = model.generate(**self.get_inputs(), max_new_tokens=2)
        self.assertEqual(list(output_ids.shape), [1, 2])

    def test_beam_search_generate(self):
        model = InternVLChatModel(self.get_config()).eval()
        with paddle.no_grad():
            output_ids, _ = model.generate(**self.get_inputs(), max_new_tokens=2, num_beams=2)
        self.assertEqual(list(output_ids.shape), [1, 2])

    def test_sample_generate(self):
        model = InternVLChatModel(self.get_config()).eval()
        with paddle.no_grad():
            output_ids, _ = model.generate(**self.get_inputs(), max_new_tokens=2, do_sample=True, top_k=10)
        self.assertEqual(list(output_ids.shape), [1, 2])

    def test_mismatching_image_tokens(self):
        model = InternVLChatModel(self.get_config()).eval()
        input_ids = paddle.to_tensor([[10, 151, 151, 12]], dtype="int64")
        pixel_values = paddle.randn([1, 3, 28, 28])
        with self.assertRaisesRegex(ValueError, "does not match"):
            model(input_ids=input_ids, pixel_values=pixel_values, use_cache=False)

    def get_gqa_config(self):
        # Two key-value groups, so fused qkv weights are interleaved per group.
        config = self.get_config()
        llm_config = config.llm_config.to_dict()
        llm_config.update({"num_attention_heads": 4, "num_key_value_heads": 2})
        return self.get_config_with_llm_config(config, llm_config)

    def test_text_config_and_conditional_generation_alias(self):
        from paddleformers.transformers import InternVLChatForConditionalGeneration

        config = self.get_config()
        # VL-SFT loads models through AutoModelForConditionalGeneration and syncs settings to `text_config`.
        self.assertIs(InternVLChatForConditionalGeneration, InternVLChatModel)
        self.assertIs(config.text_config, config.llm_config)
        self.assertNotIn("text_config", config.to_dict())

    def test_vision_attention_matches_eager(self):
        from paddleformers.transformers.internvl.modeling import InternAttention

        for qk_normalization in (False, True):
            vision_config = self.get_config().vision_config
            vision_config.qk_normalization = qk_normalization
            attention = InternAttention(vision_config).eval()
            hidden_states = paddle.randn([3, 5, vision_config.hidden_size])

            batch_size, seq_len, channels = hidden_states.shape
            qkv = attention.qkv(hidden_states).reshape(
                [batch_size, seq_len, 3, attention.num_heads, attention.head_dim]
            )
            q, k, v = paddle.unbind(qkv.transpose([2, 0, 3, 1, 4]), axis=0)
            if qk_normalization:
                q = attention.q_norm(q.transpose([0, 2, 1, 3]).flatten(-2, -1))
                q = q.reshape([batch_size, seq_len, attention.num_heads, attention.head_dim]).transpose([0, 2, 1, 3])
                k = attention.k_norm(k.transpose([0, 2, 1, 3]).flatten(-2, -1))
                k = k.reshape([batch_size, seq_len, attention.num_heads, attention.head_dim]).transpose([0, 2, 1, 3])
            weights = F.softmax(paddle.matmul(q * attention.scale, k.transpose([0, 1, 3, 2])), axis=-1)
            eager = paddle.matmul(weights, v).transpose([0, 2, 1, 3]).reshape([batch_size, seq_len, channels])
            with paddle.no_grad():
                paddle.testing.assert_close(attention(hidden_states), attention.proj(eager), atol=1e-5, rtol=1e-5)

    def test_backward_and_vision_recompute(self):
        inputs = self.get_inputs()
        labels = paddle.to_tensor([[-100, -100, 11, 12]], dtype="int64")
        results = []
        for recompute in (False, True):
            paddle.seed(7)
            config = self.get_config()
            if recompute:
                config.vision_config.recompute_granularity = "full"
                config.vision_config.recompute_method = "uniform"
                config.vision_config.recompute_num_layers = 1
            model = InternVLChatModel(config)
            model.train()
            loss = model(**inputs, labels=labels, use_cache=False).loss
            loss.backward()
            grads = {name: param.grad for name, param in model.named_parameters()}
            for prefix in ("vision_model.", "mlp1.", "language_model."):
                prefix_grads = [grad for name, grad in grads.items() if name.startswith(prefix)]
                self.assertTrue(prefix_grads and all(grad is not None for grad in prefix_grads), prefix)
            results.append((loss, grads))
        paddle.testing.assert_close(results[1][0], results[0][0], atol=0.0, rtol=0.0)
        for name, grad in results[0][1].items():
            paddle.testing.assert_close(results[1][1][name], grad, atol=1e-6, rtol=1e-6)

    def test_lora_target_modules_and_freeze_config(self):
        import re

        from paddleformers.cli.utils.llm_utils import get_lora_target_modules
        from paddleformers.cli.utils.mllm_utils import (
            freeze_model_parameters,
            get_multimodel_lora_target_modules,
        )

        model = InternVLChatModel(self.get_config())
        targets = get_lora_target_modules(model)
        linear_names = {name for name, layer in model.named_sublayers() if isinstance(layer, paddle.nn.Linear)}
        matched = {name for name, _ in model.named_sublayers() if any(re.fullmatch(t, name) for t in targets)}
        # Every Linear layer of the vision encoder, the projector and the language model, and nothing else.
        self.assertEqual(matched, linear_names - {"language_model.lm_head"})
        for target in targets:
            self.assertTrue(any(re.fullmatch(target, name) for name in linear_names), target)

        lora_targets = get_multimodel_lora_target_modules(model, targets, "freeze_vision freeze_aligner")
        self.assertEqual(lora_targets, [t for t in targets if t.startswith("language_model")])

        freeze_model_parameters(model, "freeze_vision freeze_aligner")
        for name, param in model.named_parameters():
            self.assertEqual(param.stop_gradient, not name.startswith("language_model"), name)

    def test_flex_checkpoint_save_load(self):
        paddle.seed(42)
        model = InternVLChatModel(self.get_gqa_config()).eval()
        inputs = self.get_inputs()
        with paddle.no_grad():
            expected = model(**inputs, use_cache=False).logits
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir, save_checkpoint_format="flex_checkpoint")
            reloaded = InternVLChatModel.from_pretrained(
                tmpdir, convert_from_hf=True, load_checkpoint_format="flex_checkpoint"
            ).eval()
            with paddle.no_grad():
                actual = reloaded(**inputs, use_cache=False).logits
        paddle.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def get_qwen2_config(self, img_context_token_id=151):
        # InternVL3: a Qwen2.5 language model, whose attention has q/k/v biases. Two key-value groups, so the
        # fused qkv weights and biases are interleaved per group.
        config = self.get_config()
        llm_config = config.llm_config.to_dict()
        for key in ("head_dim", "attention_bias"):
            llm_config.pop(key, None)
        llm_config.update(
            {
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
            }
        )
        config = self.get_config_with_llm_config(config, llm_config)
        config.img_context_token_id = img_context_token_id
        return config

    def test_qwen2_config_model_and_conversion_dispatch(self):
        from paddleformers.transformers import Qwen2Config, Qwen2ForCausalLMDeprecated

        config = self.get_qwen2_config()
        model = InternVLChatModel(config).eval()

        self.assertIsInstance(config.llm_config, Qwen2Config)
        self.assertIsInstance(model.language_model, Qwen2ForCausalLMDeprecated)

        mappings = InternVLChatModel._get_fuse_or_split_param_mappings(config)
        for name in ("weight", "bias"):
            self.assertIn(
                tuple(
                    f"language_model.model.layers.0.self_attn.{proj}_proj.{name}" for proj in ("q", "k", "v", "qkv")
                ),
                mappings,
            )
        # Qwen3 attention has no biases.
        self.assertFalse(
            any(
                key[0].endswith("q_proj.bias")
                for key in InternVLChatModel._get_fuse_or_split_param_mappings(self.get_config())
            )
        )
        aoa_statements = InternVLChatModel._gen_aoa_config(config)["aoa_statements"]
        self.assertTrue(
            any(
                "language_model.model.layers.$LAYER_ID.self_attn.q_proj.bias" in statement
                and "language_model.model.layers.$LAYER_ID.self_attn.qkv_proj.bias" in statement
                for statement in aoa_statements
            )
        )

        with paddle.no_grad():
            outputs = model(**self.get_inputs(), use_cache=False)
        self.assertEqual(list(outputs.logits.shape), [1, 4, 200])
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            reloaded_config = InternVLChatConfig.from_pretrained(tmpdir, local_files_only=True)
        self.assertIsInstance(reloaded_config.llm_config, Qwen2Config)

    def test_qwen2_hf_layout_checkpoint_load(self):
        from safetensors.numpy import load_file

        paddle.seed(42)
        model = InternVLChatModel(self.get_qwen2_config()).eval()
        # Biases are zero-initialized; randomize them so that a wrongly fused bias changes the logits.
        with paddle.no_grad():
            for name, param in model.named_parameters():
                if name.endswith("qkv_proj.bias"):
                    param.set_value(paddle.randn(param.shape))
        inputs = self.get_inputs()
        with paddle.no_grad():
            expected = model(**inputs, use_cache=False).logits
        with tempfile.TemporaryDirectory() as tmpdir:
            # The flex checkpoint is saved in the HF layout: split q/k/v and gate/up projections.
            model.save_pretrained(tmpdir, save_checkpoint_format="flex_checkpoint")
            saved_keys = {key for path in Path(tmpdir).glob("*.safetensors") for key in load_file(path)}
            self.assertIn("language_model.model.layers.0.self_attn.q_proj.bias", saved_keys)
            self.assertNotIn("language_model.model.layers.0.self_attn.qkv_proj.bias", saved_keys)
            for load_checkpoint_format in ("flex_checkpoint", ""):
                with self.subTest(load_checkpoint_format=load_checkpoint_format):
                    reloaded = InternVLChatModel.from_pretrained(
                        tmpdir, convert_from_hf=True, load_checkpoint_format=load_checkpoint_format
                    ).eval()
                    with paddle.no_grad():
                        actual = reloaded(**inputs, use_cache=False).logits
                    paddle.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_img_context_token_id_is_read_from_tokenizer_files(self):
        # HF checkpoints do not store the id in config.json and it differs between InternVL3 and InternVL3.5.
        config = self.get_qwen2_config(img_context_token_id=None)
        self.assertIsNone(InternVLChatConfig().img_context_token_id)
        model = InternVLChatModel(config).eval()
        self.assertIsNone(model.img_context_token_id)
        tokenizer_files = {
            "tokenizer_config.json": {
                "added_tokens_decoder": {"150": {"content": "<img>"}, "151": {"content": "<IMG_CONTEXT>"}}
            },
            "added_tokens.json": {"<img>": 150, "<IMG_CONTEXT>": 151},
        }
        for filename, content in tokenizer_files.items():
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmpdir:
                model.save_pretrained(tmpdir, save_checkpoint_format="")
                with open(os.path.join(tmpdir, filename), "w", encoding="utf-8") as tokenizer_file:
                    json.dump(content, tokenizer_file)
                reloaded = InternVLChatModel.from_pretrained(tmpdir, load_checkpoint_format="").eval()
                self.assertEqual(reloaded.img_context_token_id, 151)
                self.assertEqual(reloaded.config.img_context_token_id, 151)
                with paddle.no_grad():
                    outputs = reloaded(**self.get_inputs(), use_cache=False)
                self.assertEqual(list(outputs.logits.shape), [1, 4, 200])
                # The resolved id is saved with the model, so the tokenizer files are no longer needed.
                with tempfile.TemporaryDirectory() as resaved_dir:
                    reloaded.save_pretrained(resaved_dir, save_checkpoint_format="")
                    self.assertEqual(InternVLChatConfig.from_pretrained(resaved_dir).img_context_token_id, 151)

    def test_img_context_token_id_in_config_wins_over_tokenizer_files(self):
        model = InternVLChatModel(self.get_qwen2_config(img_context_token_id=151)).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir, save_checkpoint_format="")
            with open(os.path.join(tmpdir, "added_tokens.json"), "w", encoding="utf-8") as tokenizer_file:
                json.dump({"<IMG_CONTEXT>": 42}, tokenizer_file)
            reloaded = InternVLChatModel.from_pretrained(tmpdir, load_checkpoint_format="")
        self.assertEqual(reloaded.img_context_token_id, 151)

    def test_missing_img_context_token_id(self):
        model = InternVLChatModel(self.get_qwen2_config(img_context_token_id=None)).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            # No tokenizer files next to the weights: the id stays unset.
            model.save_pretrained(tmpdir, save_checkpoint_format="")
            reloaded = InternVLChatModel.from_pretrained(tmpdir, load_checkpoint_format="").eval()
        self.assertIsNone(reloaded.img_context_token_id)
        inputs = self.get_inputs()
        with paddle.no_grad():
            # Text-only inputs do not need it.
            reloaded(input_ids=inputs["input_ids"], use_cache=False)
            with self.assertRaisesRegex(ValueError, "img_context_token_id"):
                reloaded(**inputs, use_cache=False)
            with self.assertRaisesRegex(ValueError, "img_context_token_id"):
                reloaded.generate(**inputs, max_new_tokens=2, num_beams=2)
            # Set it the way the upstream `chat()` does.
            reloaded.img_context_token_id = 151
            self.assertEqual(reloaded.config.img_context_token_id, 151)
            outputs = reloaded(**inputs, use_cache=False)
        self.assertEqual(list(outputs.logits.shape), [1, 4, 200])

    def test_auto_model_mapping_resolves_full_class_name(self):
        from paddleformers.transformers import AutoModel
        from paddleformers.transformers.auto.configuration import MODEL_NAMES_MAPPING
        from paddleformers.transformers.auto.modeling import MODEL_MAPPING

        # The fallback used when `architectures` is missing looks the class up by this exact name.
        self.assertEqual(MODEL_NAMES_MAPPING["internvl_chat"], "InternVLChatModel")
        self.assertIs(MODEL_MAPPING[InternVLChatConfig], InternVLChatModel)

        model = InternVLChatModel(self.get_qwen2_config()).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir, save_checkpoint_format="")
            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path, encoding="utf-8") as config_file:
                config_dict = json.load(config_file)
            config_dict.pop("architectures", None)
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(config_dict, config_file)
            reloaded = AutoModel.from_pretrained(tmpdir, load_checkpoint_format="")
        self.assertIsInstance(reloaded, InternVLChatModel)

    def get_multi_token_config(self):
        # 56x56 tiles: 4x4 patches, 4 visual tokens per tile after pixel shuffle.
        config = self.get_qwen2_config()
        vision_config = config.vision_config.to_dict()
        vision_config["image_size"] = 56
        return InternVLChatConfig(
            vision_config=vision_config,
            llm_config=config.llm_config.to_dict(),
            force_image_size=56,
            downsample_ratio=0.5,
            ps_version="v2",
            img_context_token_id=151,
        )

    def test_pixel_shuffle_token_order(self):
        model = InternVLChatModel(self.get_multi_token_config()).eval()
        x = paddle.arange(4 * 4 * 2, dtype="float32").reshape([1, 4, 4, 2])
        source = x.numpy()[0]
        for ps_version in ("v2", "v1"):
            model.ps_version = ps_version
            actual = model.pixel_shuffle(x, scale_factor=0.5).numpy()[0]
            self.assertEqual(actual.shape, (2, 2, 8))
            for row in range(2):
                for col in range(2):
                    # Each output token stacks one 2x2 block of patches; v1 keeps the two block axes swapped.
                    expected = [source[2 * row + i, 2 * col + j] for i in range(2) for j in range(2)]
                    token = actual[row, col] if ps_version == "v2" else actual[col, row]
                    self.assertEqual(token.tolist(), [value for patch in expected for value in patch.tolist()])

    def test_merge_visual_embeds_fills_context_tokens_in_order(self):
        model = InternVLChatModel(self.get_multi_token_config()).eval()
        self.assertEqual(model.num_image_token, 4)
        # Sample 0 holds two tiles, sample 1 one tile and padding.
        input_ids = paddle.to_tensor(
            [[10] + [151] * 8 + [11, 12], [13] + [151] * 4 + [14] + [1] * 5],
            dtype="int64",
        )
        vit_embeds = paddle.arange(3 * 4 * 16, dtype="float32").reshape([3, 4, 16]) + 1.0
        merged = model._merge_visual_embeds(input_ids, paddle.zeros([2, 11, 16]), vit_embeds).numpy()
        rows = vit_embeds.reshape([12, 16]).numpy()
        context_positions = [(0, position) for position in range(1, 9)] + [(1, position) for position in range(1, 5)]
        for row, (sample, position) in zip(rows, context_positions):
            self.assertEqual(merged[sample, position].tolist(), row.tolist())
        merged[tuple(zip(*context_positions))] = 0.0
        self.assertEqual(float(abs(merged).max()), 0.0)

    def test_batch_with_different_tile_counts_matches_per_sample_forward(self):
        paddle.seed(7)
        model = InternVLChatModel(self.get_multi_token_config()).eval()
        pixel_values = paddle.randn([3, 3, 56, 56])
        first_ids = [10] + [151] * 8 + [11, 12]
        second_ids = [13] + [151] * 4 + [14]
        padding = len(first_ids) - len(second_ids)
        input_ids = paddle.to_tensor([first_ids, second_ids + [1] * padding], dtype="int64")
        attention_mask = paddle.to_tensor([[1] * len(first_ids), [1] * len(second_ids) + [0] * padding], dtype="int64")
        with paddle.no_grad():
            batch_logits = model(
                input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, use_cache=False
            ).logits
            first_logits = model(
                input_ids=paddle.to_tensor([first_ids], dtype="int64"), pixel_values=pixel_values[:2], use_cache=False
            ).logits
            second_logits = model(
                input_ids=paddle.to_tensor([second_ids], dtype="int64"), pixel_values=pixel_values[2:], use_cache=False
            ).logits
            # The comparison only means something if a sample given another sample's tile comes out differently.
            swapped_logits = model(
                input_ids=paddle.to_tensor([second_ids], dtype="int64"), pixel_values=pixel_values[:1], use_cache=False
            ).logits
        paddle.testing.assert_close(batch_logits[0:1], first_logits, atol=1e-5, rtol=1e-5)
        paddle.testing.assert_close(batch_logits[1:2, : len(second_ids)], second_logits, atol=1e-5, rtol=1e-5)
        self.assertGreater(float((swapped_logits - second_logits).abs().max()), 1e-3)

    def test_visual_features_are_expanded_per_sample_for_generation(self):
        model = InternVLChatModel(self.get_multi_token_config()).eval()
        input_ids = paddle.to_tensor(
            [[10] + [151] * 8 + [11, 12], [13] + [151] * 4 + [14] + [1] * 5],
            dtype="int64",
        )
        visual_features = paddle.arange(3, dtype="float32").reshape([3, 1, 1]).expand([3, 4, 16])
        expanded = model._expand_visual_features_for_generation(visual_features, input_ids, expand_size=2)
        # `input_ids` are repeated per sample ([s0, s0, s1, s1]); the tiles have to follow the same order.
        self.assertEqual(expanded[:, 0, 0].numpy().tolist(), [0.0, 1.0, 0.0, 1.0, 2.0, 2.0])
        with paddle.no_grad():
            output_ids, _ = model.generate(
                input_ids=input_ids,
                attention_mask=(input_ids != 1).astype("int64"),
                pixel_values=paddle.randn([3, 3, 56, 56]),
                max_new_tokens=2,
                num_beams=2,
            )
        self.assertEqual(list(output_ids.shape), [2, 2])

    def test_image_flags_all_zero_is_text_only(self):
        # Upstream feeds a text-only sample as a dummy image with `image_flags` 0 and no <IMG_CONTEXT> token.
        model = InternVLChatModel(self.get_qwen2_config()).eval()
        input_ids = paddle.to_tensor([[10, 11, 12, 13]], dtype="int64")
        dummy = {"pixel_values": paddle.zeros([1, 3, 28, 28]), "image_flags": paddle.zeros([1, 1], dtype="int64")}
        with paddle.no_grad():
            expected = model(input_ids=input_ids, use_cache=False).logits
            actual = model(input_ids=input_ids, use_cache=False, **dummy).logits
            expected_ids, _ = model.generate(input_ids=input_ids, max_new_tokens=2)
            for generate_kwargs in ({}, {"num_beams": 2}):
                output_ids, _ = model.generate(input_ids=input_ids, max_new_tokens=2, **dummy, **generate_kwargs)
                self.assertEqual(list(output_ids.shape), [1, 2])
            actual_ids, _ = model.generate(input_ids=input_ids, max_new_tokens=2, **dummy)
            # An image that is kept still needs its <IMG_CONTEXT> tokens.
            with self.assertRaisesRegex(ValueError, "No <IMG_CONTEXT> token"):
                model(input_ids=input_ids, pixel_values=dummy["pixel_values"], use_cache=False)
        paddle.testing.assert_close(actual, expected)
        self.assertEqual(actual_ids.tolist(), expected_ids.tolist())

    def test_vision_model_save_load(self):
        # The vision tower is exported on its own, so it has to round-trip in both checkpoint formats.
        paddle.seed(11)
        model = InternVisionModel(self.get_config().vision_config).eval()
        pixel_values = paddle.randn([1, 3, 28, 28])
        with paddle.no_grad():
            expected = model(pixel_values=pixel_values).last_hidden_state
        for checkpoint_format in ("flex_checkpoint", ""):
            with self.subTest(checkpoint_format=checkpoint_format), tempfile.TemporaryDirectory() as tmpdir:
                model.save_pretrained(tmpdir, save_checkpoint_format=checkpoint_format)
                reloaded = InternVisionModel.from_pretrained(tmpdir, load_checkpoint_format=checkpoint_format).eval()
                with paddle.no_grad():
                    actual = reloaded(pixel_values=pixel_values).last_hidden_state
                paddle.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_generation_eos_is_read_from_tokenizer_files(self):
        # InternVL3: `llm_config.eos_token_id` is <|endoftext|>, but a chat turn ends with the tokenizer's eos.
        model = InternVLChatModel(self.get_qwen2_config()).eval()
        self.assertEqual(model.generation_config.eos_token_id, 2)
        tokenizer_config = {
            "eos_token": "<|im_end|>",
            "added_tokens_decoder": {"150": {"content": "<|im_end|>"}, "151": {"content": "<IMG_CONTEXT>"}},
        }
        for checkpoint_format in ("flex_checkpoint", ""):
            with self.subTest(checkpoint_format=checkpoint_format), tempfile.TemporaryDirectory() as tmpdir:
                model.save_pretrained(tmpdir, save_checkpoint_format=checkpoint_format)
                with open(os.path.join(tmpdir, "tokenizer_config.json"), "w", encoding="utf-8") as tokenizer_file:
                    json.dump(tokenizer_config, tokenizer_file)
                reloaded = InternVLChatModel.from_pretrained(tmpdir, load_checkpoint_format=checkpoint_format).eval()
                self.assertEqual(reloaded.generation_config.eos_token_id, 150)
                self.assertEqual(reloaded.config.eos_token_id, 2)
                with paddle.no_grad():
                    reloaded.generate(**self.get_inputs(), max_new_tokens=2)
                # `generate` must not fall back to the eos of the model config.
                self.assertEqual(reloaded.generation_config.eos_token_id, 150)
                # Saved with the model: reloading without tokenizer files keeps it.
                with tempfile.TemporaryDirectory() as resaved_dir:
                    reloaded.save_pretrained(resaved_dir, save_checkpoint_format=checkpoint_format)
                    resaved = InternVLChatModel.from_pretrained(resaved_dir, load_checkpoint_format=checkpoint_format)
                self.assertEqual(resaved.generation_config.eos_token_id, 150)

    def test_generation_eos_in_generation_config_wins_over_tokenizer_files(self):
        model = InternVLChatModel(self.get_qwen2_config()).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            with open(os.path.join(tmpdir, "tokenizer_config.json"), "w", encoding="utf-8") as tokenizer_file:
                json.dump({"eos_token": "<|im_end|>", "added_tokens_decoder": {"150": "<|im_end|>"}}, tokenizer_file)
            with open(os.path.join(tmpdir, "generation_config.json"), "w", encoding="utf-8") as generation_file:
                json.dump({"eos_token_id": 7}, generation_file)
            reloaded = InternVLChatModel.from_pretrained(tmpdir)
        self.assertEqual(reloaded.generation_config.eos_token_id, 7)

    def test_generation_eos_unchanged_without_tokenizer_files(self):
        model = InternVLChatModel(self.get_qwen2_config()).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            reloaded = InternVLChatModel.from_pretrained(tmpdir)
        self.assertEqual(reloaded.generation_config.eos_token_id, 2)
        self.assertTrue(reloaded.generation_config._from_model_config)


if __name__ == "__main__":
    unittest.main()
