# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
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
import unittest
from tempfile import TemporaryDirectory

import ml_dtypes
import numpy as np
from parameterized import parameterized
from safetensors.numpy import load_file, save_file

from paddleformers.mergekit import MergeConfig, MergeModel
from paddleformers.peft import LoRAConfig
from paddleformers.transformers import AutoModelForCausalLM, PaddleOCRVLConfig
from paddleformers.utils import device_guard
from tests.testing_utils import require_package


class TestMergeModel(unittest.TestCase):
    def test_lora_export_preserves_weight_order(self):
        with TemporaryDirectory() as tempdir, device_guard("cpu"):
            base_path = os.path.join(tempdir, "base")
            lora_path = os.path.join(tempdir, "lora")
            output_path = os.path.join(tempdir, "merged")
            os.makedirs(base_path)
            os.makedirs(lora_path)
            PaddleOCRVLConfig(rope_scaling={"type": "default", "mrope_section": [16, 24, 24]}).save_pretrained(
                base_path
            )

            target = "model.layers.0.self_attn.q_proj"
            weight_key = target + ".weight"
            other_key = "model.layers.0.self_attn.k_proj.weight"
            weight = np.arange(12, dtype=np.float32).reshape(3, 4).astype(ml_dtypes.bfloat16)
            other_weight = np.arange(8, dtype=np.float32).reshape(2, 4).astype(ml_dtypes.bfloat16)
            save_file({weight_key: weight, other_key: other_weight}, os.path.join(base_path, "model.safetensors"))

            lora_a = np.arange(8, dtype=np.float32).reshape(4, 2) / 8
            lora_b = np.arange(6, dtype=np.float32).reshape(2, 3) / 4
            adapter = {target + ".lora_A": lora_a, target + ".lora_B": lora_b}
            LoRAConfig(r=2, lora_alpha=2, target_modules=[".*q_proj.*"]).save_pretrained(lora_path)
            save_file(adapter, os.path.join(lora_path, "peft_model.safetensors"))
            with open(os.path.join(lora_path, "peft_model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {key: "peft_model.safetensors" for key in adapter}}, f)

            merge_config = MergeConfig(
                base_model_path=base_path,
                lora_model_path=lora_path,
                output_path=output_path,
                convert_from_hf=True,
                save_safetensors=True,
                n_process=1,
            )
            MergeModel(merge_config).merge_model()

            with open(os.path.join(output_path, "model.safetensors.index.json")) as f:
                index = json.load(f)
            merged = load_file(os.path.join(output_path, index["weight_map"][weight_key]))
            expected = (weight.astype(np.float32) + (lora_a @ lora_b).T).astype(ml_dtypes.bfloat16)
            np.testing.assert_array_equal(merged[weight_key], expected)
            np.testing.assert_array_equal(merged[other_key], other_weight)

    @parameterized.expand([("slerp",), ("della",), ("dare_linear",), ("ties",)])
    def test_merge_model_np(self, merge_method):
        with TemporaryDirectory() as tempdir:
            model = AutoModelForCausalLM.from_pretrained(
                "PaddleFormers/tiny-random-qwen3", convert_from_hf=True, dtype="bfloat16", load_checkpoint_format=""
            )
            pd_path = os.path.join(tempdir, "pd_model")
            model.save_pretrained(pd_path, save_safetensors=False, save_checkpoint_format="")
            safe_path = os.path.join(tempdir, "safe_model")
            model.save_pretrained(
                safe_path, safe_serialization="safetensors", save_safetensors=False, save_checkpoint_format=""
            )

            # test mix
            merge_config = MergeConfig(
                merge_method=merge_method, model_path_list=[safe_path, pd_path], output_path=tempdir
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

            # test mix with base model
            merge_config = MergeConfig(
                merge_method=merge_method,
                model_path_list=[safe_path, pd_path],
                output_path=tempdir,
                base_model_path=safe_path,
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

            # test safetensor only
            merge_config = MergeConfig(
                merge_method=merge_method, model_path_list=[safe_path, safe_path], output_path=tempdir, n_process=2
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

            # test safetensor only with base model
            merge_config = MergeConfig(
                merge_method=merge_method,
                model_path_list=[safe_path, safe_path],
                output_path=tempdir,
                n_process=2,
                base_model_path=safe_path,
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

    @parameterized.expand([("slerp",), ("della",), ("dare_linear",), ("ties",)])
    def test_merge_model_pd(self, merge_method):
        with TemporaryDirectory() as tempdir:
            model = AutoModelForCausalLM.from_pretrained(
                "PaddleFormers/tiny-random-qwen3", convert_from_hf=True, dtype="bfloat16", load_checkpoint_format=""
            )
            pd_path = os.path.join(tempdir, "pd_model")
            model.save_pretrained(pd_path, save_safetensors=False, save_checkpoint_format="")
            safe_path = os.path.join(tempdir, "safe_model")
            model.save_pretrained(
                safe_path, safe_serialization="safetensors", save_safetensors=False, save_checkpoint_format=""
            )

            # test mix
            merge_config = MergeConfig(
                merge_method=merge_method, model_path_list=[safe_path, pd_path], output_path=tempdir, tensor_type="pd"
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

            # test mix with base model
            merge_config = MergeConfig(
                merge_method=merge_method,
                model_path_list=[safe_path, pd_path],
                output_path=tempdir,
                base_model_path=safe_path,
                tensor_type="pd",
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

            # test safetensor only
            merge_config = MergeConfig(
                merge_method=merge_method,
                model_path_list=[safe_path, safe_path],
                output_path=tempdir,
                tensor_type="pd",
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

            # test safetensor only with base model
            merge_config = MergeConfig(
                merge_method=merge_method,
                model_path_list=[safe_path, safe_path],
                output_path=tempdir,
                tensor_type="pd",
                base_model_path=safe_path,
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

    @require_package("transformers", "torch")
    def test_fuse_qkv_lora_merge_torch(self):
        with TemporaryDirectory() as tempdir:
            # create torch model
            from transformers import Qwen3Config, Qwen3ForCausalLM

            torch_model_path = os.path.join(tempdir, "torch_model")
            config = Qwen3Config(
                hidden_size=16,
                intermediate_size=1120,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
            model = Qwen3ForCausalLM(config)
            model.save_pretrained(torch_model_path)

            # load torch base model with fc(fused qkv/ffn)
            from paddleformers.transformers import Qwen3Config, Qwen3ForCausalLM

            model_config = Qwen3Config.from_pretrained(torch_model_path)
            fused_base_model = Qwen3ForCausalLM.from_pretrained(
                torch_model_path,
                config=model_config,
                convert_from_hf=True,
                dtype="float32",
                load_checkpoint_format="flex_checkpoint",
            )

            # create lora model
            from paddleformers.cli.utils import get_lora_target_modules
            from paddleformers.peft import LoRAConfig, LoRAModel

            target_modules = get_lora_target_modules(fused_base_model)
            lora_config = LoRAConfig(
                target_modules=target_modules,
                r=8,
                lora_alpha=4,
            )
            lora_model = LoRAModel(fused_base_model, lora_config)
            lora_model_path = os.path.join(tempdir, "lora_model")
            lora_model.save_pretrained(lora_model_path, save_checkpoint_format="flex_checkpoint")

            # merge fused lora model
            from paddleformers.mergekit import MergeConfig, MergeModel

            output_path = os.path.join(tempdir, "merged_model")
            merge_config = MergeConfig(
                base_model_path=torch_model_path,
                lora_model_path=lora_model_path,
                output_path=output_path,
                convert_from_hf=True,
                save_safetensors=True,
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

    def test_fuse_moe_lora_merge(self):
        with TemporaryDirectory() as tempdir:
            from paddleformers.peft import LoRAConfig, LoRAModel
            from paddleformers.transformers import (
                Qwen3VLMoeForConditionalGenerationDeprecated as Qwen3VLMoeForConditionalGeneration,
            )

            model_path = os.path.join(tempdir, "model")
            lora_config = LoRAConfig(
                target_modules=[
                    ".*qkv_proj.*",
                    "model.language_model.*mlp.experts",
                ],
                r=4,
                lora_alpha=8,
            )
            model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                "PaddleFormers/tiny-random-qwen3vlmoev2",
                dtype="float32",
                load_checkpoint_format="flex_checkpoint",
            )
            model.save_pretrained(model_path)
            lora_model = LoRAModel(model, lora_config)
            lora_model_path = os.path.join(tempdir, "lora_model")
            lora_model.save_pretrained(lora_model_path, save_checkpoint_format="flex_checkpoint")

            # merge lora model
            from paddleformers.mergekit import MergeConfig, MergeModel

            output_path = os.path.join(tempdir, "merged_model")
            merge_config = MergeConfig(
                base_model_path=model_path,
                lora_model_path=lora_model_path,
                output_path=output_path,
                convert_from_hf=True,
                save_safetensors=True,
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()

    def test_qdq_lora_merge(self):
        with TemporaryDirectory() as tempdir:
            import paddle.distributed as dist
            from paddle.distributed import fleet

            # init fleet
            dist.init_parallel_env()
            fleet.init(is_collective=True)
            # create base model
            from paddleformers.transformers import Qwen3Config, Qwen3ForCausalLM
            from paddleformers.transformers.configuration_utils import (
                QuantizationConfig,
            )

            base_model_path = os.path.join(tempdir, "base_model")

            model_config = Qwen3Config(
                hidden_size=64,
                intermediate_size=640,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                torch_dtype="bfloat16",
            )
            base_model = Qwen3ForCausalLM(model_config)
            base_model.save_pretrained(base_model_path)
            # save base model with bfloat16
            base_model = Qwen3ForCausalLM.from_pretrained(
                base_model_path,
                config=model_config,
                convert_from_hf=True,
                dtype="bfloat16",
                load_checkpoint_format="flex_checkpoint",
            )

            quantization_config = {
                "ignore_modules": [".*out_linear.*"],
                "quantization_linear_list": [
                    "model.layers.0.self_attn.qkv_proj",
                    "model.layers.0.self_attn.o_proj",
                    "model.layers.0.mlp.up_gate_proj",
                    "model.layers.0.mlp.down_proj",
                    "model.layers.1.self_attn.qkv_proj",
                    "model.layers.1.self_attn.o_proj",
                    "model.layers.1.mlp.up_gate_proj",
                    "model.layers.1.mlp.down_proj",
                ],
                "weight_quantize_algo": {"weight_only_int8": [".*mlp.*", ".*self_attn.*"]},
            }
            quantization_config = QuantizationConfig.from_dict(quantization_config)
            base_model.config.quantization_config = quantization_config
            base_model.save_pretrained(base_model_path)

            # create lora model
            from paddleformers.cli.utils import get_lora_target_modules
            from paddleformers.peft import LoRAConfig, LoRAModel

            target_modules = get_lora_target_modules(base_model)
            lora_config = LoRAConfig(
                target_modules=target_modules,
                r=8,
                lora_alpha=4,
            )
            lora_model = LoRAModel(base_model, lora_config)
            lora_model_path = os.path.join(tempdir, "lora_model")
            lora_model.save_pretrained(lora_model_path, save_checkpoint_format="flex_checkpoint")

            # merge lora model with qdq base model
            from paddleformers.mergekit import MergeConfig, MergeModel

            output_path = os.path.join(tempdir, "merged_model")
            merge_config = MergeConfig(
                base_model_path=base_model_path,
                lora_model_path=lora_model_path,
                output_path=output_path,
                convert_from_hf=True,
                save_safetensors=True,
                merge_with_qdq_base_model=True,
            )
            mergekit = MergeModel(merge_config)
            mergekit.merge_model()
