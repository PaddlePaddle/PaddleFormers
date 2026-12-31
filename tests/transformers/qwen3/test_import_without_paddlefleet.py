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

import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class TestQwen3ImportWithoutPaddleFleet(unittest.TestCase):
    def test_qwen3_import_and_forward_without_paddlefleet(self):
        """Qwen3 modeling should remain importable and runnable via AutoModel when paddlefleet is unavailable."""
        script = textwrap.dedent("""
            import sys

            sys.modules["paddlefleet"] = None  # simulate paddlefleet not installed

            from paddleformers.utils.import_utils import is_paddlefleet_available

            assert not is_paddlefleet_available()
            try:
                import paddleformers.transformers.gpt_provider  # noqa: F401
            except ImportError:
                pass
            else:
                raise AssertionError("gpt_provider should still raise ImportError without paddlefleet")

            import paddle
            from paddleformers.transformers import (
                AutoModelForCausalLM,
                Qwen3Config,
                Qwen3ForCausalLM,
                Qwen3ForCausalLMDeprecated,
                Qwen3ForCausalLMPipe,
                Qwen3ForCausalLMPipeDeprecated,
                Qwen3Model,
            )

            assert Qwen3ForCausalLM is Qwen3ForCausalLMDeprecated
            assert Qwen3ForCausalLMPipe is Qwen3ForCausalLMPipeDeprecated
            assert Qwen3Model is not None

            config = Qwen3Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=32,
                architectures=["Qwen3ForCausalLM"],
                attn_implementation="eager",
                fuse_rms_norm=False,
            )
            model = AutoModelForCausalLM.from_config(config)
            model.eval()
            assert isinstance(model, Qwen3ForCausalLMDeprecated)

            input_ids = paddle.randint(0, 64, shape=[1, 4], dtype="int64")
            outputs = model(input_ids=input_ids, return_dict=True)
            assert list(outputs.logits.shape) == [1, 4, 64]
            """)
        repo_root = str(Path(__file__).resolve().parents[3])
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [repo_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=repo_root, env=env, capture_output=True, text=True, timeout=300
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
