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
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from paddleformers.transformers.molmo.modeling import MolmoForCausalLM
from tests.transformers.molmo.test_modeling import MolmoModelTester


class MolmoTiedCheckpointTest(unittest.TestCase):
    def test_tied_flex_export_discards_output_head_alias(self):
        for optional_embeddings in (False, True):
            with self.subTest(optional_embeddings=optional_embeddings):
                config = MolmoModelTester(self).get_config(with_vision=True)
                config.additional_vocab_size = 2 if optional_embeddings else 0
                config.image_padding_embed = "pad_and_partial_pad" if optional_embeddings else None
                config.tie_word_embeddings = True
                config.fuse_rms_norm = False
                config.weight_tying = True
                model = MolmoForCausalLM(config).eval()
                self.assertIn("lm_head.weight -> _", model._gen_inv_aoa_config(config)["aoa_statements"])
                with tempfile.TemporaryDirectory() as directory:
                    model.save_pretrained(directory, save_checkpoint_format="flex_checkpoint")
                    exported = {}
                    for shard in Path(directory).glob("*.safetensors"):
                        exported.update(load_file(shard))
                    self.assertTrue(exported)
                    self.assertFalse(any("lm_head" in name for name in exported))
                    restored = MolmoForCausalLM.from_pretrained(
                        directory, load_checkpoint_format="flex_checkpoint"
                    ).eval()
                    self.assertEqual(set(restored.state_dict()), set(model.state_dict()))
                    for name, value in model.state_dict().items():
                        np.testing.assert_array_equal(restored.state_dict()[name].numpy(), value.numpy(), err_msg=name)
