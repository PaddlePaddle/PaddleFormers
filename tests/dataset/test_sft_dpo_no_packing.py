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
from types import SimpleNamespace

from paddleformers.datasets.DPODataset import IteratorDPODataset
from paddleformers.datasets.SFTDataset import IteratorSFTDataset


class _CharTokenizer:
    """Minimal character-level tokenizer for CPU-only dataset tests."""

    eos_token_id = 1
    chat_template = "unused"
    special_tokens_map = SimpleNamespace()

    def convert_tokens_to_ids(self, tokens):
        return [ord(t[0]) for t in tokens]

    def tokenize(self, text):
        return list(text)

    def encode_chat_inputs(self, example, **kwargs):
        ids = [[ord(c) for c in m["content"]] for m in example["messages"] if m["role"] != "system"]
        return [[ids[i], ids[i + 1]] for i in range(0, len(ids), 2)]


class TestNoPackingIteration(unittest.TestCase):
    def _build_dataset(self, cls, rows, tmpdir, filename):
        path = os.path.join(tmpdir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in rows))
        return cls(
            tokenizer=_CharTokenizer(),
            max_seq_len=64,
            template_backend="jinja",
            task_group=path,
            task_group_prob="1.0",
            sub_dataset_type="erniekit",
            random_seed=0,
            random_shuffle=False,
            num_samples_each_epoch=100,
            mix_strategy="concat",
            packing=False,
            is_valid=True,
        )

    def test_sft_no_packing_does_not_duplicate_last_sample(self):
        rows = [{"src": [f"q{i}"], "tgt": [f"a{i}"]} for i in range(3)]
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = self._build_dataset(IteratorSFTDataset, rows, tmpdir, "sft.jsonl")
            batches = list(dataset)

        self.assertEqual(len(batches), 3)
        decoded = ["".join(chr(i) for i in batch[0].token_ids if i > 1) for batch in batches]
        self.assertEqual(decoded, ["<q0a0", "<q1a1", "<q2a2"])

    def test_dpo_no_packing_does_not_duplicate_last_sample(self):
        rows = [{"src": [f"q{i}"], "tgt": [], "response": [[f"c{i}"], [f"r{i}"]], "sort": [1, 0]} for i in range(3)]
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = self._build_dataset(IteratorDPODataset, rows, tmpdir, "dpo.jsonl")
            batches = list(dataset)

        self.assertEqual(len(batches), 3)
        decoded = ["".join(chr(i) for i in batch[0].token_ids if i > 1) for batch in batches]
        self.assertEqual(decoded, ["q0c00r0", "q1c11r1", "q2c22r2"])

    def test_single_sample_no_packing(self):
        sft_rows = [{"src": ["q0"], "tgt": ["a0"]}]
        dpo_rows = [{"src": ["q0"], "tgt": [], "response": [["c0"], ["r0"]], "sort": [1, 0]}]
        with tempfile.TemporaryDirectory() as tmpdir:
            sft_batches = list(self._build_dataset(IteratorSFTDataset, sft_rows, tmpdir, "sft_single.jsonl"))
            dpo_batches = list(self._build_dataset(IteratorDPODataset, dpo_rows, tmpdir, "dpo_single.jsonl"))

        self.assertEqual(len(sft_batches), 1)
        self.assertEqual(len(dpo_batches), 1)
