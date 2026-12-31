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

import unittest

from parameterized import parameterized

from paddleformers.datasets.SFTDataset import BaseSFTDataset
from paddleformers.datasets.template.grounding_plugin import get_grounding_plugin
from paddleformers.datasets.template.mm_plugin import get_mm_plugin

BOS, EOS = 1, 2
SRC_LEN, TGT_LEN = 29, 21  # per turn


class _Tokenizer:
    eos_token_id = EOS

    def tokenize(self, text):
        return [text]

    def convert_tokens_to_ids(self, tokens):
        return [EOS for _ in tokens]


class _Template:
    """Two-turn conversation of fixed length, one-token suffix (like qwen3_nothink's '<|im_end|>\\n')."""

    suffix = ["</s>"]
    chat_sep = ""
    efficient_eos = True
    auto_add_bos = True
    mm_plugin = get_mm_plugin(name="base")
    grounding_plugin = get_grounding_plugin(name="base")

    def encode_multiturn(self, tokenizer, messages, system=None, tools=None):
        return [([10] * SRC_LEN, [11] * TGT_LEN), ([20] * SRC_LEN, [21] * TGT_LEN)]


def _make_dataset(max_seq_len):
    ds = BaseSFTDataset.__new__(BaseSFTDataset)
    ds.tokenizer = _Tokenizer()
    ds.processor = None
    ds.template = _Template()
    ds.template_backend = "custom"
    ds.use_template = True
    ds.efficient_eos = True
    ds.auto_add_bos = True
    ds.begin_token_id = BOS
    ds.sep_token_len = 0
    ds.split_multi_turn = False
    ds.encode_one_turn = True
    ds.truncation_strategy = "oral"
    ds.max_seq_len = max_seq_len
    ds.placeholder_tokens = []
    ds.enable_dataset_debug = False
    ds.dtype = None
    # suffix (1 token) + bos (1 token), as computed in BaseSFTDataset.__init__
    ds.num_reserved_tokens_for_each_dialog = 2
    return ds


EXAMPLE = {
    "messages": [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ],
    "label": [1, 1],
}


class OralTruncationTest(unittest.TestCase):
    @parameterized.expand([(100,), (99,), (90,), (82,)])
    def test_multi_turn_sample_is_truncated_not_dropped(self, max_seq_len):
        # The last turn fits; the earlier turn's answer must be truncated so that the whole sample,
        # including the reserved bos and eos suffix, fits in max_seq_len.
        ds = _make_dataset(max_seq_len)
        sequence = ds._process_sft_sequence(dict(EXAMPLE, messages=list(EXAMPLE["messages"])), 1)
        self.assertIsNotNone(sequence)
        self.assertLessEqual(len(sequence.token_ids), max_seq_len)
        self.assertEqual(len(sequence.token_ids), len(sequence.labels))
        self.assertEqual(sequence.token_ids[0], BOS)
        self.assertEqual(sequence.token_ids[-1], EOS)
        # both turns are kept; only the first answer is shortened
        self.assertEqual(sequence.token_ids.count(10), SRC_LEN)
        self.assertEqual(sequence.token_ids.count(21), TGT_LEN)
        self.assertEqual(sequence.token_ids.count(11), max_seq_len - 2 - 2 * SRC_LEN - TGT_LEN)

    def test_sample_that_fits_is_unchanged(self):
        ds = _make_dataset(200)
        sequence = ds._process_sft_sequence(dict(EXAMPLE, messages=list(EXAMPLE["messages"])), 1)
        self.assertEqual(len(sequence.token_ids), 2 * (SRC_LEN + TGT_LEN) + 2)


if __name__ == "__main__":
    unittest.main()
