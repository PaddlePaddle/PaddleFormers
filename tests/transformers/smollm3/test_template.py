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

import copy
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from transformers.utils.chat_template_utils import _compile_jinja_template

from paddleformers.datasets.SFTDataset import BaseSFTDataset
from paddleformers.datasets.template.template import TEMPLATES


class CharacterTokenizer:
    """Keep template tests independent of the downloaded 17 MB tokenizer."""

    eos_token = "<|im_end|>"
    eos_token_id = 1
    bos_token_id = 3
    special_tokens_map = {}
    special = {"<|im_end|>": 1, "<|im_start|>": 2}

    def __init__(self):
        path = Path(__file__).resolve().parents[2] / "fixtures/smollm3/chat_template.jinja"
        self.chat_template = path.read_text()

    def tokenize(self, text):
        return [
            piece
            for token in re.split(r"(<\|[^>]+\|>)", text)
            for piece in ([token] if token in self.special else list(token))
        ]

    def convert_tokens_to_ids(self, tokens):
        def convert(token):
            return self.special.get(token, 1000 + ord(token) if len(token) == 1 else None)

        return [convert(token) for token in tokens] if isinstance(tokens, list) else convert(tokens)

    def encode(self, text, add_special_tokens=False):
        return self.convert_tokens_to_ids(self.tokenize(text))


class SmolLM3TemplateTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.template = copy.deepcopy(TEMPLATES["smollm3"])
        self.template._get_today = lambda: "07 December 2026"
        self.messages = [{"role": "user", "content": "What is 12 + 30?"}, {"role": "assistant", "content": "42"}]

    def render(self, messages, system, add_generation_prompt=False):
        history = [{"role": "system", "content": system}] + messages if system else messages
        return _compile_jinja_template(self.tokenizer.chat_template).render(
            messages=history,
            enable_thinking=True,
            strftime_now=lambda fmt: "07 December 2026",
            add_generation_prompt=add_generation_prompt,
        )

    def test_official_thinking_and_non_thinking_prompts(self):
        for system in (None, "/think", "/no_think", "/system_override /no_think Be concise."):
            with self.subTest(system=system):
                pairs = self.template.encode_multiturn(self.tokenizer, self.messages, system=system)
                prompt = self.render(self.messages[:1], system, add_generation_prompt=True)
                full = self.render(self.messages, system)
                self.assertEqual(pairs[0][0], self.tokenizer.encode(prompt))
                self.assertEqual(pairs[0][0] + pairs[0][1], self.tokenizer.encode(full))

    def test_multiturn_has_one_system_header(self):
        messages = self.messages + [{"role": "user", "content": "Add one."}, {"role": "assistant", "content": "43"}]
        pairs = self.template.encode_multiturn(self.tokenizer, messages, system="/no_think")
        combined = [token for pair in pairs for part in pair for token in part]
        self.assertEqual(combined, self.tokenizer.encode(self.render(messages, "/no_think")))

    def test_sft_preserves_ids_and_shifts_labels_once(self):
        with patch("paddleformers.datasets.SFTDataset.MultiSourceDataset"), patch(
            "paddleformers.datasets.SFTDataset.create_dataset_instance", return_value=[]
        ):
            dataset = BaseSFTDataset(
                tokenizer=self.tokenizer,
                template_backend="custom",
                template_instance=self.template,
                truncate_packing=False,
                mix_strategy="concat",
            )
        pairs = self.template.encode_multiturn(self.tokenizer, self.messages, system="/no_think")
        expected = pairs[0][0] + pairs[0][1]
        unshifted = [-100] * len(pairs[0][0]) + pairs[0][1]
        result = dataset._process_sft_sequence(
            {"messages": self.messages, "system": "/no_think", "label": [True]},
            1,
        )
        self.assertEqual(result.token_ids, expected)
        self.assertEqual(result.labels, unshifted[1:] + [-100])
        self.assertEqual(result.token_ids.count(self.tokenizer.eos_token_id), 2)
        self.assertNotIn(self.tokenizer.bos_token_id, result.token_ids)

    def test_incomplete_or_invalid_turns_are_rejected(self):
        for messages in (self.messages[:1], [self.messages[1], self.messages[0]]):
            with self.assertRaises(ValueError):
                self.template.encode_multiturn(self.tokenizer, messages)


if __name__ == "__main__":
    unittest.main()
