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
import unittest

from parameterized import parameterized
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from paddleformers.transformers.tokenizer_utils import PreTrainedTokenizerFast

# Like Qwen2.5: a default system prompt is inserted when the conversation has none.
CHAT_TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}<s> system default </s> {% endif %}"
    "{% for m in messages %}<s> {{ m['role'] }} {{ m['content'] }} </s> {% endfor %}"
    "{% if add_generation_prompt %}<s> assistant {% endif %}"
)
WORDS = ["<unk>", "<s>", "</s>", "system", "user", "assistant", "default", "pirate", "q1", "a1", "q2", "a2"]


def _make_tokenizer():
    vocab = {w: i for i, w in enumerate(WORDS)}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="</s>")
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


class EncodeChatInputsNoMutationTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = _make_tokenizer()
        self.example = {
            "messages": [
                {"role": "system", "content": "pirate"},
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a2"},
            ]
        }

    def _decode(self, encoded):
        return [[self.tokenizer.convert_ids_to_tokens(ids) for ids in turn] for turn in encoded]

    @parameterized.expand([(True,), (False,)])
    def test_encode_chat_inputs_is_repeatable(self, encode_one_turn):
        original = copy.deepcopy(self.example)
        first = self.tokenizer.encode_chat_inputs(self.example, encode_one_turn=encode_one_turn)
        # the caller's example must be left untouched ...
        self.assertEqual(self.example, original)
        # ... so encoding the same example again (next epoch, packing pass) gives the same ids
        second = self.tokenizer.encode_chat_inputs(self.example, encode_one_turn=encode_one_turn)
        self.assertEqual(first, second)
        # and the custom system prompt is used, not the template default
        first_prompt = self._decode(first)[0][0]
        self.assertIn("pirate", first_prompt)
        self.assertNotIn("default", first_prompt)

    def test_encode_chat_inputs_with_no_template_is_repeatable(self):
        original = copy.deepcopy(self.example)
        first = self.tokenizer.encode_chat_inputs_with_no_template(self.example)
        self.assertEqual(self.example, original)
        self.assertEqual(first, self.tokenizer.encode_chat_inputs_with_no_template(self.example))


if __name__ == "__main__":
    unittest.main()
