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
from unittest import mock

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from paddleformers.transformers import (
    AutoTokenizer,
    Florence2ImageProcessor,
    Florence2Processor,
    Florence2Tokenizer,
)
from paddleformers.transformers.auto import tokenizer as auto_tokenizer
from paddleformers.transformers.florence2 import FLORENCE2_TASK_TOKENS

_SPECIAL_TOKENS = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
_BASE_TOKENS = _SPECIAL_TOKENS + [chr(code) for code in range(ord("a"), ord("z") + 1)] + ["<", ">", "_"]


def _save_original_style_checkpoint(directory, extra_tokens=()):
    """Write tokenizer files laid out like ``microsoft/Florence-2-base``: a BART-style tokenizer without the task
    tokens, a ``tokenizer_config.json`` that names no tokenizer class, and a ``florence2`` model config."""
    vocab = {token: index for index, token in enumerate(_BASE_TOKENS)}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.RobertaProcessing(sep=("</s>", 2), cls=("<s>", 0))
    tokenizer.add_special_tokens(_SPECIAL_TOKENS + list(extra_tokens))
    tokenizer.save(os.path.join(directory, "tokenizer.json"))
    with open(os.path.join(directory, "tokenizer_config.json"), "w") as f:
        json.dump({"model_max_length": 1024}, f)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump({"model_type": "florence2"}, f)


class Florence2TokenizerTest(unittest.TestCase):
    def test_auto_tokenizer_adds_task_tokens_to_original_checkpoint(self):
        # The SFT workflow encodes training data with `AutoTokenizer.from_pretrained(model_dir)`, so that call alone
        # must return the full Florence-2 vocabulary.
        base_size = len(_BASE_TOKENS)
        with tempfile.TemporaryDirectory() as tmpdirname:
            _save_original_style_checkpoint(tmpdirname)
            tokenizer = AutoTokenizer.from_pretrained(tmpdirname)

        self.assertIsInstance(tokenizer, Florence2Tokenizer)
        self.assertEqual(len(tokenizer), base_size + len(FLORENCE2_TASK_TOKENS))
        # Ids follow the order of the original processor, right after the base vocabulary.
        task_ids = [tokenizer.convert_tokens_to_ids(token) for token in FLORENCE2_TASK_TOKENS]
        self.assertEqual(task_ids, list(range(base_size, base_size + len(FLORENCE2_TASK_TOKENS))))
        self.assertEqual(tokenizer.tokenize("ab<loc_12><od>"), ["a", "b", "<loc_12>", "<od>"])
        self.assertEqual(tokenizer("ab")["input_ids"], [0, 5, 6, 2])

    def test_saved_tokenizer_reloads_without_duplicating_task_tokens(self):
        with tempfile.TemporaryDirectory() as tmpdirname:
            _save_original_style_checkpoint(tmpdirname)
            tokenizer = AutoTokenizer.from_pretrained(tmpdirname)
            with tempfile.TemporaryDirectory() as saved_dirname:
                tokenizer.save_pretrained(saved_dirname)
                reloaded = AutoTokenizer.from_pretrained(saved_dirname)

        self.assertIsInstance(reloaded, Florence2Tokenizer)
        self.assertEqual(len(reloaded), len(tokenizer))
        self.assertEqual(
            [reloaded.convert_tokens_to_ids(token) for token in FLORENCE2_TASK_TOKENS],
            [tokenizer.convert_tokens_to_ids(token) for token in FLORENCE2_TASK_TOKENS],
        )

    def test_processor_keeps_tokenizer_vocabulary(self):
        with tempfile.TemporaryDirectory() as tmpdirname:
            _save_original_style_checkpoint(tmpdirname)
            tokenizer = AutoTokenizer.from_pretrained(tmpdirname)
        size = len(tokenizer)
        processor = Florence2Processor(image_processor=Florence2ImageProcessor(), tokenizer=tokenizer)
        self.assertIs(processor.tokenizer, tokenizer)
        self.assertEqual(len(tokenizer), size)
        self.assertEqual(Florence2Processor.task_tokens, FLORENCE2_TASK_TOKENS)

    def test_partial_task_tokens_are_rejected(self):
        # Adding the rest would give them ids that no longer line up with the model embedding.
        with tempfile.TemporaryDirectory() as tmpdirname:
            _save_original_style_checkpoint(tmpdirname, extra_tokens=["<loc_5>"])
            with self.assertRaisesRegex(ValueError, "has only 1 of the 1024 Florence-2 task tokens"):
                AutoTokenizer.from_pretrained(tmpdirname)

    def test_unknown_mapped_tokenizer_class_raises_clear_error(self):
        # A mapping entry naming a class PaddleFormers does not export must fail loudly instead of falling back
        # to a tokenizer without the task tokens.
        mapping = auto_tokenizer.PADDLEFORMERS_TOKENIZER_MAPPING_NAMES
        with tempfile.TemporaryDirectory() as tmpdirname:
            _save_original_style_checkpoint(tmpdirname)
            with mock.patch.dict(mapping, {"florence2": "MissingTokenizer"}):
                with self.assertRaisesRegex(ValueError, "MissingTokenizer registered for model type `florence2`"):
                    AutoTokenizer.from_pretrained(tmpdirname)
            # The mapping is restored afterwards and the checkpoint loads normally again.
            self.assertIsInstance(AutoTokenizer.from_pretrained(tmpdirname), Florence2Tokenizer)


if __name__ == "__main__":
    unittest.main()
