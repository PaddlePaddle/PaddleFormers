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

import transformers as hf

from ..tokenizer_utils import PaddleTokenizerMixin

__all__ = ["Florence2Tokenizer", "FLORENCE2_TASK_TOKENS"]

# The 1,024 task tokens Florence-2 appends to the 50,265-token BART vocabulary, in the order the original
# `processing_florence2.py` adds them. The order fixes their ids (`<od>` = 50265, `<loc_0>` = 50269,
# `<loc_999>` = 51268, ...), which must match the rows of the model's 51,289-row embedding.
FLORENCE2_TASK_TOKENS = tuple(
    ["<od>", "</od>", "<ocr>", "</ocr>"]
    + [f"<loc_{index}>" for index in range(1000)]
    + [
        "<cap>",
        "</cap>",
        "<ncap>",
        "</ncap>",
        "<dcap>",
        "</dcap>",
        "<grounding>",
        "</grounding>",
        "<seg>",
        "</seg>",
        "<sep>",
        "<region_cap>",
        "</region_cap>",
        "<region_to_desciption>",
        "</region_to_desciption>",
        "<proposal>",
        "</proposal>",
        "<poly>",
        "</poly>",
        "<and>",
    ]
)


class Florence2Tokenizer(PaddleTokenizerMixin, hf.BartTokenizer):
    """BART tokenizer that always carries the Florence-2 task tokens.

    The original ``microsoft/Florence-2-*`` checkpoints only store the BART vocabulary in their tokenizer files and
    rely on the remote-code processor to add the task tokens at runtime. Adding them here means every tokenizer loaded
    for Florence-2 (the SFT training tokenizer as well as the processor's) encodes ``<loc_12>`` as one token.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._add_task_tokens()

    def _add_task_tokens(self):
        vocab = self.get_vocab()
        missing = [token for token in FLORENCE2_TASK_TOKENS if token not in vocab]
        if not missing:
            return
        if len(missing) != len(FLORENCE2_TASK_TOKENS):
            raise ValueError(
                f"The tokenizer has only {len(FLORENCE2_TASK_TOKENS) - len(missing)} of the "
                f"{len(FLORENCE2_TASK_TOKENS)} Florence-2 task tokens (missing e.g. {missing[:3]}); "
                "cannot assign ids that match the model embedding."
            )
        first_id = len(self)
        self.add_special_tokens(
            {"additional_special_tokens": list(getattr(self, "additional_special_tokens", [])) + missing}
        )
        if self.convert_tokens_to_ids(FLORENCE2_TASK_TOKENS[0]) != first_id:
            raise ValueError("Florence-2 task tokens were not appended to the end of the vocabulary.")
