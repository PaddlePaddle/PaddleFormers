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

import paddle

from paddleformers.generation import GenerationConfig
from paddleformers.generation.utils import BeamSearchScorer, GenerationMixin
from paddleformers.transformers.configuration_utils import PretrainedConfig

VOCAB_SIZE = 10
PAD, BOS, EOS_A, EOS_B = 0, 1, 5, 6


class _FixedLogitsLM(paddle.nn.Layer, GenerationMixin):
    """Tiny LM whose next-token distribution is fixed: EOS_B > 7 > 8 > everything else."""

    def __init__(self, eos_token_id):
        super().__init__()
        self.config = PretrainedConfig(eos_token_id=eos_token_id, pad_token_id=PAD, bos_token_id=BOS)
        self.generation_config = None

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}

    def forward(self, input_ids, attention_mask=None, **kwargs):
        batch_size, seq_len = input_ids.shape
        logits = paddle.zeros([batch_size, seq_len, VOCAB_SIZE])
        logits[:, :, EOS_B] = 10.0
        logits[:, :, 7] = 5.0
        logits[:, :, 8] = 4.0
        return logits


class GenerationListEosTokenIdTest(unittest.TestCase):
    """`eos_token_id` may be a list (e.g. the generation_config.json of Qwen2.5 / Llama-3 instruct models)."""

    def setUp(self):
        self.input_ids = paddle.to_tensor([[BOS, 2, 3], [BOS, 4, 4]], dtype="int64")
        self.model = _FixedLogitsLM(eos_token_id=[EOS_A, EOS_B])
        self.model.eval()

    def _generate(self, **kwargs):
        config = GenerationConfig(max_new_tokens=4, **kwargs)
        with paddle.no_grad():
            ids, _ = self.model.generate(self.input_ids, generation_config=config)
        return ids.tolist()

    def test_greedy_search_min_new_tokens(self):
        # the second eos id is suppressed until min_new_tokens tokens were generated
        self.assertEqual(self._generate(decode_strategy="greedy_search", min_new_tokens=2), [[7, 7, EOS_B]] * 2)

    def test_sampling_min_new_tokens(self):
        paddle.seed(0)
        ids = self._generate(decode_strategy="sampling", top_k=1, min_new_tokens=2)
        self.assertEqual(ids, [[7, 7, EOS_B]] * 2)

    def test_beam_search_stops_on_any_eos(self):
        self.assertEqual(self._generate(decode_strategy="beam_search", num_beams=2), [[EOS_B]] * 2)

    def test_beam_search_min_new_tokens(self):
        self.assertEqual(
            self._generate(decode_strategy="beam_search", num_beams=2, min_new_tokens=2), [[7, 7, EOS_B]] * 2
        )

    def test_group_beam_search_stops_on_any_eos(self):
        ids = self._generate(decode_strategy="beam_search", num_beams=2, num_beam_groups=2)
        self.assertEqual(ids, [[EOS_B]] * 2)

    def test_int_eos_token_id_unchanged(self):
        model = _FixedLogitsLM(eos_token_id=EOS_B)
        model.eval()
        config = GenerationConfig(max_new_tokens=4, decode_strategy="beam_search", num_beams=2, min_new_tokens=2)
        with paddle.no_grad():
            ids, _ = model.generate(self.input_ids, generation_config=config)
        self.assertEqual(ids.tolist(), [[7, 7, EOS_B]] * 2)

    def test_beam_search_scorer_list_eos(self):
        scorer = BeamSearchScorer(batch_size=1, max_length=10, num_beams=2, num_beam_hyps_to_keep=2)
        input_ids = paddle.to_tensor([[BOS, 2], [BOS, 3]], dtype="int64")
        next_scores = paddle.to_tensor([[-0.1, -0.2, -0.3, -0.4]])
        next_tokens = paddle.to_tensor([[EOS_A, EOS_B, 7, 8]], dtype="int64")
        next_indices = paddle.to_tensor([[0, 1, 0, 1]], dtype="int64")
        outputs = scorer.process(
            input_ids, next_scores, next_tokens, next_indices, pad_token_id=PAD, eos_token_id=[EOS_A, EOS_B]
        )
        # both eos ids end a hypothesis instead of being kept as running beams
        self.assertEqual(len(scorer._beam_hyps[0]), 2)
        self.assertEqual(outputs["next_beam_tokens"].tolist(), [7, 8])

        decoded, _ = scorer.finalize(
            paddle.to_tensor([[BOS, 2, 7], [BOS, 3, 8]], dtype="int64"),
            outputs["next_beam_scores"],
            None,
            None,
            pad_token_id=PAD,
            eos_token_id=[EOS_A, EOS_B],
        )
        # each finished hypothesis ends with the eos token it actually generated
        self.assertEqual(decoded.tolist(), [[BOS, 2, EOS_A], [BOS, 3, EOS_B]])


if __name__ == "__main__":
    unittest.main()
