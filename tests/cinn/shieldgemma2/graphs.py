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

"""Full-checkpoint training loss with an explicit, paired smoothing setting."""

import paddle
from classification_graph import ShieldGemma2InferGraph
from paddle.nn import functional


class FullTrainingGraph(paddle.nn.Layer):
    def __init__(self, model, label_smoothing=0.0):
        super().__init__()
        self.classifier = ShieldGemma2InferGraph(model)
        self.label_smoothing = label_smoothing

    def forward(self, input_ids, pixel_values, attention_mask, position_ids, token_type_ids, labels):
        logits, probabilities = self.classifier(input_ids, pixel_values, attention_mask, position_ids, token_type_ids)
        return functional.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
