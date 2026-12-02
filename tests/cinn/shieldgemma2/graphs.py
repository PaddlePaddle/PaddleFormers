"""Full-checkpoint training loss with an explicit, paired smoothing setting."""

import paddle
from paddle.nn import functional

from classification_graph import ShieldGemma2InferGraph


class FullTrainingGraph(paddle.nn.Layer):
    def __init__(self, model, label_smoothing=0.0):
        super().__init__()
        self.classifier = ShieldGemma2InferGraph(model)
        self.label_smoothing = label_smoothing

    def forward(self, input_ids, pixel_values, attention_mask, position_ids, token_type_ids, labels):
        logits, probabilities = self.classifier(input_ids, pixel_values, attention_mask, position_ids, token_type_ids)
        return functional.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
