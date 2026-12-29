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

"""Small GPU samples for paired-training diagnostics; no extra forwards."""
import hashlib
import json
from pathlib import Path

import numpy as np
import paddle


def sample(tensor, count=16):
    flat = tensor.detach().reshape([-1])
    indices = paddle.to_tensor(np.linspace(0, flat.numel() - 1, min(count, flat.numel()), dtype="int64"))
    return paddle.gather(flat, indices).astype("float32").numpy()


class TrainingDiagnostics:
    def __init__(self, model, trainable, output, mode):
        self.output, self.mode = Path(output), mode
        self.arrays = {}
        self.shapes = [list(p.shape) for p in model.parameters()]
        samples = [sample(p) for p in model.parameters()]
        digest = hashlib.sha256(json.dumps(self.shapes).encode())
        for value in samples:
            digest.update(value.tobytes())
        self.initial_sample_sha256 = digest.hexdigest()
        self.first_trainable = [sample(p) for p in trainable]
        self.raw_first_losses = []

    def first_backward(self, trainable, prediction=None):
        finite, nonzero, present = True, False, 0
        for i, parameter in enumerate(trainable):
            gradient = parameter.grad
            if gradient is None:
                continue
            present += 1
            finite &= bool(paddle.isfinite(gradient).all())
            nonzero |= bool((gradient != 0).any())
            self.arrays[f"gradient_{i:05d}"] = sample(gradient)
        assert present and finite and nonzero
        self.gradient_stats = dict(
            trainable=len(trainable),
            present=present,
            all_present=present == len(trainable),
            finite=finite,
            any_nonzero=nonzero,
        )
        if prediction is not None:
            self.arrays["prediction"] = sample(prediction, 256)
        self.save()

    def loss(self, step, value):
        if step < 20:
            self.raw_first_losses.append(float(value))

    def save(self):
        np.savez(self.output / f"{self.mode}_diagnostics.npz", **self.arrays)

    def finish(self, trainable):
        changed = any(not np.array_equal(old, sample(p)) for old, p in zip(self.first_trainable, trainable))
        assert changed, "No sampled trainable parameter changed"
        self.save()
        return dict(
            initial_parameter_sample_sha256=self.initial_sample_sha256,
            initial_parameter_sample_note="16 evenly spaced values per parameter; not a full checkpoint digest",
            trainable_updated=True,
            first_step_gradients=self.gradient_stats,
            first_20_update_losses=self.raw_first_losses,
            diagnostics_file=str(self.output / f"{self.mode}_diagnostics.npz"),
        )
