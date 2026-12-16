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

"""Checkpoint digests and explicit next-token supervision."""
import hashlib
from pathlib import Path

import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def shift_labels(ids, labels):
    if ids.shape != labels.shape:
        raise ValueError("Input/label shape mismatch")
    shifted = np.full_like(labels, -100)
    shifted[:, :-1] = labels[:, 1:]
    valid = shifted[:, :-1] != -100
    if not valid.any() or not np.array_equal(shifted[:, :-1][valid], ids[:, 1:][valid]):
        raise ValueError("Labels must predict the next token")
    return shifted
