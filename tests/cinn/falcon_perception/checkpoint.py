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

"""Load the native Paddle FP32 checkpoint published with this model card."""
import hashlib
import json
from pathlib import Path

import paddle
from paddleformers.transformers.falcon_perception import (
    FalconPerceptionConfig,
    FalconPerceptionForSegmentation,
)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(model_dir=None, *, device="gpu:0", verify_checksum=True):
    """Load local .pdparams with strict key/shape validation; return an eval FP32 model.

    Requires the Falcon Perception implementation in PaddleFormers PR #5026.
    """
    directory = Path(model_dir or Path(__file__).parent).resolve()
    checkpoint = directory / "model_state.pdparams"
    if verify_checksum:
        manifest = json.loads((directory / "conversion_manifest.json").read_text())
        if file_sha256(checkpoint) != manifest["output"]["sha256"]:
            raise ValueError("model_state.pdparams checksum mismatch; run git lfs pull again.")
    paddle.set_device(device)
    config = FalconPerceptionConfig(**json.loads((directory / "config.json").read_text()))
    config._name_or_path = str(directory)
    previous_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype("float32")
    try:
        model = FalconPerceptionForSegmentation(config)
    finally:
        paddle.set_default_dtype(previous_dtype)
    # Keep the serialized arrays on the CPU until Paddle copies them to the model.
    state = paddle.load(str(checkpoint), return_numpy=True)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"Checkpoint keys mismatch: missing={missing}, unexpected={unexpected}")
    for key, value in state.items():
        if tuple(value.shape) != tuple(expected[key].shape):
            raise ValueError(f"Checkpoint shape mismatch: {key}")
        if str(value.dtype) != "float32":
            raise ValueError(f"Expected FP32 checkpoint: {key} has dtype {value.dtype}")
    missing, unexpected = model.set_state_dict(state)
    if missing or unexpected:
        raise ValueError(f"Paddle state loading mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    model.weight_loading_info = {
        "source": str(checkpoint),
        "format": "paddle-native-pdparams",
        "dtype": "float32",
        "num_loaded": len(state),
        "missing_keys": [],
        "unexpected_keys": [],
    }
    return model
