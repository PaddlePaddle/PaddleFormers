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

"""Frozen original-width, one-text/one-vision-layer experiment inputs."""
import hashlib
from pathlib import Path

import numpy as np

SEED = 20261116
PARAMETERS = 1950972928
INITIAL_HASH = "8c169a159801f9d9489bd3c7c7233451a431f6cc4878ccb93cfc3720344ac798"
INPUT_HASH = "34e84f799129c4f7922c7dd62b332fa0e6e5476218edbeb76f9aecf9128ae892"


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


def validate_config(raw):
    expected = {
        "text_config": {
            "hidden_size": 5120,
            "intermediate_size": 32768,
            "vocab_size": 131072,
            "num_hidden_layers": 1,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        },
        "vision_config": {
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 1,
            "num_attention_heads": 16,
            "image_size": 1540,
            "patch_size": 14,
        },
    }
    for section, values in expected.items():
        for key, value in values.items():
            if raw.get(section, {}).get(key) != value:
                raise ValueError(f"Unexpected configuration: {section}.{key}")
    for key, value in {
        "image_token_index": 10,
        "vision_feature_layer": -1,
        "spatial_merge_size": 2,
        "tie_word_embeddings": False,
    }.items():
        if raw.get(key) != value:
            raise ValueError(f"Unexpected configuration: {key}")


def shift_labels(ids, labels):
    if ids.shape != labels.shape:
        raise ValueError("Input/label shape mismatch")
    shifted = np.full_like(labels, -100)
    shifted[:, :-1] = labels[:, 1:]
    valid = shifted[:, :-1] != -100
    if not valid.any() or not np.array_equal(shifted[:, :-1][valid], ids[:, 1:][valid]):
        raise ValueError("Labels must predict the next token")
    return shifted


def prepare_inputs(processor, tokenizer, raw, data_path):
    if "pad_token_id" not in raw["text_config"]:
        raise ValueError("Use the effective model config, including its default pad_token_id")
    if processor.patch_size != 14 or processor.spatial_merge_size != 2 or processor.image_token_id != 10:
        raise ValueError("Processor does not match the checkpoint")
    prepared, audits = [], []
    with np.load(data_path, allow_pickle=False) as data:
        for image, label in zip(data["images"][:20], data["labels"][:20]):
            prompt = processor.image_token + "\nClass ID:\n"
            prefix = processor(text=prompt, images=image, return_tensors="np")
            item = processor(
                text=prompt + f"{int(label):03d}" + tokenizer.eos_token, images=image, return_tensors="np"
            )
            ids = np.asarray(item["input_ids"], dtype=np.int64)
            n = np.asarray(prefix["input_ids"]).shape[1]
            if not np.array_equal(prefix["input_ids"], ids[:, :n]):
                raise ValueError("Tokenized prompt is not the target prefix")
            labels = ids.copy()
            labels[:, :n] = -100
            labels = shift_labels(ids, labels)
            positions = np.flatnonzero(labels[0] != -100)
            audits.append(
                dict(
                    sample=len(prepared),
                    positions=positions.tolist(),
                    targets=labels[0, positions].tolist(),
                    next_input_ids=ids[0, positions + 1].tolist(),
                )
            )
            prepared.append((item, labels))
    length = ((max(np.asarray(item["input_ids"]).shape[1] for item, _ in prepared) + 63) // 64) * 64
    if len(prepared) != 20 or length != 128:
        raise ValueError("Expected 20 inputs padded to 128 tokens")
    samples, digest = [], hashlib.sha256()
    for item, labels in prepared:
        ids = np.asarray(item["input_ids"], dtype=np.int64)
        padding = ((0, 0), (0, length - ids.shape[1]))
        pad_id = raw["text_config"].get("pad_token_id")
        pad_id = tokenizer.eos_token_id if pad_id is None else pad_id
        arrays = [
            np.pad(ids, padding, constant_values=pad_id),
            np.pad(np.asarray(item["attention_mask"], dtype=np.int64), padding),
            np.asarray(item["pixel_values"], dtype=np.float32),
            np.asarray(item["image_sizes"], dtype=np.int64),
            np.pad(labels, padding, constant_values=-100),
        ]
        for array in arrays:
            digest.update(array.tobytes())
        samples.append(arrays)
    expected_shapes = [(1, 128), (1, 128), (1, 3, 224, 224), (1, 2), (1, 128)]
    if any([value.shape for value in sample] != expected_shapes for sample in samples):
        raise ValueError("Unexpected input shapes")
    if digest.hexdigest() != INPUT_HASH:
        raise ValueError("Preprocessed inputs differ from the frozen experiment")
    return samples, audits
