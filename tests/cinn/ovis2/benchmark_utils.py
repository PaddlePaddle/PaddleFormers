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

"""Resource fingerprints and validation shared by the Ovis2 runners."""
import hashlib
import json
import math
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_hashes(directory):
    directory = Path(directory)
    paths = sorted(p for p in directory.iterdir() if p.suffix in (".json", ".safetensors", ".pdparams"))
    if not any(p.suffix in (".safetensors", ".pdparams") for p in paths):
        raise ValueError(f"No model weights in {directory}")
    return {p.name: sha256_file(p) for p in paths}


def dataset_hashes(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "images.sha256.json").read_text(encoding="utf-8"))
    actual = {name: sha256_file(directory / "images" / name) for name in manifest}
    if actual != manifest:
        raise ValueError("Dataset images differ from images.sha256.json")
    return {
        "train": sha256_file(directory / "train.jsonl"),
        "infer": sha256_file(directory / "infer.json"),
        "images": actual,
    }


def tensor_hash(inputs):
    digest = hashlib.sha256()
    for name, tensor in sorted(inputs.items()):
        if tensor is None:
            continue
        array = tensor.numpy()
        digest.update(name.encode())
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def read_steps(path, expected_steps):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if [r["step"] for r in rows] != list(range(1, expected_steps + 1)):
        raise ValueError(f"Incomplete or duplicate steps in {path}")
    for row in rows:
        if not math.isfinite(row["elapsed_s"]) or row["elapsed_s"] <= 0:
            raise ValueError(f"Invalid step timing in {path}")
        if "loss" in row and not math.isfinite(row["loss"]):
            raise ValueError(f"Nonfinite loss in {path}")
    return rows
