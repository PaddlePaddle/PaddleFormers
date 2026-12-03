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

"""Checkpoint loading and parameter sampling for ShieldGemma 2 CINN runs."""

import hashlib
import json
from pathlib import Path

from batches import load_batches, sha256


def parameter_samples(parameters):
    return {name: value.reshape([-1])[:64].numpy().copy() for name, value in parameters if not value.stop_gradient}


def checkpoint_assets(paddle, config_class, model_class, checkpoint, batches_directory):
    checkpoint = checkpoint.resolve()
    config = config_class.from_pretrained(str(checkpoint))
    weight_path = checkpoint / "model_state.pdparams"
    if weight_path.is_file():
        model = model_class(config)
        state = paddle.load(str(weight_path))
        expected = model.state_dict()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        incompatible = [
            name for name in set(state) & set(expected) if list(state[name].shape) != list(expected[name].shape)
        ]
        if missing or unexpected or incompatible:
            raise ValueError(
                f"strict checkpoint mismatch: missing={missing}, unexpected={unexpected}, shapes={incompatible}"
            )
        state = {name: value.astype(expected[name].dtype) for name, value in state.items()}
        model.set_state_dict(state)
        weight_hashes = {weight_path.name: sha256(weight_path)}
        checkpoint_hash = weight_hashes[weight_path.name]
    else:
        index_path = checkpoint / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text())
            weight_names = sorted(set(index["weight_map"].values()))
        else:
            weight_names = ["model.safetensors"]
        weight_hashes = {}
        for name in weight_names:
            path = (checkpoint / name).resolve()
            if not path.is_relative_to(checkpoint):
                raise ValueError("weight shard must remain inside checkpoint directory")
            weight_hashes[name] = sha256(path)
        checkpoint_hash = hashlib.sha256(json.dumps(weight_hashes, sort_keys=True).encode()).hexdigest()
        model = model_class.from_pretrained(str(checkpoint), config=config, dtype=paddle.get_default_dtype())
    batches, manifest = load_batches(batches_directory)
    if manifest.get("checkpoint_config_sha256") != sha256(checkpoint / "config.json"):
        raise ValueError("batch processor checkpoint config does not match model checkpoint")
    for batch in batches:
        if batch["input_ids"].max() >= config.text_config.vocab_size:
            raise ValueError("input token outside checkpoint vocabulary")
        if (batch["input_ids"] == config.image_token_index).sum() != config.mm_tokens_per_image:
            raise ValueError("image token count does not match checkpoint")
    return (
        model,
        batches,
        {
            "synthetic": False,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_files_sha256": weight_hashes,
            "structure_only": manifest.get("structure_only", False),
            "text_layers": config.text_config.num_hidden_layers,
            "vision_layers": config.vision_config.num_hidden_layers,
            "batch_manifest_sha256": sha256(Path(batches_directory) / "manifest.json"),
        },
    )
