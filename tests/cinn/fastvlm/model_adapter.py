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

"""Native fastvlm benchmark; original widths with reduced depth only."""
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer, CLIPImageProcessor

from paddleformers.transformers.fast_vlm import FastVlmConfig as Config
from paddleformers.transformers.fast_vlm import FastVlmForConditionalGeneration as Model
from paddleformers.transformers.llava import LlavaProcessor

MODEL_NAME = "fastvlm"
MODEL_MODULES = ["fast_vlm", "llava", "qwen2"]
EXPECTED_UNUSED = []
GRADIENT_PREFIXES = ["model.language_model.", "model.vision_tower.", "model.multi_modal_projector."]
SEED = 20261202
EXPECTED_FROZEN = [
    f"model.vision_tower.timm_model.network.{stage}.0.convffn.conv.bn.{stat}"
    for stage in (0, 2, 4, 7, 10)
    for stat in ("_mean", "_variance")
]


def validate_config(raw):
    expected = json.loads(Path(__file__).with_name("benchmark_config.json").read_text())
    for key, value in expected.items():
        if raw.get(key) != value:
            raise ValueError(f"Checkpoint config differs from frozen benchmark: {key}")


def build_model(raw):
    validate_config(raw)
    return Model(Config(**raw))


def make_processor(assets):
    tokenizer = AutoTokenizer.from_pretrained(str(assets), local_files_only=True, trust_remote_code=False)
    from transformers import AddedToken

    tokenizer.add_tokens(AddedToken("<image>", special=True, normalized=False), special_tokens=True)
    if tokenizer.convert_tokens_to_ids("<image>") != 151646:
        raise ValueError("Unexpected image-token ID")
    return LlavaProcessor(
        CLIPImageProcessor(
            size={"shortest_edge": 1024},
            crop_size={"height": 1024, "width": 1024},
            image_mean=[0.0] * 3,
            image_std=[1.0] * 3,
        ),
        tokenizer,
        patch_size=64,
    )


def forward_model(model, ids, mask, pixels, aux1, aux2, labels, training):
    result = model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        labels=labels if training else None,
        use_cache=False,
        return_dict=False,
    )
    return result[0]


def prepare_inputs(resource_dir):
    from delivery_utils import shift_labels

    processor = make_processor(Path(resource_dir) / "assets")
    tokenizer = processor.tokenizer
    prepared, audits = [], []
    with np.load(Path(resource_dir) / "data/images24.npz", allow_pickle=False) as data:
        for image, label in zip(data["images"][:20], data["labels"][:20]):
            item = processor(text="<image>\nClass ID:\n", images=image, return_tensors="np")
            prefix = np.asarray(item["input_ids"], dtype=np.int64)
            target = tokenizer.encode(f"{int(label):03d}", add_special_tokens=False) + [tokenizer.eos_token_id]
            ids = np.concatenate([prefix, np.asarray([target], dtype=np.int64)], axis=1)
            labels = np.full_like(ids, -100)
            labels[:, prefix.shape[1] :] = target
            labels = shift_labels(ids, labels)
            positions = np.flatnonzero(labels[0] != -100)
            audits.append(
                dict(
                    sample=len(audits),
                    positions=positions.tolist(),
                    targets=labels[0, positions].tolist(),
                    next_input_ids=ids[0, positions + 1].tolist(),
                )
            )
            auxiliary = [np.zeros((1,), dtype=np.int64), np.zeros((1,), dtype=np.int64)]
            prepared.append((ids, np.asarray(item["pixel_values"], dtype=np.float32), auxiliary, labels))
    if len(prepared) != 20:
        raise ValueError("Expected 20 fixed training samples")
    length = ((max(x[0].shape[1] for x in prepared) + 63) // 64) * 64
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    samples, digest = [], hashlib.sha256()
    for ids, pixels, auxiliary, labels in prepared:
        padding = ((0, 0), (0, length - ids.shape[1]))
        arrays = [
            np.pad(ids, padding, constant_values=pad),
            np.pad(np.ones_like(ids), padding),
            pixels,
            *auxiliary,
            np.pad(labels, padding, constant_values=-100),
        ]
        for value in arrays:
            digest.update(value.tobytes())
        samples.append(arrays)
    if any([x.shape for x in sample] != [x.shape for x in samples[0]] for sample in samples):
        raise ValueError("Input shapes must match across the frozen subset")
    return samples, audits, digest.hexdigest()
