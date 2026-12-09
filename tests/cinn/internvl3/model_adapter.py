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

"""InternVL3-1B benchmark; original pretrained weights, full width and depth."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from paddleformers.transformers.internvl import InternVLChatConfig as Config
from paddleformers.transformers.internvl import InternVLChatModel as Model
from paddleformers.transformers.internvl.image_processor import InternVLImageProcessor
from paddleformers.transformers.internvl.modeling import DropPath
from paddleformers.transformers.internvl.processor import InternVLProcessor

MODEL_NAME = "internvl3"
MODEL_MODULES = ["internvl", "qwen2"]
EXPECTED_UNUSED = []
GRADIENT_PREFIXES = ["language_model.", "vision_model.", "mlp1."]
SEED = 20261204
EXPECTED_FROZEN = []
WEIGHT_FILE = "model.safetensors"
PROMPT = "<image>\nClass ID:\n"
# The checkpoint ships vision drop_path_rate=0.1. Stochastic depth draws random numbers in training,
# so the two backends could not be compared step by step; it is disabled for BOTH modes.
DROP_PATH_RATE = 0.0
# Full-parameter AdamW from the pretrained weights with batch 1 and no warmup. Same value as the InternVL3.5
# entry (tests/cinn/internvl3_5), where 2e-5 does not converge; with 2e-6 this model reaches a last-100 mean
# loss of 9e-5 after 1000 dynamic-graph steps. 2e-5 was not tried on this model.
LEARNING_RATE = 2e-6
WEIGHT_DECAY = 0.01
EXPECTED_CONFIG = {
    "": {
        "model_type": "internvl_chat",
        "downsample_ratio": 0.5,
        "select_layer": -1,
        "ps_version": "v2",
        "force_image_size": 448,
    },
    "vision_config": {
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "image_size": 448,
        "patch_size": 14,
        "drop_path_rate": 0.1,
    },
    "llm_config": {
        "model_type": "qwen2",
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151674,
    },
}


def validate_config(raw):
    for section, values in EXPECTED_CONFIG.items():
        actual = raw.get(section, {}) if section else raw
        for key, value in values.items():
            if actual.get(key) != value:
                raise ValueError(f"Checkpoint config differs from the frozen benchmark: {section or 'root'}.{key}")


def build_model(checkpoint_dir):
    """Load the upstream BF16 safetensors as FP32 through the model's own HF conversion rules."""
    config = Config.from_pretrained(str(checkpoint_dir))
    config.vision_config.drop_path_rate = DROP_PATH_RATE
    config.llm_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    model = Model.from_pretrained(
        str(checkpoint_dir), config=config, convert_from_hf=True, load_checkpoint_format="", dtype="float32"
    )
    rates = {float(layer.drop_prob) for layer in model.sublayers() if isinstance(layer, DropPath)}
    if rates - {0.0}:
        raise ValueError(f"Stochastic depth must be disabled for a deterministic comparison: {sorted(rates)}")
    return model


def attention_policy():
    """Pin the plain matmul/softmax attention path for the vision tower, in BOTH modes.

    `F.scaled_dot_product_attention` selects the memory-efficient kernel for FP32. On the InternVL3.5 entry,
    which has the same vision tower, that kernel returned different bits for the same input on repeated
    calls, so even two dynamic-graph runs drifted apart. With the math path two dynamic-graph runs of this
    model are bit-identical (first 20 losses, first-step gradient samples); it also matches the eager
    attention already used by the language model.
    """
    import paddle

    return paddle.nn.functional.sdp_kernel(enable_math=True, enable_flash=False, enable_mem_efficient=False)


def make_processor(checkpoint_dir):
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True, trust_remote_code=False)
    return InternVLProcessor(InternVLImageProcessor.from_pretrained(str(checkpoint_dir)), tokenizer)


def forward_model(model, ids, mask, pixels, labels, training):
    result = model(
        pixel_values=pixels,
        input_ids=ids,
        attention_mask=mask,
        labels=labels if training else None,
        use_cache=False,
        return_dict=True,
    )
    return result.loss if training else result.logits


def prepare_inputs(checkpoint_dir, resource_dir):
    from delivery_utils import shift_labels

    processor = make_processor(checkpoint_dir)
    tokenizer = processor.tokenizer
    if processor.image_processor.size != {"height": 448, "width": 448} or processor.image_seq_length != 256:
        raise ValueError("Image preprocessing differs from the original checkpoint")
    prepared, audits = [], []
    with np.load(Path(resource_dir) / "data/images24.npz", allow_pickle=False) as data:
        for image, label in zip(data["images"][:20], data["labels"][:20]):
            # A square 224x224 picture maps to exactly one 448x448 tile, i.e. 256 <IMG_CONTEXT> tokens.
            item = processor(text=PROMPT, images=Image.fromarray(image), return_tensors="np")
            pixels = np.asarray(item["pixel_values"], dtype=np.float32)
            prefix = np.asarray(item["input_ids"], dtype=np.int64)
            if pixels.shape != (1, 3, 448, 448) or int((prefix == processor.img_context_token_id).sum()) != 256:
                raise ValueError("Expected a single 448x448 tile per image")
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
            prepared.append((ids, pixels, labels))
    if len(prepared) != 20:
        raise ValueError("Expected 20 fixed training samples")
    length = ((max(x[0].shape[1] for x in prepared) + 63) // 64) * 64
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    samples, digest = [], hashlib.sha256()
    for ids, pixels, labels in prepared:
        padding = ((0, 0), (0, length - ids.shape[1]))
        arrays = [
            np.pad(ids, padding, constant_values=pad),
            np.pad(np.ones_like(ids), padding),
            pixels,
            np.pad(labels, padding, constant_values=-100),
        ]
        for value in arrays:
            digest.update(value.tobytes())
        samples.append(arrays)
    if any([x.shape for x in sample] != [x.shape for x in samples[0]] for sample in samples):
        raise ValueError("Input shapes must match across the frozen subset")
    return samples, audits, digest.hexdigest()
