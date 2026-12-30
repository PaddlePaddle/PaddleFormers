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

"""Prepare image inputs with the existing processor and model RoPE helper."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--image", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--caption", default="A wooden dock extends into a lake surrounded by forest and mountains.")
args = parser.parse_args()
if args.output.exists() or args.output.with_suffix(".json").exists():
    parser.error("Choose a new output path")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import paddle
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen2VLImageProcessor

from paddleformers.transformers.llavaonevision1_5.configuration import (
    Llavaonevision1_5Config,
)
from paddleformers.transformers.llavaonevision1_5.modeling import LLaVAOneVision1_5Model

paddle.set_device("gpu:0")
config = Llavaonevision1_5Config.from_pretrained(str(args.source))
processor = Qwen2VLImageProcessor.from_pretrained(str(args.source), local_files_only=True)
tokenizer = Qwen2TokenizerFast.from_pretrained(str(args.source), local_files_only=True)
image = Image.open(args.image).convert("RGB").resize((560, 560), Image.Resampling.BICUBIC)
features = processor(images=[image], return_tensors="np")
grid = features["image_grid_thw"].astype("int64")
image_tokens = int(grid[0].prod()) // config.vision_config.spatial_merge_size**2
prompt = tokenizer.encode("Describe this image: ", add_special_tokens=False)
answer = tokenizer.encode(args.caption, add_special_tokens=False)
ids = prompt + [config.vision_start_token_id] + [config.image_token_id] * image_tokens
ids += [config.vision_start_token_id + 1] + answer
inputs = dict(
    input_ids=np.array([ids], dtype="int64"),
    pixel_values=features["pixel_values"].astype("float32"),
    image_grid_thw=grid,
)
positions, _ = LLaVAOneVision1_5Model.get_rope_index(
    SimpleNamespace(config=config), paddle.to_tensor(inputs["input_ids"]), paddle.to_tensor(grid)
)
inputs["position_ids"] = positions.numpy()
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.output, **inputs)
report = dict(
    image=str(args.image),
    image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
    resized=[560, 560],
    image_tokens=image_tokens,
    answer_tokens=len(answer),
    shapes={key: list(value.shape) for key, value in inputs.items()},
    preprocessing="official Qwen2VLImageProcessor; model get_rope_index; local real image",
)
args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
