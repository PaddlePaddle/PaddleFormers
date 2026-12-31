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

"""Dependency-free argument validation for the shared Llama CINN runner."""

import argparse
import json
from pathlib import Path


def parse_args(kind, argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--compile-vision", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resource-dir", type=Path)
    parser.add_argument("--freeze-large-embeddings", action="store_true")
    parser.add_argument("--freeze-moe", action="store_true")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--warmup", type=int, default=50 if kind == "text" else 10)
    parser.add_argument("--iterations", type=int, default=200 if kind == "text" else 30)
    parser.add_argument("--resume", type=Path)
    options = parser.parse_args(argv)
    options.kind = kind
    if options.real:
        if options.resource_dir is None or not options.resource_dir.is_dir():
            parser.error("--real requires an existing --resource-dir")
        canonical_config = options.resource_dir / "assets/config.json"
        data_file = options.resource_dir / ("data/gsm8k_24.jsonl" if kind == "text" else "data/images24.npz")
        for path in (canonical_config, data_file):
            if not path.is_file():
                parser.error(f"Missing real-data resource: {path}")
        if options.config is None:
            options.config = canonical_config.parent
        config_file = options.config / "config.json" if options.config.is_dir() else options.config
        if not config_file.is_file():
            parser.error(f"Missing model config: {config_file}")
        if json.loads(config_file.read_text()) != json.loads(canonical_config.read_text()):
            parser.error("--config must match the configuration in --resource-dir/assets")
    if options.kind == "text" and options.compile_vision:
        parser.error("--compile-vision only applies to Llama Guard4")
    if options.steps < 1 or options.warmup < 0 or options.iterations < 1:
        parser.error("steps/iterations must be positive and warmup must be nonnegative")
    if options.infer and (options.checkpoint is None or not options.checkpoint.is_file()):
        raise ValueError("Independent inference requires an existing checkpoint")
    return options
