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

"""生成 asset_manifest.json：记录模型文件与固定数据的 sha256 与大小。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
DATA_FILES = ["data/train.jsonl", "data/inference.json", "data/gsm8k_train.jsonl"]


def sha256(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return path.stat().st_size, digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", default=str(HERE / "asset_manifest.json"))
    args = parser.parse_args(argv)

    model_dir = Path(args.model_path)
    manifest = {"model": {}, "data": {}}
    for name in MODEL_FILES:
        path = model_dir / name
        if path.is_file():
            size, checksum = sha256(path)
            manifest["model"][name] = {"bytes": size, "sha256": checksum}
    for name in DATA_FILES:
        path = HERE / name
        size, checksum = sha256(path)
        manifest["data"][name] = {"bytes": size, "sha256": checksum}

    Path(args.output).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"written {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
