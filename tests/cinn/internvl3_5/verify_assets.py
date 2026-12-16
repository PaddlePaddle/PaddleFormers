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

"""Fail before GPU allocation if checkpoint, config, or inputs do not match."""
import argparse
import json
from pathlib import Path

from delivery_utils import sha256_file


def verify_assets(checkpoint_dir, resource_dir):
    entries = json.loads(Path(__file__).with_name("asset_manifest.json").read_text())
    for entry in entries:
        root = Path(checkpoint_dir) if entry["kind"] == "weight" else Path(resource_dir)
        path = root / entry["file"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Asset mismatch: {path}")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resource-dir", type=Path, required=True)
    args = parser.parse_args()
    verify_assets(args.checkpoint_dir, args.resource_dir)
    print("All checkpoint/config/tokenizer/data SHA256 checks passed.")
