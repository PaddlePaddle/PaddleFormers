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

import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).parent
weights = Path(sys.argv[1])
manifest_path = Path(os.environ.get("ASSET_MANIFEST") or root / "asset_manifest_original_width.json")
manifest = json.loads(manifest_path.read_text())
entries = manifest["files"] if isinstance(manifest, dict) else manifest
for entry in entries:
    path = (weights if entry["kind"] == "weight" else Path(os.environ["CINN_RESOURCE_DIR"])) / entry["file"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Asset mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Asset mismatch: {path}")
print("All checkpoint/data/config SHA256 checks passed.")
