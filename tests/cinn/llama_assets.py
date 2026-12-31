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

"""Shared, import-safe verification of Llama CINN checkpoint and resource bundles."""

import argparse
import hashlib
import json
import os
from pathlib import Path

HASH_CHUNK_BYTES = 1024 * 1024


def verify_file(path, entry):
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Asset mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Asset mismatch: {path}")


def main(default_manifest, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--resource-dir", type=Path, default=os.environ.get("CINN_RESOURCE_DIR"))
    parser.add_argument("--manifest", type=Path, default=os.environ.get("ASSET_MANIFEST") or default_manifest)
    parser.add_argument("--config", type=Path)
    options = parser.parse_args(argv)
    for name in ("checkpoint_dir", "resource_dir"):
        path = getattr(options, name)
        if path is None or not path.is_dir():
            parser.error(f"{name.replace('_', '-')} must be an existing directory")
    manifest = json.loads(options.manifest.read_text())
    entries = manifest["files"] if isinstance(manifest, dict) else manifest
    for entry in entries:
        root = options.checkpoint_dir if entry["kind"] == "weight" else options.resource_dir
        verify_file(root / entry["file"], entry)
    if options.config is not None:
        config = options.config / "config.json" if options.config.is_dir() else options.config
        entry = next((e for e in entries if e["kind"] == "asset" and e["file"] == "assets/config.json"), None)
        if entry is None:
            raise ValueError("Manifest must include assets/config.json to verify --config")
        verify_file(config, entry)
    print("All checkpoint/data/config SHA256 checks passed.")
