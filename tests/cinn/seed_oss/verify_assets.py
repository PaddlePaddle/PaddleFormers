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

import argparse
import json
from pathlib import Path

from common import sha256


def check(path, entry):
    if not isinstance(entry, dict) or not entry.get("sha256"):
        raise ValueError(f"missing SHA256 in asset manifest: {path}")
    if (
        not path.is_file()
        or ("bytes" in entry and path.stat().st_size != entry["bytes"])
        or sha256(path) != entry["sha256"]
    ):
        raise ValueError(f"asset mismatch: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("resource", type=Path)
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).parent / "asset_manifest.json").read_text())
    if manifest["model"] != args.model:
        raise ValueError(f"unexpected asset manifest model: {manifest['model']}")
    roots = {"checkpoint": args.checkpoint, "resource": args.resource}
    verified = skipped = 0
    for entry in manifest["files"]:
        path = roots[entry["root"]] / entry["path"]
        check(path, entry)
        verified += 1
        if entry.get("manifest"):
            data = json.loads(path.read_text())
            for name, nested in data.get("files", {}).items():
                check(path.parent / name, nested)
                verified += 1
            for batch in data.get("batches", []):
                check(path.parent / batch["file"], batch)
                verified += 1
            source = data.get("source")
            if isinstance(source, dict) and source.get("file"):
                source_path = path.parent.parent / source["file"]
                if source_path.is_file():
                    check(source_path, source)
                    verified += 1
                else:
                    print(f"SKIP optional source provenance: {source_path}")
                    skipped += 1
            elif source:
                print(f"SKIP optional source reference without a file checksum: {source}")
                skipped += 1
    print(f"ASSETS_OK model={args.model} files={len(manifest['files'])} verified={verified} skipped={skipped}")


if __name__ == "__main__":
    main()
