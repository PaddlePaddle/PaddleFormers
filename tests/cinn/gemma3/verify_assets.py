#!/usr/bin/env python3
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
"""Verify the external Gemma3 checkpoint and fixed-shape data assets."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path: Path, expected: dict):
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_size = path.stat().st_size
    actual_hash = sha256(path)
    if actual_size != expected["bytes"] or actual_hash != expected["sha256"]:
        raise ValueError(
            f"Asset mismatch: {path} size={actual_size}/{expected['bytes']} "
            f"sha256={actual_hash}/{expected['sha256']}"
        )


def verify_data_manifest(data_root: Path, relative_path: str):
    manifest_path = data_root / relative_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest.get("records", []):
        batch = data_root / Path(relative_path).parent / record["batch"]
        check_file(batch, {"bytes": batch.stat().st_size, "sha256": record["sha256"]})
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("asset_manifest.json"))
    parser.add_argument("--data-sets", nargs="+", default=["fixed-train", "fixed-eval"])
    args = parser.parse_args()

    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    for entry in spec["checkpoint_files"]:
        check_file(args.checkpoint / entry["file"], entry)

    expected_data = {entry["file"]: entry for entry in spec["data_manifests"]}
    for data_set in args.data_sets:
        relative = f"{data_set}/manifest.json"
        if relative not in expected_data:
            raise ValueError(f"data set is not pinned in asset_manifest.json: {data_set}")
        check_file(args.data / relative, expected_data[relative])
        manifest = verify_data_manifest(args.data, relative)
        expected_length = expected_data[relative].get("max_length", spec["data_protocol"]["sequence_length"])
        if manifest.get("max_length") != expected_length:
            raise ValueError(f"unexpected sequence length in {relative}")
        expected_image_count = expected_data[relative].get("image_count")
        if expected_image_count is not None and not all(
            record.get("image_count") == expected_image_count for record in manifest.get("records", [])
        ):
            raise ValueError(f"unexpected image count in {relative}")

    print(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint.resolve()),
                "data": str(args.data.resolve()),
                "data_sets": args.data_sets,
                "checkpoint_files": len(spec["checkpoint_files"]),
                "status": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
