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

"""CPU-safe asset/result helpers; importing does not start Paddle."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_assets(model_path):
    manifest = read_json(HERE / "asset_manifest.json")
    for group, base in [("model", Path(model_path)), ("data", HERE)]:
        for name, expected in manifest[group].items():
            resource = base / name
            require(resource.is_file(), f"Missing resource: {resource}")
            require(resource.stat().st_size == expected["bytes"], f"Size mismatch: {resource}")
            require(sha256(resource) == expected["sha256"], f"SHA256 mismatch: {resource}")
    return sha256(HERE / "asset_manifest.json")


def model_source_hashes():
    return {
        str(p.relative_to(REPO)): sha256(p)
        for p in sorted((REPO / "paddleformers/transformers/internlm").glob("*.py"))
    }


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def append_row(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
