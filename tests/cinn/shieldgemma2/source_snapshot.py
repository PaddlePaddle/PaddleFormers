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
"""Verify model source hashes and record the current Git revision."""

import hashlib
import json
import subprocess
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_state(source, lock_path=None):
    source = Path(source).resolve()
    lock_path = Path(lock_path) if lock_path is not None else Path(__file__).with_name("source-lock.json")
    lock = json.loads(lock_path.read_text())
    expected = lock.get("files_sha256")
    if not isinstance(expected, dict) or not expected:
        raise ValueError("source-lock.json must contain model source file hashes")

    actual = {}
    for name, expected_hash in expected.items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError(f"model source file is missing or outside the repository: {name}")
        actual[name] = sha256(path)
        if actual[name] != expected_hash:
            raise ValueError(f"model source SHA256 differs from source-lock.json: {name}")

    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(source), *arguments], timeout=30)

    return {
        "source_commit": git("rev-parse", "HEAD").decode().strip(),
        "branch": git("branch", "--show-current").decode().strip(),
        "source_diff_sha256": hashlib.sha256(git("diff", "--binary", "HEAD")).hexdigest(),
        "model_source_sha256": actual,
        "source_lock_sha256": sha256(lock_path),
    }
