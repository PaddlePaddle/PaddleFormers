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

import ast
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent / "seed_oss"


@pytest.mark.parametrize(
    "asset_case", ("sha_only", "corrupted", "missing_sha", "invalid_type", "optional_missing", "optional_corrupted")
)
def test_asset_verification_counts_optional_sources(tmp_path, asset_case):
    runner = tmp_path / "runner"
    checkpoint = tmp_path / "checkpoint"
    runner.mkdir()
    checkpoint.mkdir()
    for name in ("verify_assets.py", "common.py"):
        shutil.copy2(ROOT / name, runner / name)
    payload = checkpoint / "weights.bin"
    payload.write_bytes(b"checkpoint weights")
    entry = {"sha256": hashlib.sha256(payload.read_bytes()).hexdigest()}
    if asset_case == "missing_sha":
        entry = {"bytes": payload.stat().st_size}
    elif asset_case == "invalid_type":
        entry = "invalid manifest entry"
    elif asset_case == "corrupted":
        payload.write_bytes(b"different weights")
    data = {"files": {payload.name: entry}}
    if asset_case.startswith("optional_"):
        source = tmp_path / "source.jsonl"
        data["source"] = {"file": source.name, "sha256": hashlib.sha256(b"original source").hexdigest()}
        if asset_case == "optional_corrupted":
            source.write_bytes(b"changed source")
    manifest = checkpoint / "checkpoint_manifest.json"
    manifest.write_text(json.dumps(data))
    (runner / "asset_manifest.json").write_text(
        json.dumps(
            {
                "model": ROOT.name,
                "files": [
                    {
                        "root": "checkpoint",
                        "path": manifest.name,
                        "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                        "manifest": True,
                    }
                ],
            }
        )
    )
    result = subprocess.run(
        [sys.executable, str(runner / "verify_assets.py"), ROOT.name, str(checkpoint), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    if asset_case in ("sha_only", "optional_missing"):
        assert result.returncode == 0, result.stderr
        assert f"verified=2 skipped={int(asset_case == 'optional_missing')}" in result.stdout
        if asset_case == "optional_missing":
            assert "SKIP optional source provenance" in result.stdout
    else:
        assert result.returncode != 0
        assert (
            "missing SHA256" if asset_case in ("missing_sha", "invalid_type") else "asset mismatch"
        ) in result.stderr


def test_shell_entries_parse():
    for path in ROOT.glob("*.sh"):
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_python_entries_parse():
    for path in ROOT.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))


def test_help_does_not_import_gpu_runtime():
    subprocess.run(
        [sys.executable, str(ROOT / "run_model.py"), "--help"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_existing_output_is_rejected():
    output = ROOT / "asset_manifest.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run_model.py"),
            "--mode",
            "dynamic",
            "--task",
            "infer",
            "--checkpoint",
            str(ROOT),
            "--batches",
            str(ROOT),
            "--output",
            str(output),
            "--device",
            "cpu",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert result.returncode != 0


def test_manifest_is_model_local():
    manifest = json.loads((ROOT / "asset_manifest.json").read_text())
    assert manifest["model"] == "seed_oss"
