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
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent / "aya_expanse"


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
    assert manifest["model"] == "aya_expanse"
