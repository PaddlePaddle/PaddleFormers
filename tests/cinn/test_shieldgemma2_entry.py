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
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent / "shieldgemma2"


def test_shell_entries_parse():
    for path in ROOT.glob("*.sh"):
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_python_entries_parse():
    for path in ROOT.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))


def test_help_does_not_import_gpu_runtime():
    subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--help"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_existing_output_is_rejected():
    output = ROOT / "asset_manifest.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run.py"),
            "--checkpoint",
            str(ROOT),
            "--batches",
            str(ROOT),
            "--task",
            "infer",
            "--mode",
            "dynamic",
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert result.returncode != 0


def test_manifest_is_model_local():
    manifest = json.loads((ROOT / "asset_manifest.json").read_text())
    assert manifest["model"] == "shieldgemma2"


def test_cpu_cinn_is_rejected_before_runtime_import(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    runner = runpy.run_path(str(ROOT / "run.py"))
    with pytest.raises(SystemExit):
        runner["parse_args"](
            [
                "--checkpoint",
                str(tmp_path / "checkpoint"),
                "--batches",
                str(tmp_path / "batches"),
                "--task",
                "infer",
                "--mode",
                "cinn",
                "--device",
                "cpu",
                "--output",
                str(tmp_path / "output"),
            ]
        )
