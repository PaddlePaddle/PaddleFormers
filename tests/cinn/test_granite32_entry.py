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

import numpy as np
import pytest

ROOT = Path(__file__).parent / "granite32"


def test_shell_entries_parse():
    for path in ROOT.glob("*.sh"):
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_python_entry_compiles():
    for path in ROOT.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))


def test_help_does_not_import_gpu_runtime():
    subprocess.run(
        [sys.executable, str(ROOT / "run_model.py"), "--help"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@pytest.mark.parametrize("existing_name", ("existing.json", "existing.logits.npz"))
def test_existing_output_is_rejected(tmp_path, existing_name):
    output = tmp_path / "existing.json"
    existing = tmp_path / existing_name
    existing.write_text("existing result\n")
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
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "new output and 0 <= warmup < steps" in result.stderr
    assert existing.read_text() == "existing result\n"


def test_manifest_is_model_local():
    manifest = json.loads((ROOT / "asset_manifest.json").read_text())
    assert manifest["model"] == "granite32"


def test_comparison_accepts_final_window_loss_alignment(tmp_path):
    paths = [tmp_path / "dynamic.json", tmp_path / "cinn.json"]
    for path, mode in zip(paths, ("dynamic", "cinn")):
        losses = [1.0] * 10 if mode == "dynamic" else [1.01] * 9 + [1.0001]
        path.write_text(
            json.dumps(
                {
                    "model": ROOT.name,
                    "task": "train",
                    "mode": mode,
                    "steps": 10,
                    "records": [{"step": step, "loss": loss} for step, loss in enumerate(losses)],
                }
            )
        )
    result = subprocess.run(
        [sys.executable, str(ROOT / "compare_results.py"), *map(str, paths)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["final_window_steps"] == 1
    assert report["loss_max_abs_difference"] > report["loss_atol"]


def test_comparison_rejects_different_finite_logits(tmp_path):
    paths = [tmp_path / "dynamic.json", tmp_path / "cinn.json"]
    for path, values in zip(paths, ([1.0, -1.0], [-1.0, 1.0])):
        output = path.with_suffix(".npz")
        np.savez(output, batch_0=np.asarray(values, dtype="float32"))
        path.write_text(
            json.dumps(
                {
                    "model": ROOT.name,
                    "task": "infer",
                    "steps": 1,
                    "records": [{"step": 0, "max_abs_logit": 1.0}],
                    "logits_file": output.name,
                }
            )
        )
    result = subprocess.run(
        [sys.executable, str(ROOT / "compare_results.py"), *map(str, paths)], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Not equal to tolerance" in result.stderr
