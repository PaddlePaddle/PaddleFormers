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
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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
    assert manifest["model"] == "aya_expanse"


@pytest.mark.parametrize("entry_kind", ("sha_only", "corrupted", "missing_sha", "invalid_type"))
def test_nested_assets_require_sha256_without_byte_count(tmp_path, entry_kind):
    runner = tmp_path / "runner"
    checkpoint = tmp_path / "checkpoint"
    runner.mkdir()
    checkpoint.mkdir()
    for name in ("verify_assets.py", "common.py"):
        shutil.copy2(ROOT / name, runner / name)
    payload = checkpoint / "weights.bin"
    payload.write_bytes(b"checkpoint weights")
    entry = {"sha256": hashlib.sha256(payload.read_bytes()).hexdigest()}
    if entry_kind == "missing_sha":
        entry = {"bytes": payload.stat().st_size}
    elif entry_kind == "invalid_type":
        entry = "invalid manifest entry"
    elif entry_kind == "corrupted":
        payload.write_bytes(b"different weights")
    manifest = checkpoint / "checkpoint_manifest.json"
    manifest.write_text(json.dumps({"files": {payload.name: entry}}))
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
    if entry_kind == "sha_only":
        assert result.returncode == 0, result.stderr
        assert "ASSETS_OK" in result.stdout
    else:
        assert result.returncode != 0
        assert ("asset mismatch" if entry_kind == "corrupted" else "missing SHA256") in result.stderr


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
    for path, values, mode in zip(paths, ([1.0, -1.0], [-1.0, 1.0]), ("dynamic", "cinn")):
        output = path.with_suffix(".npz")
        np.savez(output, batch_0=np.asarray(values, dtype="float32"))
        path.write_text(
            json.dumps(
                {
                    "model": ROOT.name,
                    "task": "infer",
                    "mode": mode,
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


@pytest.mark.parametrize("modes", (("dynamic", "dynamic"), ("cinn", "cinn"), ("cinn", "dynamic"), (None, "cinn")))
def test_comparison_requires_distinct_modes_in_argument_order(tmp_path, modes):
    compare = importlib.import_module(f"tests.cinn.{ROOT.name}.compare_results").compare
    paths = [tmp_path / "left.json", tmp_path / "right.json"]
    for path, mode in zip(paths, modes):
        path.write_text(
            json.dumps(
                {"model": ROOT.name, "task": "train", "mode": mode, "steps": 1, "records": [{"step": 0, "loss": 1.0}]}
            )
        )
    with pytest.raises(ValueError, match="dynamic result"):
        compare(*paths)


@pytest.mark.parametrize("suffix", (".logits.npz", ".npz"))
def test_package_comparison_supports_unlisted_logits_archives(tmp_path, suffix):
    compare = importlib.import_module(f"tests.cinn.{ROOT.name}.compare_results").compare
    importlib.import_module(f"tests.cinn.{ROOT.name}.verify_assets")
    paths = [tmp_path / "dynamic.json", tmp_path / "cinn.json"]
    for path, mode in zip(paths, ("dynamic", "cinn")):
        np.savez(path.with_suffix(suffix), batch_0=np.asarray([1.0, -1.0], dtype="float32"))
        path.write_text(
            json.dumps({"model": ROOT.name, "task": "infer", "mode": mode, "steps": 1, "records": [{"step": 0}]})
        )
    report = compare(*paths)
    assert report["logits_arrays"] == 1
    assert report["logits_max_abs_difference"] == 0.0
