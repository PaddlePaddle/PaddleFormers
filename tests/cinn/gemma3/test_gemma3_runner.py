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

import hashlib
import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
RUNNER = ROOT / "run_model.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("gemma3_cinn_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_import_does_not_import_paddle():
    had_paddle = "paddle" in sys.modules
    namespace = runpy.run_path(str(RUNNER), run_name="gemma3_cinn_runner")
    assert callable(namespace["main"])
    if not had_paddle:
        assert "paddle" not in sys.modules


def test_cli_defaults_and_validation():
    runner = load_runner()
    args = runner.parse_args(
        [
            "--mode",
            "dynamic",
            "--task",
            "train",
            "--checkpoint",
            "/tmp/checkpoint",
            "--batches",
            "/tmp/batches",
            "--output",
            "/tmp/results",
        ]
    )
    assert (args.steps, args.warmup_steps, args.learning_rate, args.trial) == (500, 20, 1e-6, 1)

    with pytest.raises(SystemExit):
        runner.parse_args(
            [
                "--mode",
                "cinn",
                "--task",
                "train",
                "--checkpoint",
                "/tmp/checkpoint",
                "--batches",
                "/tmp/batches",
                "--steps",
                "2",
                "--warmup-steps",
                "2",
                "--output",
                "/tmp/results",
            ]
        )


def test_backend_flags_are_mode_specific(monkeypatch):
    runner = load_runner()
    for mode, expected in (("dynamic", False), ("cinn", True)):
        assert runner.configure_backend(mode) is expected
        assert os.environ["FLAGS_use_cinn"] == ("true" if expected else "false")
        assert os.environ["FLAGS_prim_all"] == ("true" if expected else "false")


@pytest.mark.parametrize("recorded_bytes", (None, 12345))
def test_batch_verification_uses_recorded_hash_and_optional_size(tmp_path, recorded_bytes):
    verifier = runpy.run_path(str(ROOT / "verify_assets.py"))
    directory = tmp_path / "fixed-train"
    directory.mkdir()
    batch = directory / "batch.npz"
    batch.write_bytes(b"fixed batch bytes")
    record = {"batch": batch.name, "sha256": hashlib.sha256(batch.read_bytes()).hexdigest()}
    if recorded_bytes is not None:
        record["bytes"] = recorded_bytes
    (directory / "manifest.json").write_text(json.dumps({"records": [record]}))
    verify = verifier["verify_data_manifest"]
    if recorded_bytes is not None:
        with pytest.raises(ValueError, match="Asset mismatch"):
            verify(tmp_path, "fixed-train/manifest.json")
    else:
        verify(tmp_path, "fixed-train/manifest.json")
        batch.write_bytes(b"changed batch bytes")
        with pytest.raises(ValueError, match="Asset mismatch"):
            verify(tmp_path, "fixed-train/manifest.json")
        batch.unlink()
        with pytest.raises(FileNotFoundError):
            verify(tmp_path, "fixed-train/manifest.json")
