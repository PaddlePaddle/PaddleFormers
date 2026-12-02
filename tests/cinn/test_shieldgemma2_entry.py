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
import importlib.util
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


def load_source_snapshot():
    spec = importlib.util.spec_from_file_location("shieldgemma2_source_snapshot", ROOT / "source_snapshot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_snapshot_accepts_new_commits_and_rejects_model_changes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(source), "config", "user.email", "test@example.com"], check=True)
    model = source / "model.py"
    model.write_text("model_source = 1\n")
    subprocess.run(["git", "-C", str(source), "add", "model.py"], check=True)
    subprocess.run(["git", "-C", str(source), "commit", "--quiet", "-m", "Add model source"], check=True)
    lock = tmp_path / "source-lock.json"
    lock.write_text(json.dumps({"files_sha256": {"model.py": hashlib.sha256(model.read_bytes()).hexdigest()}}))
    snapshot = load_source_snapshot()
    first = snapshot.source_state(source, lock)

    (source / "README.md").write_text("Checkpoint documentation\n")
    subprocess.run(["git", "-C", str(source), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(source), "commit", "--quiet", "-m", "Document checkpoint"], check=True)
    second = snapshot.source_state(source, lock)
    assert first["source_commit"] != second["source_commit"]
    assert first["model_source_sha256"] == second["model_source_sha256"]

    model.write_text("model_source = 2\n")
    with pytest.raises(ValueError, match="SHA256 differs"):
        snapshot.source_state(source, lock)


def test_source_snapshot_matches_submission_checkout():
    state = load_source_snapshot().source_state(ROOT.parents[2])
    assert len(state["model_source_sha256"]) == 3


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
