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

"""CPU regression checks for dataset, paired-run validation and shell entry points."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_utils import dataset_hashes, read_steps
from compare_results import compare
from prepare_data import prepare_data


def save_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def paired_results(tmp_path):
    for task in ("train", "infer"):
        for label, mode in (("dy", "dynamic"), ("cinn", "cinn")):
            directory = tmp_path / (task + "_log") / label
            directory.mkdir(parents=True)
            meta = dict(
                task=task,
                mode=mode,
                checkpoint={"weight": "shared"},
                dataset={"data": "shared"},
                source_commit="commit",
                source_diff_sha256="diff",
                scripts={"runner": "shared"},
                precision="float32",
                seed=23,
                batch_size=1,
                paddle="3.4",
                paddle_commit="paddle",
                cuda="12.9",
                cudnn="9",
                gpu="A100",
                warmup=1,
                steps=500,
                iterations=2,
                training_config={"learning_rate": 1e-6},
                input_sha256="inputs",
                cinn_regions=["vision", "language"] if mode == "cinn" else [],
            )
            save_json(directory / "runtime.json", meta)
            save_json(directory / "completed.json", {"done": True})
            count = 500 if task == "train" else 2
            rows = []
            for step in range(1, count + 1):
                row = dict(step=step, elapsed_s=0.5 if label == "cinn" else 1.0)
                if task == "train":
                    row.update(loss=1.0 / step, samples=1, batch_sha256=str(step))
                rows.append(row)
            (directory / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            if task == "infer":
                np.savez_compressed(directory / "logits-first20.npz", logits=np.ones((1, 20, 4)))
                np.save(directory / "argmax.npy", np.zeros((1, 24), dtype="int64"))
    return tmp_path


def test_comparison_uses_inclusive_window_and_correct_speedup(paired_results):
    report = compare(paired_results)
    assert report["passed"]
    expected = np.mean([1.0 / step for step in range(400, 501)])
    assert report["training"]["mean_loss"]["dy"] == pytest.approx(expected)
    assert report["training"]["fps"] == {"dy": 1.0, "cinn": 2.0}
    assert report["inference"]["throughput_improvement_percent"] == pytest.approx(100.0)
    assert report["inference"]["latency_reduction_percent"] == pytest.approx(50.0)
    assert (paired_results / "loss.csv").is_file()


@pytest.mark.parametrize("change", ("checkpoint", "batch_order", "truncated", "nonfinite", "argmax"))
def test_comparison_detects_invalid_pairs(paired_results, change):
    directory = paired_results / "train_log/cinn"
    if change == "checkpoint":
        path = directory / "runtime.json"
        metadata = json.loads(path.read_text())
        metadata["checkpoint"] = {"weight": "different"}
        save_json(path, metadata)
    elif change == "argmax":
        np.save(paired_results / "infer_log/cinn/argmax.npy", np.ones((1, 24), dtype="int64"))
        assert not compare(paired_results)["passed"]
        return
    else:
        path = directory / "steps.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if change == "batch_order":
            rows[0]["batch_sha256"] = "different"
        elif change == "truncated":
            rows.pop()
        else:
            rows[-1]["loss"] = float("nan")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        compare(paired_results)


def test_prepare_data_and_image_integrity(tmp_path):
    output = tmp_path / "data"
    prepare_data(output)
    rows = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 112
    assert all(row["text_info"][0]["tag"] == "mask" and row["text_info"][1]["tag"] == "no_mask" for row in rows)
    dataset_hashes(output)
    image = output / "images/000.png"
    image.write_bytes(image.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        dataset_hashes(output)


def test_duplicate_steps_rejected(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_text("\n".join(json.dumps({"step": 1, "elapsed_s": 1}) for _ in range(2)), encoding="utf-8")
    with pytest.raises(ValueError):
        read_steps(path, 2)


def test_shell_propagates_python_failure_and_preserves_existing_logs(tmp_path):
    bash = shutil.which("bash") or os.environ.get("TEST_BASH")
    if not bash:
        pytest.skip("bash is required for shell entry checks")
    executable = tmp_path / "fail-python.sh"
    executable.write_text("#!/usr/bin/env bash\nprintf 'runner failed\\n'\nexit 7\n", encoding="utf-8")
    executable.chmod(0o755)
    results = tmp_path / "results"
    env = dict(
        os.environ,
        MODEL_DIR="model",
        DATA_DIR="data",
        RESULTS_DIR=results.as_posix(),
        PYTHON_BIN=executable.as_posix(),
    )
    entry = Path(__file__).parent / "train.sh"
    first = subprocess.run([bash, entry.as_posix()], env=env, capture_output=True, text=True)
    assert first.returncode == 7, first.stderr
    log = results / "train_log/dy.log"
    assert "runner failed" in log.read_text()
    before = log.read_bytes()
    second = subprocess.run([bash, entry.as_posix()], env=env, capture_output=True, text=True)
    assert second.returncode == 2
    assert log.read_bytes() == before
