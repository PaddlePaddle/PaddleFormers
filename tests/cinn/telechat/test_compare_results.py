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

"""Synthetic negative tests for the TeleChat comparison gate, not model acceptance data."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

IDENTITY = {
    "initial_checkpoint_sha256": "same",
    "initial_parameter_sha256": "same",
    "input_sha256": "same",
    "asset_manifest_sha256": "same",
    "source_commit": "same",
    "source_diff_sha256": "same",
    "script_sha256": "same",
    "shell_sha256": "same",
    "model_sha256": "same",
    "acceptance_sha256": "same",
    "paddle_commit": "same",
    "precision": "FP32",
    "config": {"n_layer": 1},
    "seed": 42,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "batch": 1,
    "sequence_length": 64,
    "steps": 4,
    "warmup": 2,
    "boundary": "SOT",
    "label_policy": "next-token",
    "initialization": "random depth-only; NOT pretrained",
}
MARKER = "Compiling subgraph with CINN backend"


def write_run(root, mode, task, steps=4, warmup=2, loss=1.0, ms=10.0):
    folder = root / f"{mode}-{task}"
    folder.mkdir()
    metadata = dict(IDENTITY, status="completed", mode=mode, task=task, steps=steps, warmup=warmup)
    (folder / "result.json").write_text(json.dumps(metadata))
    with (folder / "steps.jsonl").open("w") as log:
        for step in range(steps):
            row = dict(step=step, ms=ms, warmup=step < warmup, gradient_diagnostic=False)
            if task == "train":
                row["loss"] = loss
            log.write(json.dumps(row) + "\n")
    log_text = (MARKER + "\n") if mode == "cinn" else "dynamic graph only\n"
    (root / f"{mode}-{task}.log").write_text(log_text)
    if task == "train":
        np.savez(folder / "gradient_samples.npz", weight=np.array([1.0], dtype="float32"))
    else:
        logits = np.lib.format.open_memmap(folder / "logits.npy", mode="w+", dtype="float32", shape=(1, 64, 120000))
        logits[0, 0, :4] = 0.5
        logits.flush()
        np.save(folder / "first_argmax.npy", np.zeros((1, 64), dtype="int64"))


class CompareResultsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for mode in ("dynamic", "cinn"):
            for task in ("train", "infer"):
                write_run(self.root, mode, task)

    def run_compare(self):
        return subprocess.run(
            [sys.executable, str(Path(__file__).with_name("compare_results.py")), str(self.root)],
            capture_output=True,
            text=True,
        )

    def test_matching_results_pass(self):
        result = self.run_compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"status": "passed"', result.stdout)
        comparison = json.loads((self.root / "comparison.json").read_text())
        self.assertEqual(comparison["status"], "passed")
        self.assertEqual(comparison["train"]["dynamic_ms"], 10.0)

    def test_loss_over_threshold_fails(self):
        path = self.root / "cinn-train/steps.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["loss"] = 1.1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Training loss mismatch", result.stderr)

    def test_missing_step_fails(self):
        path = self.root / "cinn-train/steps.jsonl"
        rows = path.read_text().splitlines()
        path.write_text("\n".join(rows[:-1]) + "\n")
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid step sequence", result.stderr)

    def test_identity_hash_mismatch_fails(self):
        path = self.root / "cinn-train/result.json"
        metadata = json.loads(path.read_text())
        metadata["initial_checkpoint_sha256"] = "different"
        path.write_text(json.dumps(metadata))
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Metadata mismatch: train/initial_checkpoint_sha256", result.stderr)

    def test_nonfinite_logits_fail(self):
        path = self.root / "cinn-infer/logits.npy"
        logits = np.load(path, mmap_mode="r+")
        logits[0, 0, 0] = np.nan
        logits.flush()
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Nonfinite inference logits", result.stderr)

    def test_empty_timing_window_fails(self):
        for mode in ("dynamic", "cinn"):
            path = self.root / f"{mode}-infer/result.json"
            metadata = json.loads(path.read_text())
            metadata["warmup"] = metadata["steps"]
            path.write_text(json.dumps(metadata))
            rows = [json.loads(line) for line in (self.root / f"{mode}-infer/steps.jsonl").read_text().splitlines()]
            for row in rows:
                row["warmup"] = True
            (self.root / f"{mode}-infer/steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No timed steps after warmup", result.stderr)

    def test_gradient_mismatch_fails(self):
        np.savez(self.root / "cinn-train/gradient_samples.npz", weight=np.array([1.1], dtype="float32"))
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Gradient mismatch: weight", result.stderr)


if __name__ == "__main__":
    unittest.main()
