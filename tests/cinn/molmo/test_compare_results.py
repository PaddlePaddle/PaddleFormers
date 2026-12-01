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

"""Synthetic negative tests for the comparison gate, not model acceptance data."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class CompareResultsTest(unittest.TestCase):
    def test_training_regressions_fail_even_with_python_optimization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ("dynamic", "cinn"):
                for task in ("train", "infer"):
                    folder = root / f"{mode}-{task}"
                    folder.mkdir()
                    metadata = dict(
                        start_step=0,
                        steps=1,
                        checkpoint_sha256="same",
                        initial_parameter_hash="same",
                        source_commit="same",
                        dataset_sha256="same",
                    )
                    (folder / "run.json").write_text(json.dumps(metadata))
                    np.savez(folder / "inputs.npz", ids=np.array([1, 2]))
                    if task == "train":
                        (folder / "loss.jsonl").write_text(json.dumps(dict(step=0, loss=1.0)) + "\n")
                        np.savez(folder / "grads.npz", weight=np.array([1.0], dtype="float32"))
                    else:
                        np.save(folder / "logits.npy", np.array([1.0], dtype="float32"))
                        (folder / "inference.json").write_text(json.dumps(dict(median_ms=1.0)))
            command = [sys.executable, "-O", str(Path(__file__).with_name("compare_results.py")), str(root)]
            baseline = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            loss_path = root / "cinn-train/loss.jsonl"
            loss_path.write_text(json.dumps(dict(step=0, loss=1.1)) + "\n")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Training loss mismatch", result.stderr)
            loss_path.write_text(json.dumps(dict(step=0, loss=1.0)) + "\n")
            np.savez(root / "cinn-train/grads.npz", weight=np.array([1.1], dtype="float32"))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Gradient mismatch: weight", result.stderr)
            # A caller may explicitly allow a relative error for large gradients.
            # The old absolute-only default must still reject this example.
            np.savez(root / "dynamic-train/grads.npz", weight=np.array([1000.0], dtype="float32"))
            np.savez(root / "cinn-train/grads.npz", weight=np.array([1000.0078125], dtype="float32"))
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            relative_command = command + ["--grad-rtol", "1e-5"]
            result = subprocess.run(relative_command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["tolerances"]["grad_rtol"], 1e-5)
            self.assertEqual(report["gradient_diagnostics"]["weight"]["max_abs_diff"], 0.0078125)
            for reference, actual in ((0.1, 0.1078125), (0.001, 0.0), (1.0, float("nan"))):
                with self.subTest(reference=reference, actual=actual):
                    np.savez(root / "dynamic-train/grads.npz", weight=np.array([reference], dtype="float32"))
                    np.savez(root / "cinn-train/grads.npz", weight=np.array([actual], dtype="float32"))
                    result = subprocess.run(relative_command, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
            for invalid in ("-1", "nan", "inf"):
                result = subprocess.run(command + ["--grad-rtol=" + invalid], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
