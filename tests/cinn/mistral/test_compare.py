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

"""Check that paired-result validation rejects invalid or incomplete evidence."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("mistral_cinn_entry", Path(__file__).with_name("run.py"))
ENTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENTRY)


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        metadata = dict(
            steps=2,
            profile="tiny",
            layers=2,
            hidden_size=16,
            vocab_size=64,
            parameters=123,
            seed=23,
            dtype="float32",
            batch_size=2,
            sequence_length=8,
            warmup=1,
            infer_warmup=1,
            iterations=2,
            paddle_version="test",
            paddle_commit="test",
            cuda_version="test",
            cudnn_version="test",
            gpu="test",
            identity={"checkpoint": "same"},
            task="all",
            losses=[2.0, 1.0],
            scope="fixture",
            inference_ms=1.0,
            training_samples_per_second=2.0,
        )
        for backend in ("dynamic", "cinn"):
            path = self.root / backend
            path.mkdir()
            (path / "result.json").write_text(json.dumps(metadata))
            (path / "run.log").write_text("Compiling subgraph with CINN backend" if backend == "cinn" else "eager")
            np.savez(path / "logits.npz", logits=np.ones((2, 8, 64), dtype="float32"))
            np.savez(path / "gradients.npz", weight=np.ones((16, 16), dtype="float32"))

    def compare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return ENTRY.compare(self.root)

    def update(self, **changes):
        path = self.root / "cinn/result.json"
        report = json.loads(path.read_text())
        report.update(changes)
        path.write_text(json.dumps(report))

    def test_matching_evidence(self):
        self.assertTrue(self.compare()["passed"])

    def test_different_checkpoint_rejected(self):
        self.update(identity={"checkpoint": "different"})
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            self.compare()

    def test_missing_compilation_rejected(self):
        (self.root / "cinn/run.log").write_text("compiler enabled, no compilation evidence")
        self.assertFalse(self.compare()["passed"])

    def test_missing_loss_step_rejected(self):
        self.update(losses=[2.0])
        self.assertFalse(self.compare()["passed"])

    def test_nonfinite_and_missing_gradients_rejected(self):
        for artifact in ("nonfinite", "missing"):
            with self.subTest(artifact=artifact):
                data = {"weight": np.array([np.nan], dtype="float32")} if artifact == "nonfinite" else {}
                np.savez(self.root / "cinn/gradients.npz", **data)
                self.assertFalse(self.compare()["passed"])

    def test_dynamic_compilation_rejected(self):
        (self.root / "dynamic/run.log").write_text("Compiling subgraph with CINN backend")
        self.assertFalse(self.compare()["passed"])


if __name__ == "__main__":
    unittest.main()
