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

"""Explicit CPU checks; no model download or GPU launch."""
import copy
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_results import compare_losses


class ComparisonTest(unittest.TestCase):
    def rows(self):
        return [{"step": i, "loss": 1 / i, "input_hashes": {"input_ids": str(i)}} for i in range(1, 501)]

    def test_identical_500_steps(self):
        result = compare_losses(self.rows(), self.rows(), 500)
        self.assertEqual(result["steps_400_500"]["mean_absolute_difference"], 0)

    def test_rejects_corrupted_runs(self):
        reference = self.rows()
        for field, value in [("loss", float("nan")), ("input_hashes", {}), ("step", 1)]:
            candidate = copy.deepcopy(reference)
            candidate[200][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_losses(reference, candidate, 500)
        with self.assertRaises(ValueError):
            compare_losses(reference, reference[:-1], 500)

    def test_tail_and_early_tolerance_failures(self):
        for index in [0, 450]:
            candidate = self.rows()
            candidate[index]["loss"] += 0.1
            with self.subTest(index=index), self.assertRaises(ValueError):
                compare_losses(self.rows(), candidate, 500)

    def test_import_does_not_load_paddle(self):
        # Other repository tests may already have loaded Paddle in this process.
        script = f"""
import importlib.util
import sys
from pathlib import Path
here = Path({str(HERE)!r})
sys.path.insert(0, str(here))
spec = importlib.util.spec_from_file_location("internlm_cinn_entry", here / "run_model.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert "paddle" not in sys.modules
args = module.parse_args(["--mode", "dynamic", "--task", "train", "--model-path", "/unused", "--output", "/unused"])
assert args.steps == 500
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
