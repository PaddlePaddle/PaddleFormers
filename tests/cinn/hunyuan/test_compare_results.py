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

"""benchmark_utils / compare_results 的最小单测。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from benchmark_utils import diff_stats, read_latencies, read_losses, speedup, tail_stats


class UtilsTest(unittest.TestCase):
    def test_read_losses_orders_by_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dy.log"
            path.write_text(
                "noise\nCINN_BENCH_LOSS 1 2.0\nCINN_BENCH_LOSS 0 1.0\n", encoding="utf-8"
            )
            self.assertEqual(read_losses(path), [1.0, 2.0])

    def test_read_latencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "infer.log"
            path.write_text(
                "CINN_BENCH_INFER 0 10.0\nCINN_BENCH_INFER 1 12.0\n", encoding="utf-8"
            )
            self.assertEqual(read_latencies(path), [10.0, 12.0])

    def test_diff_and_tail(self):
        reference = [1.0] * 100
        candidate = [1.0] * 90 + [1.02] * 10
        head = diff_stats(reference, candidate)
        tail = tail_stats(reference, candidate, 0.1)
        self.assertAlmostEqual(head["first20_max_abs"], 0.0)
        self.assertAlmostEqual(head["max_abs"], 0.02, places=6)
        self.assertAlmostEqual(tail["tail_mean_abs"], 0.02, places=6)
        self.assertAlmostEqual(tail["tail_relative"], 0.02, places=6)

    def test_speedup(self):
        self.assertAlmostEqual(speedup(100.0, 80.0), 1.25)


if __name__ == "__main__":
    unittest.main()
