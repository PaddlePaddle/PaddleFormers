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

"""Unit tests for the pure numerical comparator in compare_results.py."""

import importlib.util
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "diff_transformer_compare_results", HERE / "compare_results.py"
)
compare_results = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare_results)


def make_rows(steps, delta=1e-6, *, sha="fixed-input", bad_step=None, bad_sha=None):
    dynamic = []
    cinn = []
    for step in range(1, steps + 1):
        d_sha = bad_sha if bad_sha is not None and step == 1 else sha
        dynamic.append(
            {
                "step": bad_step if bad_step is not None and step == 1 else step,
                "loss": 5.0,
                "input_sha256": d_sha,
            }
        )
        cinn.append({"step": step, "loss": 5.0 + delta, "input_sha256": sha})
    return dynamic, cinn


def test_compare_losses_passes_within_tolerance():
    dynamic, cinn = make_rows(100)
    result = compare_results.compare_losses(dynamic, cinn, 100)
    assert result["steps"] == 100
    assert result["early_max_absolute_difference"] <= compare_results.LOSS_EARLY_MAX
    assert result["tail_mean_absolute_difference"] <= compare_results.LOSS_TAIL_MEAN
    assert result["mean_absolute_difference"] <= compare_results.LOSS_OVERALL_MEAN


def test_early_loss_difference_exceeds_tolerance():
    dynamic, cinn = make_rows(100, delta=0.0)
    for row in cinn[:5]:
        row["loss"] = 5.02
    with pytest.raises(ValueError, match="Early loss difference"):
        compare_results.compare_losses(dynamic, cinn, 100)


def test_tail_loss_difference_exceeds_tolerance():
    dynamic, cinn = make_rows(200, delta=0.0)
    for row in cinn[-100:]:
        row["loss"] = 5.02
    with pytest.raises(ValueError, match="Tail loss difference"):
        compare_results.compare_losses(dynamic, cinn, 200)


def test_missing_steps_fails():
    dynamic, cinn = make_rows(99)
    with pytest.raises(ValueError, match="Missing training loss steps"):
        compare_results.compare_losses(dynamic, cinn, 100)


def test_unordered_steps_fail():
    dynamic, cinn = make_rows(100, bad_step=2)
    with pytest.raises(ValueError, match="Duplicated or unordered loss steps"):
        compare_results.compare_losses(dynamic, cinn, 100)


def test_input_hash_mismatch_fails():
    dynamic, cinn = make_rows(100, bad_sha="different-input")
    with pytest.raises(ValueError, match="Input mismatch at step 1"):
        compare_results.compare_losses(dynamic, cinn, 100)


def test_nonfinite_loss_fails():
    dynamic, cinn = make_rows(100)
    cinn[0]["loss"] = math.nan
    with pytest.raises(ValueError, match="Nonfinite loss at step 1"):
        compare_results.compare_losses(dynamic, cinn, 100)


def test_tolerance_table_matches_acceptance_json():
    import json

    acceptance = json.loads((HERE / "acceptance.json").read_text(encoding="utf-8"))
    assert acceptance["tolerances"] == compare_results.TOLERANCES
