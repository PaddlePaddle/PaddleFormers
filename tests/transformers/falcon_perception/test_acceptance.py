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

"""Acceptance checks must reject short prefixes and differences outside the last prompt token."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().with_name("reference_comparison.py")
spec = importlib.util.spec_from_file_location("falcon_comparison", SCRIPT)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_forward_checks_every_prompt_position(tmp_path):
    a = np.zeros([1, 3, 7], dtype="float32")
    b = a.copy()
    b[0, 0, 4] = 0.011
    np.save(tmp_path / "reference.npy", a)
    np.save(tmp_path / "actual.npy", b)
    result = comparison.compare_forward_logits(tmp_path / "reference.npy", tmp_path / "actual.npy", 0.01)
    assert not result["passed"] and result["max_abs"] > 0.01
    b[0, 0, 4] = 0.009
    np.save(tmp_path / "actual.npy", b)
    assert comparison.compare_forward_logits(tmp_path / "reference.npy", tmp_path / "actual.npy", 0.01)["passed"]


def test_forward_reports_first_twenty_positions_separately(tmp_path):
    reference = np.zeros([1, 25, 7], dtype="float32")
    actual = reference.copy()
    actual[:, :20] = 0.001
    actual[:, 20:] = 0.02
    np.save(tmp_path / "reference.npy", reference)
    np.save(tmp_path / "actual.npy", actual)
    result = comparison.compare_forward_logits(tmp_path / "reference.npy", tmp_path / "actual.npy", 0.01)
    assert not result["passed"]  # A matching prefix must not hide later differences.
    prefix = result["first_20_positions"]
    assert prefix["positions"] == 20 and prefix["shape"] == [1, 20, 7]
    assert prefix["mean_abs"] == pytest.approx(0.001)
    assert prefix["max_abs"] == pytest.approx(0.001)
    assert prefix["per_position_mean_abs"] == pytest.approx([0.001] * 20)


def test_forward_rejects_missing_or_nonfinite_logits(tmp_path):
    assert not comparison.compare_forward_logits(tmp_path / "a.npy", tmp_path / "b.npy", 0.01)["passed"]
    np.save(tmp_path / "a.npy", np.full([1, 1, 2], np.nan, dtype="float32"))
    np.save(tmp_path / "b.npy", np.full([1, 1, 2], np.nan, dtype="float32"))
    assert not comparison.compare_forward_logits(tmp_path / "a.npy", tmp_path / "b.npy", 0.01)["passed"]


@pytest.mark.parametrize("length", [0, 8, 9])
def test_short_generation_does_not_pass_ten_token_requirement(length):
    result = comparison.compare_generation(list(range(length)), list(range(length)))
    assert not result["passed"] and not result["sufficient_tokens"]


def test_generation_checks_exactly_first_ten_real_tokens():
    assert comparison.compare_generation(list(range(12)), list(range(10)) + [99, 100])["passed"]
    result = comparison.compare_generation(list(range(12)), list(range(9)) + [99, 10, 11])
    assert not result["passed"] and result["first_mismatch_index"] == 9


def test_generated_tokens_are_taken_from_decode_inputs(tmp_path):
    np.savez(tmp_path / "step_000.npz", input_tokens=np.array([[12, 34]]), logits=np.array([[0.0, 1.0]]))
    np.savez(tmp_path / "step_001.npz", input_tokens=np.array([[1]]), logits=np.array([[1.0, 0.0]]))
    manifest = {"trace_files": ["step_000.npz", "step_001.npz"], "generated_tokens": [1]}
    assert comparison.read_generated_tokens(tmp_path, manifest) == [1]
    manifest["generated_tokens"] = [0]
    with pytest.raises(ValueError, match="Manifest tokens differ"):
        comparison.read_generated_tokens(tmp_path, manifest)


def test_additional_diagnostics_do_not_override_user_acceptance(tmp_path, monkeypatch):
    metadata = dict(
        dtype="float32",
        image="same.png",
        query="cat",
        min_dimension=256,
        max_dimension=512,
        max_new_tokens=64,
        predictions=[],
        generated_tokens=list(range(10)),
        trace_files=[f"step_{i:03d}.npz" for i in range(11)],
    )
    for name in ["reference", "actual"]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps(metadata))
        np.save(folder / "prefill_logits.npy", np.zeros([1, 2, 3], dtype="float32"))
        for i, filename in enumerate(metadata["trace_files"]):
            np.savez(
                folder / filename,
                input_tokens=np.array([[20, 21]]) if i == 0 else np.array([[i - 1]]),
                logits=np.zeros([1, 3], dtype="float32"),
            )
    args = [
        "reference_comparison.py",
        "--reference",
        str(tmp_path / "reference"),
        "--actual",
        str(tmp_path / "actual"),
        "--report",
        str(tmp_path / "report.json"),
    ]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as error:
        comparison.main()
    result = json.loads((tmp_path / "report.json").read_text())
    assert error.value.code == 0 and result["passed"]
    assert not result["diagnostics_passed"]  # Missing optional feature dumps.
    monkeypatch.setattr("sys.argv", args + ["--strict-diagnostics"])
    with pytest.raises(SystemExit) as error:
        comparison.main()
    assert error.value.code == 1


def test_mask_validation_and_matching_load_optional_dependencies():
    mask_utils = pytest.importorskip("pycocotools.mask")
    pytest.importorskip("scipy.optimize")
    encoded = mask_utils.encode(np.asfortranarray(np.ones([2, 2], dtype="uint8")))
    prediction = {
        "xy": {"x": 0.5, "y": 0.5},
        "hw": {"h": 0.5, "w": 0.5},
        "mask_rle": {"size": encoded["size"], "counts": encoded["counts"].decode()},
    }
    assert comparison.validate_outputs([prediction])["passed"]
    assert comparison.compare_predictions([prediction], [prediction], 0.99, 0.0)["passed"]
