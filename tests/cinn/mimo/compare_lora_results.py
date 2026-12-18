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

"""Compare fixed-input LoRA training runs; retain numerical and speed results separately."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(root):
    runs = [json.loads((root / f"{mode}.json").read_text()) for mode in ("dynamic", "cinn")]
    dynamic, cinn = runs
    identity = (
        "model",
        "source",
        "dtype",
        "gpu",
        "paddle",
        "input_sha256",
        "seq_len",
        "batch_size",
        "lora_rank",
        "steps",
        "warmup",
        "gpu_load_strategy",
        "checkpoint_staging",
        "cpu_offload",
        "compiler_environment",
        "seed",
        "learning_rate",
    )
    for key in identity:
        require(dynamic.get(key) == cinn.get(key), f"Pair metadata differs: {key}")
    require(bool(dynamic.get("input_sha256")), "Missing input hash")
    initial = dynamic.get("initial_parameter_sample_sha256")
    require(
        bool(initial) and initial == cinn.get("initial_parameter_sample_sha256"),
        "Initial parameter samples differ or are missing",
    )
    steps = dynamic["steps"]
    require(isinstance(steps, int) and steps >= 1, "Invalid number of steps")
    for mode, run in zip(("dynamic", "cinn"), runs):
        require(run["state"] == "complete" and run["steps"] == steps, f"Incomplete run: {mode}")
        require(run["mode"] == mode, f"Wrong mode receipt: {mode}")
        require(run.get("trainable_updated") and run.get("adapter_updated"), "Adapters did not update")
        require(run["seconds"] > 0 and np.isfinite(run["seconds"]), "Invalid duration")
        stats = run.get("first_step_gradients", {})
        require(
            all(stats.get(key) for key in ("finite", "any_nonzero", "all_present")),
            "Missing, nonfinite or zero first-step gradients",
        )
        with (root / f"{mode}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        require([int(r["step"]) for r in rows] == list(range(1, steps + 1)), "Invalid CSV steps")
        require([float(r["loss"]) for r in rows] == run["losses"], "CSV/JSON loss mismatch")
        require(len(run["losses"]) == steps and np.isfinite(run["losses"]).all(), "Invalid loss")
    losses = [np.asarray(r["losses"], dtype="float64") for r in runs]
    first = [np.asarray(r["first_20_update_losses"][:10], dtype="float64") for r in runs]
    require(first[0].size == first[1].size and first[0].size > 0, "Missing first-step losses")
    first_difference = float(np.abs(first[0] - first[1]).max())
    with np.load(root / "dynamic_diagnostics.npz") as d, np.load(root / "cinn_diagnostics.npz") as c:
        names = {k for k in d.files if k.startswith("gradient_")}
        require(
            bool(names) and names == {k for k in c.files if k.startswith("gradient_")},
            "Missing or mismatched gradient samples",
        )
        gradient_difference = 0.0
        for name in names:
            require(d[name].shape == c[name].shape, "Gradient sample shapes differ")
            require(np.isfinite(d[name]).all() and np.isfinite(c[name]).all(), "Nonfinite gradient samples")
            gradient_difference = max(gradient_difference, float(np.abs(d[name].astype("float64") - c[name]).max()))
    tail = min(100, steps)
    tail_mae = float(np.abs(losses[0][-tail:] - losses[1][-tail:]).mean())
    tail_limit = max(0.001, float(abs(losses[0][-tail:].mean())) * 0.05)
    passed = first_difference <= 1e-4 and gradient_difference <= 1e-3 and tail_mae <= tail_limit
    return dict(
        numerical_passed=bool(passed),
        steps=steps,
        long_run=steps >= 1000,
        first_loss_max_abs=first_difference,
        gradient_sample_max_abs=gradient_difference,
        tail_loss_mae=tail_mae,
        tail_loss_mae_limit=tail_limit,
        step_401_500_mean=[float(x[400:500].mean()) for x in losses] if steps >= 500 else None,
        dynamic_samples_per_second=dynamic["samples_per_second"],
        cinn_samples_per_second=cinn["samples_per_second"],
        throughput_gain_percent=(dynamic["seconds"] / cinn["seconds"] - 1) * 100,
        scope="fixed-input LoRA compiler regression; not full-dataset convergence",
        initial_parameter_identity="16 values per parameter, not a complete checkpoint digest",
        criteria=dict(first_loss_atol=1e-4, gradient_sample_atol=1e-3, tail_absolute_floor=0.001, tail_relative=0.05),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists")
    report = compare(args.results)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["numerical_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
