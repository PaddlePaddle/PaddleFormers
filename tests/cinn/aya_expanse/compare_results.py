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

"""Compare paired checkpoint-backed dynamic and CINN results."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .common import sha256
else:
    from common import sha256


def compare(dynamic_path, cinn_path, loss_atol=1e-3, logits_atol=1e-4):
    paths = [Path(dynamic_path), Path(cinn_path)]
    runs = [json.loads(path.read_text()) for path in paths]
    if [run.get("mode") for run in runs] != ["dynamic", "cinn"]:
        raise ValueError("Expected a dynamic result followed by a CINN result")
    identity = (
        "model",
        "task",
        "dtype",
        "steps",
        "warmup",
        "checkpoint_sha256",
        "batch_manifest_sha256",
        "source_commit",
        "paddle_commit",
        "seed",
        "learning_rate",
    )
    for key in identity:
        if runs[0].get(key) != runs[1].get(key):
            raise ValueError(f"Paired run metadata differs: {key}")
    steps = [[row["step"] for row in run["records"]] for run in runs]
    if not steps[0] or steps[0] != steps[1] or steps[0] != list(range(runs[0]["steps"])):
        raise ValueError("Paired runs require matching nonempty step sequences")
    report = {"task": runs[0]["task"], "steps": len(steps[0])}
    if runs[0]["task"] == "train":
        losses = [np.asarray([row["loss"] for row in run["records"]], dtype="float64") for run in runs]
        if not all(np.isfinite(values).all() for values in losses):
            raise ValueError("Nonfinite training loss")
        differences = np.abs(losses[0] - losses[1])
        window = max(1, (len(differences) + 9) // 10)
        mean_error = float(differences[-window:].mean())
        if mean_error > loss_atol:
            raise ValueError(f"Final 10% mean loss difference {mean_error} exceeds {loss_atol}")
        report.update(
            final_window_steps=window,
            final_window_mean_abs_loss_difference=mean_error,
            loss_max_abs_difference=float(differences.max()),
            loss_atol=loss_atol,
        )
    else:
        maximum = 0.0
        archives = []
        try:
            for path, run in zip(paths, runs):
                if run.get("logits_file"):
                    output = path.parent / run["logits_file"]
                else:
                    output = path.with_suffix(".logits.npz")
                    if not output.is_file():
                        output = path.with_suffix(".npz")
                if not output.is_file():
                    raise ValueError(f"Missing logits archive for result: {path}")
                if run.get("logits_sha256") and sha256(output) != run["logits_sha256"]:
                    raise ValueError(f"Logits file checksum differs: {output}")
                archives.append(np.load(output, allow_pickle=False))
            if not archives[0].files or set(archives[0].files) != set(archives[1].files):
                raise ValueError("Paired logits archives require matching nonempty keys")
            for name in archives[0].files:
                left, right = archives[0][name], archives[1][name]
                if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
                    raise ValueError(f"Invalid logits shape or values: {name}")
                np.testing.assert_allclose(left, right, atol=logits_atol, rtol=0, err_msg=name)
                maximum = max(maximum, float(np.max(np.abs(left - right))))
            report.update(
                logits_arrays=len(archives[0].files), logits_max_abs_difference=maximum, logits_atol=logits_atol
            )
        finally:
            for archive in archives:
                archive.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dynamic", type=Path)
    parser.add_argument("cinn", type=Path)
    parser.add_argument("--loss-atol", type=float, default=1e-3)
    parser.add_argument("--logits-atol", type=float, default=1e-4)
    args = parser.parse_args()
    if any(not np.isfinite(value) or value < 0 for value in (args.loss_atol, args.logits_atol)):
        parser.error("Tolerances must be finite and nonnegative")
    print(json.dumps(compare(args.dynamic, args.cinn, args.loss_atol, args.logits_atol), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
