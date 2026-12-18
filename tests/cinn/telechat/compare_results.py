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

"""Fail-closed dynamic-vs-CINN comparison for the shared TeleChat checkpoint."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

CINN_MARKER = "Compiling subgraph with CINN backend"
IDENTITY_KEYS = [
    "initial_checkpoint_sha256",
    "initial_parameter_sha256",
    "input_sha256",
    "asset_manifest_sha256",
    "source_commit",
    "source_diff_sha256",
    "script_sha256",
    "shell_sha256",
    "model_sha256",
    "acceptance_sha256",
    "paddle_commit",
    "precision",
    "config",
    "seed",
    "learning_rate",
    "weight_decay",
    "batch",
    "sequence_length",
    "steps",
    "warmup",
    "boundary",
    "label_policy",
    "initialization",
]
TIMING_WINDOW = 100


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_rows(directory, result):
    rows = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    require([row["step"] for row in rows] == list(range(result["steps"])), "Invalid step sequence")
    require(result["steps"] == len(rows), "Step count does not match the plan")
    require(bool(rows), "Empty step log")
    return rows


def timed_window(rows, warmup):
    require(all(row.get("warmup") == (row["step"] < warmup) for row in rows), "Warmup flags are inconsistent")
    valid = [row for row in rows if not row.get("warmup") and not row.get("gradient_diagnostic")]
    require(bool(valid), "No timed steps after warmup")
    values = [float(row["ms"]) for row in valid[:TIMING_WINDOW]]
    require(np.isfinite(values).all() and min(values) > 0, "Invalid timing values")
    expected = min(TIMING_WINDOW, len(valid))
    require(len(values) == expected, "Missing fixed timing window")
    return values


def compare(root, convergence=False):
    criteria = json.loads(Path(__file__).with_name("acceptance.json").read_text())
    report = dict(criteria=criteria, scope="convergence" if convergence else "short_entry")
    tasks = {}
    for task in ("train", "infer"):
        runs = {}
        for mode in ("dynamic", "cinn"):
            directory = root / f"{mode}-{task}"
            result = json.loads((directory / "result.json").read_text())
            require(result["status"] == "completed", f"Incomplete {mode}/{task}")
            require(result["task"] == task and result["mode"] == mode, f"Task identity mismatch: {mode}/{task}")
            rows = load_rows(directory, result)
            text = (root / f"{mode}-{task}.log").read_text(errors="replace")
            require((CINN_MARKER in text) == (mode == "cinn"), "Backend evidence mismatch")
            runs[mode] = dict(result=result, rows=rows, directory=directory)
        for key in IDENTITY_KEYS:
            require(runs["dynamic"]["result"][key] == runs["cinn"]["result"][key], f"Metadata mismatch: {task}/{key}")
        report[task] = {}
        if task == "infer":
            arrays = [np.load(runs[mode]["directory"] / "logits.npy") for mode in ("dynamic", "cinn")]
            require(all(np.isfinite(array).all() for array in arrays), "Nonfinite inference logits")
            require(arrays[0].shape == arrays[1].shape == (1, 64, 120000), "Unexpected logits shape")
            np.testing.assert_allclose(arrays[0], arrays[1], atol=criteria["initial_logits_atol"], rtol=0)
            argmax = [np.load(runs[mode]["directory"] / "first_argmax.npy") for mode in ("dynamic", "cinn")]
            require(np.array_equal(*argmax), "Initial greedy token mismatch")
            report[task].update(
                all_logits_max_abs=float(np.max(np.abs(arrays[0] - arrays[1]))),
                all_position_argmax_equal=True,
            )
        times = []
        for mode in ("dynamic", "cinn"):
            values = timed_window(runs[mode]["rows"], runs[mode]["result"]["warmup"])
            times.append(float(np.median(values)))
            runs[mode]["timed_values"] = values
        report[task]["timing_scope"] = (
            f"median of the first {len(runs['dynamic']['timed_values'])} post-warmup steps; "
            "first-step gradient diagnostic excluded"
        )
        report[task].update(
            dynamic_ms=times[0],
            cinn_ms=times[1],
            throughput_gain_percent=(times[0] / times[1] - 1) * 100,
        )
        tasks[task] = runs

    train = tasks["train"]
    losses = [np.array([row["loss"] for row in train[mode]["rows"]]) for mode in ("dynamic", "cinn")]
    require(all(np.isfinite(values).all() for values in losses), "Nonfinite training loss")
    require(losses[0].shape == losses[1].shape and losses[0].size, "Training loss length mismatch")
    np.testing.assert_allclose(
        losses[0][:20], losses[1][:20], atol=criteria["first20_loss_atol"], rtol=0, err_msg="Training loss mismatch"
    )
    gradients = [np.load(train[mode]["directory"] / "gradient_samples.npz") for mode in ("dynamic", "cinn")]
    require(gradients[0].files == gradients[1].files and bool(gradients[0].files), "Gradient keys mismatch")
    maximum = 0.0
    for name in gradients[0].files:
        dynamic_gradient, cinn_gradient = [gradient[name] for gradient in gradients]
        require(
            bool(np.isfinite(dynamic_gradient).all() and np.isfinite(cinn_gradient).all()),
            f"Nonfinite gradient: {name}",
        )
        np.testing.assert_allclose(
            dynamic_gradient,
            cinn_gradient,
            atol=criteria["gradient_sample_atol"],
            rtol=0,
            err_msg=f"Gradient mismatch: {name}",
        )
        maximum = max(maximum, float(np.max(np.abs(dynamic_gradient - cinn_gradient))))
    report["gradient_sample_max_abs"] = maximum
    report[
        "gradient_scope"
    ] = "all parameters finite and present; equality compared at <=1024 sampled elements per tensor"
    report["train"]["steps"] = len(losses[0])
    report["train"]["first100_mean"] = [float(values[:100].mean()) for values in losses]
    report["train"]["last100_mean"] = [float(values[-100:].mean()) for values in losses]
    report["train"]["loss_max_abs_first20"] = float(np.max(np.abs(losses[0][:20] - losses[1][:20])))
    if convergence:
        rule = criteria["convergence"]
        require(len(losses[0]) >= rule["minimum_steps"], "Too few steps for convergence")
        means = [float(values[-100:].mean()) for values in losses]
        drops = [float(1 - values[-100:].mean() / values[:100].mean()) for values in losses]
        tail_mae = float(np.abs(losses[0][-100:] - losses[1][-100:]).mean())
        tolerance = max(rule["tail_mae_absolute_floor"], rule["tail_mae_relative"] * abs(means[0]))
        require(all(value <= rule["tail_mean_max"] for value in means), "Tail mean has not converged")
        require(all(value >= rule["minimum_loss_reduction"] for value in drops), "Insufficient loss reduction")
        require(tail_mae <= tolerance, "Tail loss curves differ beyond frozen tolerance")
        report["convergence"] = dict(
            last100_mean=means,
            loss_reduction=drops,
            tail_mae=tail_mae,
            tail_mae_tolerance=tolerance,
            last100_loss_dynamic=losses[0][-100:].tolist(),
            last100_loss_cinn=losses[1][-100:].tolist(),
            scope="fixed 20-sample subset fit; NOT task generalization",
        )
    report["status"] = "passed"
    return report, losses


def save_report(root, report, losses):
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "status.json").write_text(
        json.dumps(
            {
                "status": report["status"],
                "train": {key: report["train"][key] for key in ("dynamic_ms", "cinn_ms", "throughput_gain_percent")},
                "infer": {key: report["infer"][key] for key in ("dynamic_ms", "cinn_ms", "throughput_gain_percent")},
                "train_gain_percent": report["train"]["throughput_gain_percent"],
                "infer_gain_percent": report["infer"]["throughput_gain_percent"],
            },
            indent=2,
        )
        + "\n"
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("Loss plot unavailable: install matplotlib and rerun compare_results.py", RuntimeWarning)
        return
    figure, axis = plt.subplots(figsize=(9, 4))
    for values, label in zip(losses, ["Paddle dynamic", "Paddle CINN"]):
        axis.plot(np.arange(1, len(values) + 1), values, label=label, linewidth=1)
    axis.set(
        xlabel="Step",
        ylabel="Loss",
        title="TeleChat 1-layer, width/vocab preserved, FP32",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(root / "loss_raw.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--convergence", action="store_true")
    args = parser.parse_args()
    report, losses = compare(args.results, args.convergence)
    save_report(args.results, report, losses)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
