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
"""Compare shared-checkpoint dynamic/CINN runs against the pre-declared acceptance gates."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

IDENTITY_KEYS = [
    "initial_checkpoint_sha256",
    "checkpoint_manifest_sha256",
    "data_json_sha256",
    "initial_parameter_sha256",
    "input_sha256",
    "acceptance_sha256",
    "source_commit",
    "source_diff_sha256",
    "script_sha256",
    "shell_sha256",
    "model_sha256",
    "paddle_commit",
    "precision",
    "config",
    "seed",
    "learning_rate",
    "weight_decay",
    "batch",
    "sequence_length",
    "image_tokens",
    "target_positions",
    "steps",
    "warmup",
    "boundary",
    "initialization",
]

CINN_MARKER = "Compiling subgraph with CINN backend"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timing_window(rows, warmup, limit=100):
    window_rows = [r for r in rows[warmup:] if not r.get("warmup") and not r.get("gradient_diagnostic")][:limit]
    window = [r["ms"] for r in window_rows]
    require(bool(window), "No timed steps after warmup")
    require(np.isfinite(window).all() and min(window) > 0, "Invalid timing values")
    return float(np.median(window)), [r["step"] for r in window_rows]


def compare(root):
    criteria = json.loads(Path(__file__).with_name("acceptance.json").read_text())
    report = dict(criteria=criteria, cinn_marker=CINN_MARKER)
    tasks = {}
    for task in ("train", "infer"):
        runs = {}
        for mode in ("dynamic", "cinn"):
            directory = root / f"{mode}-{task}"
            result = json.loads((directory / "result.json").read_text())
            require(result["status"] == "completed", f"Incomplete {mode}/{task}")
            rows = [json.loads(s) for s in (directory / "steps.jsonl").read_text().splitlines()]
            require([r["step"] for r in rows] == list(range(result["steps"])), "Invalid step sequence")
            text = (root / f"{mode}-{task}.log").read_text(errors="replace")
            markers = text.count(CINN_MARKER)
            require((markers > 0) == (mode == "cinn"), "Backend evidence mismatch")
            runs[mode] = dict(result=result, rows=rows, directory=directory, markers=markers)
        for key in IDENTITY_KEYS:
            require(runs["dynamic"]["result"][key] == runs["cinn"]["result"][key], f"Metadata mismatch: {task}/{key}")
        # compiler_policy was added with the fusion ablation; legacy results do not record it.
        policies = [runs[m]["result"].get("compiler_policy") for m in ("dynamic", "cinn")]
        if any(policy is not None for policy in policies):
            require(policies[0] == policies[1], f"Metadata mismatch: {task}/compiler_policy")
        report[task] = {
            "dynamic_compile_markers": runs["dynamic"]["markers"],
            "cinn_compile_markers": runs["cinn"]["markers"],
            "compiler_policy": policies[0] if policies[0] is not None else "legacy run without compiler_policy",
        }
        medians, windows = [], []
        for mode in ("dynamic", "cinn"):
            median, window = timing_window(runs[mode]["rows"], runs[mode]["result"]["warmup"])
            medians.append(median)
            windows.append(window)
        require(windows[0] == windows[1], "Timing windows differ between modes")
        report[task][
            "timing_scope"
        ] = f"median of up to 100 timed steps after {runs['dynamic']['result']['warmup']} warmup steps"
        peaks = [runs[m]["result"].get("peak_allocated_bytes") for m in ("dynamic", "cinn")]
        require(all(peak is not None for peak in peaks), f"Missing peak memory in {task}")
        report[task].update(
            dynamic_ms=medians[0],
            cinn_ms=medians[1],
            throughput_gain_percent=(medians[0] / medians[1] - 1) * 100,
            dynamic_peak_gib=peaks[0] / 2**30,
            cinn_peak_gib=peaks[1] / 2**30,
        )
        tasks[task] = runs

    infer = tasks["infer"]
    maximum, mean_maximum = 0.0, 0.0
    for filename in ("first_logits_sampled.npy", "first_logits_last.npy", "first_logits_target.npy"):
        arrays = [np.load(infer[m]["directory"] / filename) for m in ("dynamic", "cinn")]
        require(all(np.isfinite(x).all() for x in arrays), "Nonfinite logits")
        diff = np.abs(arrays[0] - arrays[1])
        require(float(diff.max()) <= criteria["initial_logits_max_abs"], f"Logits max abs diff: {filename}")
        require(float(diff.mean()) <= criteria["initial_logits_mean_abs"], f"Logits mean abs diff: {filename}")
        maximum = max(maximum, float(diff.max()))
        mean_maximum = max(mean_maximum, float(diff.mean()))
    argmax = [np.load(infer[m]["directory"] / "first_argmax.npy") for m in ("dynamic", "cinn")]
    agreement = float(np.mean(argmax[0] == argmax[1]))
    require(agreement >= criteria["argmax_agreement_rate_min"], f"Argmax agreement {agreement}")
    target_positions = np.asarray(infer["dynamic"]["result"]["target_positions"])
    report["infer"].update(
        logits_max_abs=maximum,
        logits_mean_abs_max=mean_maximum,
        argmax_agreement_rate=agreement,
        argmax_target_positions_equal=bool(
            np.array_equal(argmax[0][0, target_positions], argmax[1][0, target_positions])
        ),
        logits_amplitude=float(np.abs(np.load(infer["dynamic"]["directory"] / "first_logits_sampled.npy")).max()),
    )

    train = tasks["train"]
    losses = [np.array([r["loss"] for r in train[m]["rows"]]) for m in ("dynamic", "cinn")]
    require(all(np.isfinite(x).all() for x in losses), "Nonfinite training loss")
    early = criteria["early_loss_steps"]
    early_diff = np.abs(losses[0][:early] - losses[1][:early])
    require(
        float(early_diff.max()) <= criteria["early_loss_max_abs"], f"Early loss mismatch: {float(early_diff.max())}"
    )
    report["train"].update(
        steps=len(losses[0]),
        first_loss=[float(x[0]) for x in losses],
        early_loss_max_abs=float(early_diff.max()),
        first20_loss_max_abs_ungated=float(np.max(np.abs(losses[0][:20] - losses[1][:20]))),
        last100_mean=[float(x[-100:].mean()) for x in losses],
        overall_mean=[float(x.mean()) for x in losses],
    )
    gradients = [np.load(train[m]["directory"] / "gradient_samples.npz") for m in ("dynamic", "cinn")]
    require(gradients[0].files == gradients[1].files and bool(gradients[0].files), "Gradient keys mismatch")
    grad_max = 0.0
    for name in gradients[0].files:
        d, c = [g[name] for g in gradients]
        require(np.isfinite(d).all() and np.isfinite(c).all(), f"Nonfinite gradient: {name}")
        tol = max(
            criteria["gradient_sample_max_abs"], criteria["gradient_sample_relative_max_abs"] * float(np.abs(d).max())
        )
        require(
            float(np.abs(d - c).max()) <= tol,
            f"Gradient mismatch: {name} (diff {float(np.abs(d - c).max())} > tol {tol})",
        )
        grad_max = max(grad_max, float(np.abs(d - c).max()))
    report["gradient_sample_max_abs"] = grad_max
    report[
        "gradient_scope"
    ] = "all tensors checked finite/present; equality compared at <=1024 sampled elements per tensor"

    tail = criteria["tail"]
    if len(losses[0]) >= tail["steps"]:
        tail_mae = float(np.abs(losses[0][-tail["steps"] :] - losses[1][-tail["steps"] :]).mean())
        tolerance = max(tail["mae_floor"], tail["mae_relative"] * abs(float(losses[0][-tail["steps"] :].mean())))
        require(tail_mae <= tolerance, f"Tail loss curves differ: MAE {tail_mae} > {tolerance}")
        report["train"].update(tail_mae=tail_mae, tail_mae_tolerance=tolerance, tail_steps=tail["steps"])
    else:
        report["train"]["tail"] = "skipped: fewer than {} steps".format(tail["steps"])
    report["status"] = "passed"
    return report, losses


def save_report(root, report, losses):
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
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
    axis.set(xlabel="Step", ylabel="Loss", title="PaliGemma2 depth-reduced (2+2 layers), FP32")
    axis.legend()
    figure.tight_layout()
    figure.savefig(root / "loss_raw.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    report, losses = compare(args.results)
    save_report(args.results, report, losses)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
