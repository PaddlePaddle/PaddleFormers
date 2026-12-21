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

"""Compare Granite 4 dynamic/CINN runs against the frozen acceptance thresholds."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

IDENTITY_KEYS = [
    "checkpoint_sha256",
    "checkpoint_manifest_sha256",
    "asset_manifest_sha256",
    "data_info_sha256",
    "tokenizer_probe_sha256",
    "train_ids_sha256",
    "inference_ids_sha256",
    "source_commit",
    "source_diff_sha256",
    "script_sha256",
    "shell_sha256",
    "acceptance_sha256",
    "model_source_sha256",
    "paddle_commit",
    "precision",
    "config",
    "seed",
    "learning_rate",
    "weight_decay",
    "batch_size",
    "sequence_length",
    "label_policy",
    "batch_policy",
    "compile_scope",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compile_marker_count(log_path) -> int:
    text = Path(log_path).read_text(errors="replace")
    return sum(
        1
        for line in text.splitlines()
        if "Compiling subgraph with CINN backend" in line and not line.startswith("GRANITE_")
    )


def load_run(root, mode, task):
    directory = Path(root) / f"{mode}-{task}"
    log_path = Path(root) / f"{mode}-{task}.log"
    run = read_json(directory / "run.json")
    result = read_json(directory / "result.json")
    require(result["status"] == "completed", f"Incomplete {mode}/{task}")
    require(result["mode"] == mode and result["task"] == task, f"Mode/task mismatch in {directory}")
    rows = []
    if task == "train":
        rows = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
        require(
            [row["step"] for row in rows] == list(range(1, run["steps"] + 1)), f"Invalid step sequence: {directory}"
        )
    return {"run": run, "result": result, "rows": rows, "directory": directory, "log": log_path}


def compare(root, convergence=False):
    criteria = read_json(Path(__file__).with_name("acceptance.json"))
    root = Path(root)
    report = {
        "criteria": criteria,
        "scope": "formal 1000-step alignment and performance" if convergence else "short smoke alignment",
        "tasks": {},
    }
    runs = {(mode, task): load_run(root, mode, task) for mode in ("dynamic", "cinn") for task in ("train", "infer")}
    for key, run in runs.items():
        run["compile_marker_count"] = compile_marker_count(run["log"])
        require(
            (run["compile_marker_count"] > 0) == (key[0] == "cinn"),
            f"CINN compile marker mismatch for {key}: {run['compile_marker_count']}",
        )
        report["tasks"].setdefault(key[1], {})[f"{key[0]}_compile_marker_count"] = run["compile_marker_count"]

    for task in ("train", "infer"):
        dynamic, cinn = runs[("dynamic", task)], runs[("cinn", task)]
        for key in IDENTITY_KEYS:
            require(dynamic["run"][key] == cinn["run"][key], f"Metadata mismatch: {task}/{key}")

    train = {mode: runs[(mode, "train")] for mode in ("dynamic", "cinn")}
    losses = {mode: np.array([row["loss"] for row in train[mode]["rows"]]) for mode in train}
    for mode, values in losses.items():
        require(bool(np.isfinite(values).all()), f"Non-finite {mode} training loss")
    first_step_diff = float(abs(losses["dynamic"][0] - losses["cinn"][0]))
    first20_diff = float(np.max(np.abs(losses["dynamic"][:20] - losses["cinn"][:20])))
    require(first_step_diff <= criteria["first_step_loss_atol"], f"First-step loss diff {first_step_diff}")
    require(first20_diff <= criteria["first20_loss_atol"], f"First-20-step loss diff {first20_diff}")

    gradient_arrays = {}
    for mode in ("dynamic", "cinn"):
        gradients = np.load(train[mode]["directory"] / "gradient_samples.npz")
        gradient_arrays[mode] = gradients
        for name in gradients.files:
            require(bool(np.isfinite(gradients[name]).all()), f"Non-finite {mode} gradient sample: {name}")
    require(
        gradient_arrays["dynamic"].files == gradient_arrays["cinn"].files and bool(gradient_arrays["dynamic"].files),
        "Gradient sample keys mismatch",
    )
    gradient_max_abs = 0.0
    gradient_max_scaled = 0.0
    for name in gradient_arrays["dynamic"].files:
        reference = gradient_arrays["dynamic"][name]
        actual = gradient_arrays["cinn"][name]
        np.testing.assert_allclose(
            reference,
            actual,
            atol=criteria["gradient_sample_atol"],
            rtol=criteria["gradient_sample_rtol"],
            err_msg=f"Gradient mismatch: {name}",
        )
        difference = np.abs(reference - actual)
        gradient_max_abs = max(gradient_max_abs, float(difference.max()))
        scaled = difference / (criteria["gradient_sample_atol"] + criteria["gradient_sample_rtol"] * np.abs(reference))
        gradient_max_scaled = max(gradient_max_scaled, float(scaled.max()))

    timing = {}
    for task in ("train", "infer"):
        windows = {}
        for mode in ("dynamic", "cinn"):
            run = runs[(mode, task)]
            result = run["result"]
            if task == "train":
                steps = result["timed_steps"]
                by_step = {row["step"]: row["ms"] for row in run["rows"]}
                values = [by_step[step] for step in steps]
            else:
                values = result["times_ms"]
                steps = result["timed_iterations"]
            require(bool(np.isfinite(values).all()) and min(values) > 0, f"Invalid {mode}/{task} timing values")
            windows[mode] = {"steps": steps, "median_ms": float(np.median(values)), "values": values}
        require(windows["dynamic"]["steps"] == windows["cinn"]["steps"], f"Timing windows differ: {task}")
        dynamic_ms = windows["dynamic"]["median_ms"]
        cinn_ms = windows["cinn"]["median_ms"]
        timed_tokens = runs[("dynamic", task)]["run"]["batch_size"] * runs[("dynamic", task)]["run"]["sequence_length"]
        timing[task] = {
            "timing_step_count": len(windows["dynamic"]["steps"]),
            "dynamic_ms": dynamic_ms,
            "cinn_ms": cinn_ms,
            "speedup": dynamic_ms / cinn_ms,
            "throughput_gain_percent": (dynamic_ms / cinn_ms - 1) * 100,
            "dynamic_tokens_per_second": timed_tokens / (dynamic_ms / 1000),
            "cinn_tokens_per_second": timed_tokens / (cinn_ms / 1000),
            "dynamic_cold_start_ms": runs[("dynamic", task)]["result"]["cold_start_ms"],
            "cinn_cold_start_ms": runs[("cinn", task)]["result"]["cold_start_ms"],
            "dynamic_peak_allocated_mb": runs[("dynamic", task)]["result"]["memory"].get("peak_allocated_mb"),
            "cinn_peak_allocated_mb": runs[("cinn", task)]["result"]["memory"].get("peak_allocated_mb"),
            "dynamic_peak_reserved_mb": runs[("dynamic", task)]["result"]["memory"].get("peak_reserved_mb"),
            "cinn_peak_reserved_mb": runs[("cinn", task)]["result"]["memory"].get("peak_reserved_mb"),
            "scope": "median after warmup; first step and gradient diagnostics excluded",
        }
    report["timing"] = timing

    inference = {}
    logits = {mode: np.load(runs[(mode, "infer")]["directory"] / "logits.npy") for mode in ("dynamic", "cinn")}
    for mode, array in logits.items():
        require(array.dtype == np.float32 and bool(np.isfinite(array).all()), f"Invalid {mode} logits")
    diff = np.abs(logits["dynamic"] - logits["cinn"])
    argmax = {mode: np.load(runs[(mode, "infer")]["directory"] / "argmax.npy") for mode in ("dynamic", "cinn")}
    agreement = float(np.mean(argmax["dynamic"] == argmax["cinn"]))
    inference["initial_logits_max_abs"] = float(diff.max())
    inference["initial_logits_mean_abs"] = float(diff.mean())
    inference["initial_logits_atol"] = criteria["initial_logits_atol"]
    inference["argmax_agreement"] = agreement
    inference["logits_shape"] = list(logits["dynamic"].shape)
    require(
        inference["initial_logits_max_abs"] <= criteria["initial_logits_atol"],
        "Initial logits differ beyond tolerance",
    )
    require(agreement >= criteria["argmax_agreement_min"], "Argmax agreement below tolerance")
    report["inference"] = inference

    tail_window = criteria["convergence"]["tail_window"]
    means = {mode: float(losses[mode][-tail_window:].mean()) for mode in losses}
    tail_mae = float(np.mean(np.abs(losses["dynamic"][-tail_window:] - losses["cinn"][-tail_window:])))
    report["training"] = {
        "steps": int(len(losses["dynamic"])),
        "first_step_loss": {mode: float(losses[mode][0]) for mode in losses},
        "last_step_loss": {mode: float(losses[mode][-1]) for mode in losses},
        "first_step_abs_diff": first_step_diff,
        "first20_max_abs_diff": first20_diff,
        "gradient_sample_max_abs_diff": gradient_max_abs,
        "gradient_sample_max_tolerance_ratio": gradient_max_scaled,
        "gradient_sample_keys": len(gradient_arrays["dynamic"].files),
        "gradient_scope": "all parameters checked finite and present at step 1; equality compared on <=1024 sampled elements per tensor",
        "last100_mean": means,
        "loss_reduction": {mode: float(1 - means[mode] / float(losses[mode][:tail_window].mean())) for mode in means},
        "tail_mae": tail_mae,
        "nonfinite_losses": 0,
    }
    if convergence:
        require(
            len(losses["dynamic"]) >= criteria["convergence"]["minimum_steps"], "Too few steps for formal comparison"
        )
        tolerance = max(
            criteria["convergence"]["tail_mae_absolute_floor"],
            criteria["convergence"]["tail_mae_relative"] * abs(means["dynamic"]),
        )
        report["training"]["tail_mae_tolerance"] = tolerance
        require(tail_mae <= tolerance, f"Tail loss curves differ beyond tolerance: {tail_mae} > {tolerance}")
    report["status"] = "passed"
    return report, losses


def save_report(root, report, losses):
    root = Path(root)
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("Loss plot unavailable: install matplotlib", RuntimeWarning)
        return
    figure, axis = plt.subplots(figsize=(9, 4))
    for mode, values in losses.items():
        axis.plot(np.arange(1, len(values) + 1), values, label=f"Paddle {mode}", linewidth=1)
    axis.set(xlabel="Step", ylabel="Loss", title="Granite 4.0-350M-base, FP32, GSM8K")
    axis.legend()
    figure.tight_layout()
    figure.savefig(root / "loss_curve.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing {dynamic,cinn}-{train,infer} and logs")
    parser.add_argument("--convergence", action="store_true", help="Enforce the 1000-step tail-loss rule")
    args = parser.parse_args()
    report, losses = compare(args.results, args.convergence)
    save_report(args.results, report, losses)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
