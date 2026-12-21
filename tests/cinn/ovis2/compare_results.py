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

"""Compare paired logs, stable-window loss, inference latency and output accuracy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from benchmark_utils import read_steps


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(root, start=400, end=500, loss_atol=1e-4, logits_atol=1e-3):
    root = Path(root)
    if start < 1 or end < start:
        raise ValueError("Invalid stable step window")
    if any(not math.isfinite(value) or value < 0 for value in (loss_atol, logits_atol)):
        raise ValueError("Accuracy thresholds must be finite and nonnegative")
    report = {"stable_window": [start, end], "loss_atol": loss_atol, "logits_atol": logits_atol}
    loss_arrays = []
    runtimes = {}
    for task in ("train", "infer"):
        runtimes[task] = {}
        for label, mode in (("dy", "dynamic"), ("cinn", "cinn")):
            directory = root / (task + "_log") / label
            metadata = load_json(directory / "runtime.json")
            load_json(directory / "completed.json")
            if metadata["task"] != task or metadata["mode"] != mode:
                raise ValueError("Mislabeled run")
            runtimes[task][label] = metadata
        dynamic, cinn = runtimes[task]["dy"], runtimes[task]["cinn"]
        keys = (
            "checkpoint",
            "dataset",
            "source_commit",
            "source_diff_sha256",
            "scripts",
            "precision",
            "seed",
            "batch_size",
            "paddle",
            "paddle_commit",
            "cuda",
            "cudnn",
            "gpu",
            "warmup",
        )
        keys += ("training_config", "steps") if task == "train" else ("input_sha256", "iterations")
        for key in keys:
            if dynamic[key] != cinn[key]:
                raise ValueError(f"Paired {task} runs differ: {key}")
        if dynamic["cinn_regions"] or not cinn["cinn_regions"]:
            raise ValueError("Invalid dynamic/CINN compilation regions")
        count = dynamic["steps"] if task == "train" else dynamic["iterations"]
        rows = {label: read_steps(root / (task + "_log") / label / "steps.jsonl", count) for label in ("dy", "cinn")}
        if task == "train":
            if start <= dynamic["warmup"]:
                raise ValueError("Stable window must start after warmup")
            if count < end:
                raise ValueError(f"Need at least {end} training steps; got {count}")
            if [r["batch_sha256"] for r in rows["dy"]] != [r["batch_sha256"] for r in rows["cinn"]]:
                raise ValueError("Training batch content/order differs")
            fps = {}
            means = {}
            for label, records in rows.items():
                window = records[start - 1 : end]
                fps[label] = sum(row["samples"] for row in window) / sum(row["elapsed_s"] for row in window)
                losses = np.array([r["loss"] for r in records], dtype="float64")
                loss_arrays.append(losses)
                means[label] = float(losses[start - 1 : end].mean())
            diff = loss_arrays[1] - loss_arrays[0]
            report["training"] = {
                "fps": fps,
                "improvement_percent": (fps["cinn"] / fps["dy"] - 1) * 100,
                "mean_loss": means,
                "mean_loss_diff": means["cinn"] - means["dy"],
                "loss_mae": float(np.abs(diff).mean()),
                "stable_loss_mae": float(np.abs(diff[start - 1 : end]).mean()),
                "loss_max_abs_diff": float(np.abs(diff).max()),
            }
            np.savetxt(
                root / "loss.csv",
                np.column_stack((np.arange(1, count + 1), *loss_arrays, diff)),
                delimiter=",",
                header="step,dy_loss,cinn_loss,cinn_minus_dy",
                comments="",
            )
        else:
            latencies = {
                label: float(np.mean([r["elapsed_s"] for r in records]) * 1000) for label, records in rows.items()
            }
            with np.load(root / (task + "_log") / "dy/logits-first20.npz") as archive:
                dy_logits = archive["logits"]
            with np.load(root / (task + "_log") / "cinn/logits-first20.npz") as archive:
                cinn_logits = archive["logits"]
            if (
                dy_logits.shape != cinn_logits.shape
                or not np.isfinite(dy_logits).all()
                or not np.isfinite(cinn_logits).all()
            ):
                raise ValueError("Invalid logits shapes or nonfinite values")
            difference = np.abs(dy_logits.astype("float64") - cinn_logits.astype("float64"))
            report["inference"] = {
                "mean_ms": latencies,
                "throughput_improvement_percent": (latencies["dy"] / latencies["cinn"] - 1) * 100,
                "latency_reduction_percent": (1 - latencies["cinn"] / latencies["dy"]) * 100,
                "logits_first20_mae": float(difference.mean()),
                "logits_first20_max_abs_diff": float(difference.max()),
                "all_position_argmax_equal": bool(
                    np.array_equal(
                        np.load(root / (task + "_log") / "dy/argmax.npy"),
                        np.load(root / (task + "_log") / "cinn/argmax.npy"),
                    )
                ),
            }
    report["passed"] = (
        report["training"]["loss_max_abs_diff"] <= loss_atol
        and report["inference"]["logits_first20_max_abs_diff"] <= logits_atol
        and report["inference"]["all_position_argmax_equal"]
    )
    (root / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib to generate loss-comparison.png and loss-diff.png")
    else:
        steps = np.arange(1, len(loss_arrays[0]) + 1)
        for filename, curves, ylabel in (
            ("loss-comparison.png", [("dynamic", loss_arrays[0]), ("CINN", loss_arrays[1])], "Loss"),
            ("loss-diff.png", [("CINN - dynamic", loss_arrays[1] - loss_arrays[0])], "Loss difference"),
        ):
            fig, axis = plt.subplots(figsize=(10, 4))
            for label, values in curves:
                axis.plot(steps, values, label=label)
            axis.set(xlabel="Step", ylabel=ylabel)
            axis.legend()
            fig.tight_layout()
            fig.savefig(root / filename, dpi=160)
            plt.close(fig)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--stable-start", type=int, default=400)
    parser.add_argument("--stable-end", type=int, default=500)
    parser.add_argument("--loss-atol", type=float, default=1e-4)
    parser.add_argument("--logits-atol", type=float, default=1e-3)
    args = parser.parse_args()
    result = compare(args.results, args.stable_start, args.stable_end, args.loss_atol, args.logits_atol)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
