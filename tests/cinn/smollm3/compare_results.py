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

"""比较 SmolLM3-3B 动态图 / CINN 的配对结果，检查精度并统计性能。"""
import argparse
import math
import statistics
from pathlib import Path

from benchmark_utils import read_json, read_rows, require, write_json


def compare_losses(dynamic, cinn, steps, atol=1e-3):
    require(len(dynamic) == len(cinn) == steps, "Missing training loss steps")
    for index, (a, b) in enumerate(zip(dynamic, cinn), 1):
        require(a["step"] == b["step"] == index, "Duplicated or unordered loss steps")
        require(a["input_hashes"] == b["input_hashes"], f"Input mismatch at step {index}")
        require(math.isfinite(a["loss"]) and math.isfinite(b["loss"]), "Nonfinite loss")
    differences = [abs(a["loss"] - b["loss"]) for a, b in zip(dynamic, cinn)]
    require(max(differences) <= atol, "Training loss difference exceeds the fixed tolerance")
    result = {
        "steps": steps,
        "mean_absolute_difference": statistics.mean(differences),
        "max_absolute_difference": max(differences),
    }
    if steps >= 100:
        selected = [row for row in dynamic if steps - 49 <= row["step"] <= steps]
        paired = [row for row in cinn if steps - 49 <= row["step"] <= steps]
        tail = [abs(a["loss"] - b["loss"]) for a, b in zip(selected, paired)]
        result["last_50_steps"] = {
            "dynamic_mean": statistics.mean(x["loss"] for x in selected),
            "cinn_mean": statistics.mean(x["loss"] for x in paired),
            "mean_absolute_difference": statistics.mean(tail),
        }
    return result


def compare(root):
    import numpy as np

    outputs = {(mode, task): root / f"{mode}-{task}" for mode in ["dynamic", "cinn"] for task in ["train", "infer"]}
    metadata = {key: read_json(folder / "run.json") for key, folder in outputs.items()}
    first = metadata[("dynamic", "train")]
    for (mode, task), meta in metadata.items():
        require(meta["mode"] == mode and meta["task"] == task, "Mislabeled run")
        for field in [
            "paddle_commit",
            "paddle",
            "python",
            "cuda",
            "cudnn",
            "device",
            "gpu_name",
            "model_manifest",
            "model_source",
            "repo_head",
            "training",
            "num_hidden_layers",
            "template_date",
            "training_sequence_length",
            "fuse_rms_norm",
        ]:
            require(meta[field] == first[field], f"Runs differ in {field}")
        require(meta["flags"]["FLAGS_enable_fuse_parallel_matmul_pass"] is False, "Unexpected fusion policy")
        require(meta["flags"]["FLAGS_deny_cinn_ops"] == "concat", "Unexpected CINN operator policy")
        require(meta["flags"]["FLAGS_enable_cinn_accuracy_check"] is False, "Disable extra accuracy-check overhead")
        require(meta["flags"]["FLAGS_use_accuracy_compatible_kernel"] is True, "Accuracy-compatible kernels required")
        for flag in ["FLAGS_use_cinn", "FLAGS_prim_all", "FLAGS_prim_enable_dynamic"]:
            require(meta["flags"][flag] == (mode == "cinn"), f"Unexpected {flag} in {mode}")
        for flag in ["NVIDIA_TF32_OVERRIDE", "FLAGS_allow_tf32_cublas", "FLAGS_allow_tf32_cudnn"]:
            require(meta["tf32_environment"][flag] == "0", "TF32 must be disabled")
    for mode in ["dynamic", "cinn"]:
        completion = read_json(outputs[(mode, "train")] / "completed.json")
        require(completion["steps"] == metadata[(mode, "train")]["steps"], "Incomplete training")
        require(
            completion["compile_evidence"]["compiled_layers"] == (first["num_hidden_layers"] if mode == "cinn" else 0),
            "Unexpected compiled layer count",
        )
    d = read_rows(outputs[("dynamic", "train")] / "losses.jsonl")
    c = read_rows(outputs[("cinn", "train")] / "losses.jsonl")
    require(metadata[("cinn", "train")]["steps"] == first["steps"], "Training steps differ")
    require(metadata[("cinn", "train")]["warmup"] == first["warmup"], "Training windows differ")
    require(
        read_json(outputs[("dynamic", "train")] / "initial_lora.json")
        == read_json(outputs[("cinn", "train")] / "initial_lora.json"),
        "Initial LoRA differs",
    )
    result = {"training_loss": compare_losses(d, c, first["steps"]), "training_fps": {}}
    for mode in ["dynamic", "cinn"]:
        times = read_rows(outputs[(mode, "train")] / "timing.jsonl")
        require(len(times) == first["steps"], "Missing timing steps")
        require([row["step"] for row in times] == list(range(1, first["steps"] + 1)), "Unordered timing steps")
        require(
            all(math.isfinite(row["seconds"]) and row["seconds"] > 0 and row["samples"] == 1 for row in times),
            "Invalid timing",
        )
        measured = [row for row in times if row["step"] > first["warmup"]]
        result["training_fps"][mode] = (
            sum(row["samples"] for row in measured) / sum(row["seconds"] for row in measured) if measured else None
        )
    inference = {mode: read_json(outputs[(mode, "infer")] / "result.json") for mode in ["dynamic", "cinn"]}
    require(inference["dynamic"]["input_sha256"] == inference["cinn"]["input_sha256"], "Inference inputs differ")
    for mode in ["dynamic", "cinn"]:
        meta = metadata[(mode, "infer")]
        require(
            meta["iterations"] == metadata[("dynamic", "infer")]["iterations"]
            and meta["infer_warmup"] == metadata[("dynamic", "infer")]["infer_warmup"],
            "Inference windows differ",
        )
        times = inference[mode]["times_ms"]
        require(
            len(times) == meta["iterations"] and all(math.isfinite(x) and x > 0 for x in times),
            "Invalid inference timing",
        )
        require(
            inference[mode]["compile_evidence"]["compiled_layers"]
            == (first["num_hidden_layers"] if mode == "cinn" else 0),
            "Invalid inference compile evidence",
        )
    a, b = [np.load(outputs[(mode, "infer")] / "logits.npy") for mode in ["dynamic", "cinn"]]
    require(a.shape == b.shape and a.dtype == b.dtype == np.float32, "Logits shape/dtype differ")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite logits")
    diff = np.abs(a - b)
    require(float(diff.max()) <= 1e-2, "FP32 logits difference exceeds fixed tolerance")
    result["logits"] = {
        "mean_absolute_difference": float(diff.mean()),
        "max_absolute_difference": float(diff.max()),
        "argmax_agreement": float((a.argmax(-1) == b.argmax(-1)).mean()),
    }
    result["inference_ms"] = {mode: statistics.mean(inference[mode]["times_ms"]) for mode in inference}
    result["inference_latency_reduction_percent"] = (
        1 - result["inference_ms"]["cinn"] / result["inference_ms"]["dynamic"]
    ) * 100
    result["inference_throughput_gain_percent"] = (
        result["inference_ms"]["dynamic"] / result["inference_ms"]["cinn"] - 1
    ) * 100
    if result["training_fps"]["dynamic"] is not None:
        result["training_throughput_gain_percent"] = (
            result["training_fps"]["cinn"] / result["training_fps"]["dynamic"] - 1
        ) * 100
    write_json(root / "comparison.json", result)
    import csv

    with (root / "loss-comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "dynamic_loss", "cinn_loss", "cinn_minus_dynamic"])
        writer.writerows((a["step"], a["loss"], b["loss"], b["loss"] - a["loss"]) for a, b in zip(d, c))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for filename, series, ylabel in [
            ("loss-comparison", [("dynamic", [r["loss"] for r in d]), ("cinn", [r["loss"] for r in c])], "Loss"),
            ("loss-diff", [("CINN - dynamic", [b["loss"] - a["loss"] for a, b in zip(d, c)])], "Loss difference"),
        ]:
            fig, ax = plt.subplots(figsize=(10, 5))
            for label, values in series:
                ax.plot(range(1, len(values) + 1), values, label=label)
            ax.set_xlabel("Optimizer step")
            ax.set_ylabel(ylabel)
            ax.legend()
            fig.tight_layout()
            fig.savefig(root / f"{filename}.png", dpi=150)
            plt.close(fig)
    except ImportError:
        print("安装 Matplotlib 后重新运行比较命令，即可生成 loss 对比图和 loss diff 图")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="包含两端训练与推理结果的 RESULTS_DIR")
    args = parser.parse_args()
    print(compare(args.results.resolve()))


if __name__ == "__main__":
    main()
