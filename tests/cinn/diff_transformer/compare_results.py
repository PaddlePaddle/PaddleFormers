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

"""Compare paired Diff-Transformer dynamic/CINN results against fixed tolerances.

Tolerances follow the CINN comparison in PaddleFormers #4591; they are short-range
numerical regression thresholds, not long-run convergence acceptance.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ASSETS = REPO.parent / "assets"

LOSS_EARLY_STEPS = 20
LOSS_EARLY_MAX = 1e-2
LOSS_TAIL_STEPS = 100
LOSS_TAIL_MEAN = 1e-2
LOSS_OVERALL_MEAN = 1e-2
LOGITS_MAX_ABS = 1e-2
LOGITS_MEAN_ABS = 1e-3
ARGMAX_AGREEMENT = 0.99

TOLERANCES = {
    "loss_early_steps": LOSS_EARLY_STEPS,
    "loss_early_max_abs": LOSS_EARLY_MAX,
    "loss_tail_steps": LOSS_TAIL_STEPS,
    "loss_tail_mean_abs": LOSS_TAIL_MEAN,
    "loss_overall_mean_abs": LOSS_OVERALL_MEAN,
    "logits_max_abs": LOGITS_MAX_ABS,
    "logits_mean_abs": LOGITS_MEAN_ABS,
    "argmax_agreement_min": ARGMAX_AGREEMENT,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_resource_hashes(metadata):
    manifest = read_json(HERE / "asset_manifest.json")
    for group, base in (("model", ASSETS / "weights" / "reduced"), ("data", ASSETS / "datasets")):
        for name in manifest[group]:
            expected = manifest[group][name]["sha256"]
            actual = sha256_file(Path(base) / name)
            require(actual == expected, f"Resource changed on disk: {name}")
    require(metadata["asset_manifest_sha256"] == sha256_file(HERE / "asset_manifest.json"), "Asset manifest changed")
    return True


def check_metadata(meta):
    dynamic_train = meta[("dynamic", "train")]
    for (mode, task), item in meta.items():
        require(item["mode"] == mode and item["task"] == task, "Mislabeled run")
        for field in [
            "paddle_commit",
            "paddle",
            "python",
            "cuda",
            "cudnn",
            "device",
            "gpu_name",
            "num_hidden_layers",
            "vocab_size",
            "hidden_size",
            "num_attention_heads",
            "head_dim",
            "seed",
            "learning_rate",
            "batch_size",
            "seq_len",
            "dtype",
            "optimizer",
            "model_source",
            "repo_head",
            "config_sha256",
            "param_manifest_sha256",
            "model_files",
            "data_files",
            "asset_manifest_sha256",
        ]:
            require(item[field] == dynamic_train[field], f"Runs differ in {field}")
        require(item["flags"]["FLAGS_enable_fuse_parallel_matmul_pass"] is False, "Unexpected fusion policy")
        for flag in ["FLAGS_use_cinn", "FLAGS_prim_all", "FLAGS_prim_enable_dynamic"]:
            require(item["flags"][flag] == (mode == "cinn"), f"Unexpected {flag} in {mode}")
        if mode == "cinn":
            require(item["flags"].get("FLAGS_print_ir") is True, "FLAGS_print_ir must be enabled in CINN mode")
        for flag in ["NVIDIA_TF32_OVERRIDE", "FLAGS_allow_tf32_cublas", "FLAGS_allow_tf32_cudnn"]:
            require(item["tf32_environment"][flag] == "0", "TF32 must be disabled")
        verify_resource_hashes(item)
    for task in ["train", "infer"]:
        require(
            meta[("dynamic", task)]["infer_warmup"] == meta[("cinn", task)]["infer_warmup"],
            "Inference warmup differs",
        )
        require(meta[("dynamic", task)]["iterations"] == meta[("cinn", task)]["iterations"], "Iterations differ")
    require(meta[("dynamic", "train")]["steps"] == meta[("cinn", "train")]["steps"], "Training steps differ")
    require(meta[("dynamic", "train")]["warmup"] == meta[("cinn", "train")]["warmup"], "Training windows differ")


def check_compile_evidence(meta, folders):
    layers = meta[("cinn", "train")]["num_hidden_layers"]
    for task in ["train", "infer"]:
        for mode in ["dynamic", "cinn"]:
            completion = read_json(folders[(mode, task)] / "completed.json")
            evidence = completion["compile_evidence"]
            expected = layers if mode == "cinn" else 0
            require(evidence["compiled_layers"] == expected, f"Unexpected compiled layer count in {mode}/{task}")
            if mode == "cinn":
                require(
                    evidence["program_cache_counts"] and all(count > 0 for count in evidence["program_cache_counts"]),
                    f"CINN program cache is empty in {task}",
                )
                jit_path = folders[(mode, task)] / "cinn_jit_kernel_evidence.json"
                require(jit_path.is_file(), f"Missing cinn_runtime.jit_kernel evidence for {task}")
                jit = read_json(jit_path)
                require(int(jit.get("count", 0)) > 0, f"No cinn_runtime.jit_kernel evidence for {task}")
                require(evidence.get("print_ir") is True, f"FLAGS_print_ir evidence missing in {task}")
    return True


def compare_losses(dynamic_rows, cinn_rows, steps):
    require(len(dynamic_rows) == len(cinn_rows) == steps, "Missing training loss steps")
    for index, (dynamic, cinn) in enumerate(zip(dynamic_rows, cinn_rows), 1):
        require(dynamic["step"] == cinn["step"] == index, "Duplicated or unordered loss steps")
        require(dynamic["input_sha256"] == cinn["input_sha256"], f"Input mismatch at step {index}")
        require(math.isfinite(dynamic["loss"]) and math.isfinite(cinn["loss"]), f"Nonfinite loss at step {index}")
    differences = [abs(dynamic["loss"] - cinn["loss"]) for dynamic, cinn in zip(dynamic_rows, cinn_rows)]
    early = differences[: min(LOSS_EARLY_STEPS, steps)]
    tail = differences[-min(LOSS_TAIL_STEPS, steps) :]
    require(max(early) <= LOSS_EARLY_MAX, "Early loss difference exceeds the fixed tolerance")
    require(statistics.mean(tail) <= LOSS_TAIL_MEAN, "Tail loss difference exceeds the fixed tolerance")
    require(statistics.mean(differences) <= LOSS_OVERALL_MEAN, "Overall loss difference exceeds the fixed tolerance")
    return {
        "steps": steps,
        "early_max_absolute_difference": max(early),
        "tail_mean_absolute_difference": statistics.mean(tail),
        "mean_absolute_difference": statistics.mean(differences),
        "max_absolute_difference": max(differences),
        "first_loss": {"dynamic": dynamic_rows[0]["loss"], "cinn": cinn_rows[0]["loss"]},
        "last_loss": {"dynamic": dynamic_rows[-1]["loss"], "cinn": cinn_rows[-1]["loss"]},
    }


def compare_training(meta, folders):
    steps = meta[("dynamic", "train")]["steps"]
    warmup = meta[("dynamic", "train")]["warmup"]
    rows = {mode: read_rows(folders[(mode, "train")] / "losses.jsonl") for mode in ["dynamic", "cinn"]}
    training = {"loss": compare_losses(rows["dynamic"], rows["cinn"], steps), "timing": {}, "parameter_update": {}}
    measured = {}
    for mode in ["dynamic", "cinn"]:
        completion = read_json(folders[(mode, "train")] / "completed.json")
        require(completion["steps"] == steps and completion["loss_steps"] == steps, "Incomplete training")
        require(
            completion["parameters_updated"] and all(completion["parameters_updated"].values()), "Params unchanged"
        )
        times = read_rows(folders[(mode, "train")] / "timing.jsonl")
        require(len(times) == steps, "Missing training timing steps")
        require([row["step"] for row in times] == list(range(1, steps + 1)), "Unordered training timing steps")
        require(
            all(math.isfinite(row["seconds"]) and row["seconds"] > 0 for row in times),
            "Invalid training timing",
        )
        require(
            all(row["samples"] == meta[(mode, "train")]["batch_size"] for row in times),
            "Unexpected samples per step",
        )
        stable = [row for row in times if row["step"] > warmup and not row.get("instrumented", False)]
        require(stable, "No stable training steps after warmup")
        measured[mode] = stable
        evidence = read_json(folders[(mode, "train")] / "evidence.json")
        require(all(evidence["updated"].values()), f"Selected parameters were not updated in {mode}")
        require(
            all(
                math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0 and row["grad_nonzero_fraction"] > 0
                for row in evidence["gradient_rows"]
            ),
            f"Missing non-zero gradients in {mode}",
        )
        training["parameter_update"][mode] = {
            "parameters": len(evidence["updated"]),
            "updated": all(evidence["updated"].values()),
            "final_norms": {name: item["norm"] for name, item in evidence["final"].items()},
            "memory": evidence["memory"],
        }
        training["timing"][mode] = {
            "cold_start_seconds": completion["cold_start_seconds"],
            "measured_steps": len(stable),
            "mean_step_ms": statistics.mean(row["seconds"] for row in stable) * 1000,
            "median_step_ms": statistics.median(row["seconds"] for row in stable) * 1000,
            # batch_size samples are consumed per step, so this rate is samples/s, not steps/s
            "samples_per_second": sum(row["samples"] for row in stable) / sum(row["seconds"] for row in stable),
        }
    training["timing"]["throughput_gain_percent"] = (
        training["timing"]["cinn"]["samples_per_second"] / training["timing"]["dynamic"]["samples_per_second"] - 1
    ) * 100
    relative = {}
    for name in training["parameter_update"]["dynamic"]["final_norms"]:
        a = training["parameter_update"]["dynamic"]["final_norms"][name]
        b = training["parameter_update"]["cinn"]["final_norms"][name]
        relative[name] = abs(a - b) / max(abs(a), abs(b), 1e-12)
    training["parameter_update"]["final_norm_relative_difference"] = relative
    return training


def compare_inference(meta, folders):
    import numpy as np

    result = {}
    logits = {}
    for mode in ["dynamic", "cinn"]:
        completion = read_json(folders[(mode, "infer")] / "completed.json")
        require(completion["iterations"] == meta[(mode, "infer")]["iterations"], "Incomplete inference")
        item = read_json(folders[(mode, "infer")] / "result.json")
        require(len(item["times_ms"]) == item["iterations"], "Invalid inference timing count")
        require(all(math.isfinite(x) and x > 0 for x in item["times_ms"]), "Invalid inference timing")
        require(math.isfinite(item["cold_start_ms"]) and item["cold_start_ms"] > 0, "Invalid inference cold start")
        logits[mode] = np.load(folders[(mode, "infer")] / "logits.npy")
        result[mode] = {
            "mean_ms": item["mean_ms"],
            "median_ms": item["median_ms"],
            "min_ms": item["min_ms"],
            "max_ms": item["max_ms"],
            "cold_start_ms": item["cold_start_ms"],
            "input_shape": item["input_shape"],
            "input_sha256": item["input_sha256"],
            "memory": item["memory"],
        }
    require(result["dynamic"]["input_sha256"] == result["cinn"]["input_sha256"], "Inference inputs differ")
    require(result["dynamic"]["input_shape"] == result["cinn"]["input_shape"], "Inference shapes differ")
    a, b = logits["dynamic"], logits["cinn"]
    require(a.shape == b.shape and a.dtype == b.dtype == np.float32, "Logits shape/dtype differ")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite logits")
    difference = np.abs(a - b)
    max_abs = float(difference.max())
    mean_abs = float(difference.mean())
    agreement = float((a.argmax(-1) == b.argmax(-1)).mean())
    require(max_abs <= LOGITS_MAX_ABS, "Logits difference exceeds the fixed tolerance")
    require(mean_abs <= LOGITS_MEAN_ABS, "Logits mean difference exceeds the fixed tolerance")
    require(agreement >= ARGMAX_AGREEMENT, "Argmax agreement is below the fixed tolerance")
    result["logits"] = {
        "shape": list(a.shape),
        "max_absolute_difference": max_abs,
        "mean_absolute_difference": mean_abs,
        "argmax_agreement": agreement,
    }
    result["latency_speedup_percent"] = (result["dynamic"]["mean_ms"] / result["cinn"]["mean_ms"] - 1) * 100
    result["latency_reduction_percent"] = (1 - result["cinn"]["mean_ms"] / result["dynamic"]["mean_ms"]) * 100
    return result


def write_curves(output, rows, steps):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is not installed; skipping loss plots. Install it and rerun to generate them.")
        return
    for filename, series, ylabel in [
        (
            "loss-comparison",
            [("dynamic", [row["loss"] for row in rows["dynamic"]]), ("cinn", [row["loss"] for row in rows["cinn"]])],
            "Loss",
        ),
        (
            "loss-diff",
            [("CINN - dynamic", [b["loss"] - a["loss"] for a, b in zip(rows["dynamic"], rows["cinn"])])],
            "Loss difference",
        ),
    ]:
        figure, axis = plt.subplots(figsize=(10, 5))
        for label, values in series:
            axis.plot(range(1, steps + 1), values, label=label)
        axis.set_xlabel("Optimizer step")
        axis.set_ylabel(ylabel)
        axis.legend()
        figure.tight_layout()
        figure.savefig(Path(output).parent / f"{filename}.png", dpi=150)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dynamic-train", type=Path, required=True)
    parser.add_argument("--dynamic-infer", type=Path, required=True)
    parser.add_argument("--cinn-train", type=Path, required=True)
    parser.add_argument("--cinn-infer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="comparison.json output path")
    args = parser.parse_args()
    folders = {
        ("dynamic", "train"): args.dynamic_train.resolve(),
        ("dynamic", "infer"): args.dynamic_infer.resolve(),
        ("cinn", "train"): args.cinn_train.resolve(),
        ("cinn", "infer"): args.cinn_infer.resolve(),
    }
    meta = {key: read_json(folder / "run.json") for key, folder in folders.items()}
    check_metadata(meta)
    check_compile_evidence(meta, folders)
    training = compare_training(meta, folders)
    inference = compare_inference(meta, folders)
    steps = meta[("dynamic", "train")]["steps"]
    rows = {mode: read_rows(folders[(mode, "train")] / "losses.jsonl") for mode in ["dynamic", "cinn"]}
    result = {
        "stage": "smoke" if steps < 100 else "formal",
        "steps": steps,
        "warmup": meta[("dynamic", "train")]["warmup"],
        "iterations": meta[("dynamic", "infer")]["iterations"],
        "infer_warmup": meta[("dynamic", "infer")]["infer_warmup"],
        "tolerances": TOLERANCES,
        "checks": {
            "steps": True,
            "finite_values": True,
            "parameter_update": True,
            "resource_hashes": True,
            "input_consistency": True,
            "cinn_compile_evidence": True,
        },
        "training": training,
        "inference": inference,
    }
    write_json(args.output, result)
    with Path(args.output).with_name("loss-comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "dynamic_loss", "cinn_loss", "cinn_minus_dynamic"])
        writer.writerows(
            (a["step"], a["loss"], b["loss"], b["loss"] - a["loss"]) for a, b in zip(rows["dynamic"], rows["cinn"])
        )
    write_curves(args.output, rows, steps)
    print("COMPARISON PASSED")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
