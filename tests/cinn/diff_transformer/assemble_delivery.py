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

"""Assemble delivery materials after a passed formal CINN comparison run.

Copies comparison artifacts, per-run metadata and pipeline/train/infer logs into a
new delivery directory, then writes summary.json and delivery_manifest.json with
SHA256 for every artifact. Source results are only read, never moved or modified.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True, help="Formal comparison.json path")
    parser.add_argument("--dynamic-train", type=Path, required=True)
    parser.add_argument("--dynamic-infer", type=Path, required=True)
    parser.add_argument("--cinn-train", type=Path, required=True)
    parser.add_argument("--cinn-infer", type=Path, required=True)
    parser.add_argument("--pipeline-dir", type=Path, required=True, help="logs/pipeline/<run_id> directory")
    parser.add_argument("--logs-root", type=Path, required=True, help="Project logs directory")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Delivery output directory; must not exist")
    args = parser.parse_args()

    comparison = read_json(args.comparison)
    require(comparison.get("stage") == "formal", "Only a formal comparison can be delivered")
    checks = comparison.get("checks", {})
    require(bool(checks) and all(checks.values()), "Formal comparison has failed checks")

    output = args.output.resolve()
    require(not output.exists(), f"Refusing to overwrite existing delivery: {output}")
    runs = {
        "dynamic-train": args.dynamic_train.resolve(),
        "dynamic-infer": args.dynamic_infer.resolve(),
        "cinn-train": args.cinn_train.resolve(),
        "cinn-infer": args.cinn_infer.resolve(),
    }
    artifacts = []

    def place(source, relative):
        source = Path(source)
        require(source.is_file(), f"Missing delivery artifact: {source}")
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        artifacts.append({"path": relative, "bytes": target.stat().st_size, "sha256": sha256_file(target)})

    for name in ["comparison.json", "loss-comparison.csv", "loss-comparison.png", "loss-diff.png"]:
        source = args.comparison.parent / name
        if source.is_file():
            place(source, f"comparison/{name}")
    for label, folder in runs.items():
        for name in ["run.json", "completed.json"]:
            place(folder / name, f"runs/{label}/{name}")
        extra = "evidence.json" if label.endswith("-train") else "result.json"
        place(folder / extra, f"runs/{label}/{extra}")
        if (folder / "cinn_jit_kernel_evidence.json").is_file():
            place(folder / "cinn_jit_kernel_evidence.json", f"runs/{label}/cinn_jit_kernel_evidence.json")
    for name in ["pipeline.log", "pipeline.pid", "status", "gpu.txt", "command.txt"]:
        source = args.pipeline_dir / name
        if source.is_file():
            place(source, f"logs/{name}")
    for task in ["train", "infer"]:
        for tag in ["dy", "cinn"]:
            source = args.logs_root / task / args.run_id / f"formal-{tag}.log"
            if source.is_file():
                place(source, f"logs/{task}-{tag}.log")

    metadata = read_json(runs["dynamic-train"] / "run.json")
    summary = {
        "run_id": args.run_id,
        "stage": comparison["stage"],
        "steps": comparison["steps"],
        "warmup": comparison["warmup"],
        "inference_iterations": comparison["iterations"],
        "tolerances": comparison["tolerances"],
        "checks": checks,
        "training_loss": comparison["training"]["loss"],
        "inference_logits": comparison["inference"]["logits"],
        "performance": {
            "training_throughput_gain_percent": comparison["training"]["timing"]["throughput_gain_percent"],
            "inference_latency_reduction_percent": comparison["inference"]["latency_reduction_percent"],
            "dynamic_mean_ms": comparison["inference"]["dynamic"]["mean_ms"],
            "cinn_mean_ms": comparison["inference"]["cinn"]["mean_ms"],
        },
        "environment": {
            key: metadata[key]
            for key in ["paddle", "paddle_commit", "python", "cuda", "cudnn", "device", "gpu_name", "repo_head"]
        },
        "compile_scope": metadata["compile_scope"],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "delivery_manifest.json").write_text(
        json.dumps({"run_id": args.run_id, "artifacts": artifacts}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"DELIVERY_ASSEMBLED {output} ({len(artifacts)} artifacts)")


if __name__ == "__main__":
    main()
