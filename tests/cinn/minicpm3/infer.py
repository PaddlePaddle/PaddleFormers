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

"""Run full MiniCPM3 dynamic/CINN inference in separate processes and save raw data."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def worker(args):
    import paddle

    from paddleformers.transformers import MiniCPM3Config, MiniCPM3ForCausalLM

    paddle.set_device("cpu")
    paddle.seed(args.seed)
    config = MiniCPM3Config.from_pretrained(args.model_dir)
    config._attn_implementation = "eager"
    config.use_cache = False
    model = MiniCPM3ForCausalLM.from_pretrained(
        args.model_dir,
        config=config,
        convert_from_hf=not args.native_paddle,
        load_checkpoint_format="legacy",
        dtype="float32",
    )
    model.eval()
    paddle.set_device("gpu:0")
    model.to("gpu:0")
    if args.backend == "cinn":
        model = paddle.jit.to_static(model, backend="CINN")
    ids_array = np.load(args.output / "input_ids.npy", allow_pickle=False)
    ids = paddle.to_tensor(ids_array, dtype="int64")
    durations = []
    with paddle.no_grad():
        for index in range(args.warmup + args.runs):
            paddle.device.synchronize()
            start = time.perf_counter()
            logits = model(input_ids=ids, use_cache=False, return_dict=False)[0]
            paddle.device.synchronize()
            seconds = time.perf_counter() - start
            if index >= args.warmup:
                durations.append(seconds)
    values = logits.astype("float32").numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite logits")
    destination = args.output / args.backend
    np.savez_compressed(destination / "logits.npz", logits=values)
    report = {
        "backend": args.backend,
        "model_dir": str(Path(args.model_dir).resolve()),
        "model_layers": config.num_hidden_layers,
        "dtype": "float32",
        "checkpoint_format": "native_paddle" if args.native_paddle else "hf",
        "attention": "eager",
        "batch_size": 1,
        "seq_len": int(ids_array.shape[1]),
        "input_sha256": hashlib.sha256(ids_array.tobytes()).hexdigest(),
        "seed": args.seed,
        "warmup": args.warmup,
        "runs": args.runs,
        "step_seconds": durations,
        "median_ms": statistics.median(durations) * 1000,
        "paddle_version": paddle.__version__,
        "gpu": paddle.device.cuda.get_device_name(),
        "scope": "Synthetic token IDs; full-model teacher-forced logits; no generation or task accuracy assertion",
    }
    (destination / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--native-paddle", action="store_true", help="Load native pdparams with convert_from_hf=False")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("both", "dynamic", "cinn"), default="both")
    parser.add_argument("--compare-only", action="store_true", help="Compare existing paired inference outputs")
    parser.add_argument("--backend", choices=("dynamic", "cinn"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if min(args.seq_len, args.runs, args.warmup) < 1:
        parser.error("Sequence length, runs and warmup must be positive")
    if args.compare_only:
        if not compare(args.output)["passed"]:
            raise SystemExit("Inference comparison failed")
        return
    if args.backend:
        worker(args)
        return
    backends = ("dynamic", "cinn") if args.mode == "both" else (args.mode,)
    if args.mode == "both" and args.output.exists():
        parser.error("Choose a new output directory to preserve original evidence")
    if any((args.output / backend).exists() for backend in backends):
        parser.error("Refusing to overwrite existing backend evidence")
    values = np.asarray([[1] + [592, 1234, 456, 789] * ((args.seq_len + 3) // 4)], dtype="int64")[:, : args.seq_len]
    if args.output.exists():
        path = args.output / "input_ids.npy"
        if not path.is_file() or not np.array_equal(np.load(path, allow_pickle=False), values):
            parser.error("Existing input differs from the requested paired input")
    else:
        args.output.mkdir(parents=True)
        np.save(args.output / "input_ids.npy", values)
    for backend in backends:
        destination = args.output / backend
        destination.mkdir()
        environment = dict(os.environ)
        # Match the historical benchmark: select CINN only at the to_static boundary.
        environment.pop("FLAGS_use_cinn", None)
        environment.pop("FLAGS_prim_all", None)
        environment.update(NVIDIA_TF32_OVERRIDE="0", FLAGS_allocator_strategy="auto_growth")
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--backend", backend]
        with (destination / "run.log").open("w") as handle:
            process = subprocess.run(command, env=environment, stdout=handle, stderr=subprocess.STDOUT)
        if process.returncode:
            raise SystemExit(f"{backend} failed; inspect {destination / 'run.log'}")
    if args.mode == "both":
        if not compare(args.output)["passed"]:
            raise SystemExit("Inference comparison failed")
    else:
        text = (args.output / args.mode / "run.log").read_text(errors="replace")
        compiled = "Compiling subgraph with CINN backend" in text
        if compiled != (args.mode == "cinn"):
            raise SystemExit("Unexpected or missing CINN compilation marker")


def compare(output):
    reports = {name: json.loads((output / name / "result.json").read_text()) for name in ("dynamic", "cinn")}
    fields = (
        "model_dir",
        "model_layers",
        "dtype",
        "checkpoint_format",
        "attention",
        "batch_size",
        "seq_len",
        "input_sha256",
        "seed",
        "warmup",
        "runs",
        "paddle_version",
        "gpu",
    )
    for field in fields:
        if reports["dynamic"][field] != reports["cinn"][field]:
            raise ValueError(f"Mismatched inference metadata: {field}")
    input_hash = hashlib.sha256(np.load(output / "input_ids.npy", allow_pickle=False).tobytes()).hexdigest()
    if input_hash != reports["dynamic"]["input_sha256"]:
        raise ValueError("Saved input does not match inference metadata")
    if "Compiling subgraph with CINN backend" in (output / "dynamic/run.log").read_text(errors="replace"):
        raise ValueError("Unexpected CINN compilation in the dynamic baseline")
    with np.load(output / "dynamic/logits.npz") as left, np.load(output / "cinn/logits.npz") as right:
        dynamic, cinn = left["logits"], right["logits"]
        if dynamic.shape != cinn.shape or not np.isfinite(dynamic).all() or not np.isfinite(cinn).all():
            raise ValueError("Incompatible or non-finite logits")
        difference = np.abs(dynamic.astype("float64") - cinn.astype("float64"))
        matched = bool(np.allclose(dynamic, cinn, rtol=1e-4, atol=1e-4))
    reports = {name: json.loads((output / name / "result.json").read_text()) for name in ("dynamic", "cinn")}
    compiled = "Compiling subgraph with CINN backend" in (output / "cinn/run.log").read_text(errors="replace")
    comparison = {
        "passed": matched and compiled,
        "logits_allclose": matched,
        "cinn_compilation_observed": compiled,
        "rtol": 1e-4,
        "atol": 1e-4,
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "median_ms": {name: value["median_ms"] for name, value in reports.items()},
        "scope": reports["dynamic"]["scope"],
    }
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2), flush=True)
    return comparison


if __name__ == "__main__":
    main()
