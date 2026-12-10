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

"""Run a layer-reduced ShieldGemma 2 checkpoint on one GPU."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

MODEL = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--task", choices=("infer", "train"), required=True)
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="gpu:0")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--verify-gradients", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    selected_gpu = os.environ.get("SHIELD_GEMMA_GPU_INDEX", os.environ.get("GPU_INDEX", "0"))
    if not selected_gpu.isdigit():
        parser.error("SHIELD_GEMMA_GPU_INDEX must be a nonnegative physical GPU index")
    args.gpu_index = int(selected_gpu)
    if args.output.exists() or args.steps < 1 or not 0 <= args.warmup < args.steps:
        parser.error("choose a new output directory and require 0 <= warmup < steps")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    if not 0 <= args.label_smoothing < 1:
        parser.error("require 0 <= label-smoothing < 1")
    if args.device == "gpu:0" and os.environ.get("CUDA_VISIBLE_DEVICES") != selected_gpu:
        parser.error(f"physical GPU{selected_gpu} must be selected with CUDA_VISIBLE_DEVICES={selected_gpu}")
    if args.device == "cpu" and (args.mode != "dynamic" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        parser.error("CPU runs require dynamic mode and CUDA_VISIBLE_DEVICES=''")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    runtime_names = [p.name for p in MODEL.iterdir() if p.suffix in (".py", ".json")]
    before_runtime = {name: digest_file(MODEL / name) for name in runtime_names}
    write_json(args.output / "runtime-lock.json", before_runtime)
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(MODEL))
    sys.path.insert(0, str(args.source.resolve()))

    from source_snapshot import source_state

    before_source = source_state(args.source.resolve())
    for flag in ("FLAGS_prim_enable_dynamic", "FLAGS_prim_all", "FLAGS_use_cinn"):
        os.environ[flag] = "true" if args.mode == "cinn" else "false"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["FLAGS_use_cuda_managed_memory"] = "false"
    os.environ["FLAGS_allocator_strategy"] = "auto_growth"

    import numpy as np
    import paddle
    from batches import INPUT_NAMES
    from classification_graph import ShieldGemma2InferGraph
    from graphs import FullTrainingGraph
    from paddle.base import core
    from run_classification import checkpoint_assets
    from training_checks import TrainingChecks

    import paddleformers
    from paddleformers.transformers import (
        ShieldGemma2Config,
        ShieldGemma2ForImageClassification,
    )
    from paddleformers.transformers.model_utils import dtype_guard

    if Path(paddleformers.__file__).resolve().parent != args.source.resolve() / "paddleformers":
        raise ValueError("PaddleFormers import differs from the locked checkout")
    config = json.loads((args.checkpoint / "config.json").read_text())
    text_layers = config["text_config"]["num_hidden_layers"]
    vision_layers = config["vision_config"]["num_hidden_layers"]
    if (text_layers, vision_layers) != (17, 14):
        raise ValueError("reduced checkpoint must retain fewer than the original layers")

    if args.device == "gpu:0":
        subprocess_check_gpu(args.gpu_index)
    paddle.set_device("cpu")
    paddle.seed(args.seed)
    np.random.seed(args.seed)
    if getattr(core, "set_cublas_switch", None) is not None:
        core.set_cublas_switch(False)
    if getattr(core, "set_cudnn_switch", None) is not None:
        core.set_cudnn_switch(False)
    print("LOADING_REDUCED_CHECKPOINT_ON_CPU", flush=True)
    with dtype_guard("float32"):
        model, batches, assets = checkpoint_assets(
            paddle,
            ShieldGemma2Config,
            ShieldGemma2ForImageClassification,
            args.checkpoint.resolve(),
            args.batches.resolve(),
        )
    parameters = list(model.named_parameters())
    parameter_count = sum(math.prod(parameter.shape) for _, parameter in parameters)
    if parameter_count != 2497461856:
        raise ValueError("expected the uploaded 2,497,461,856-parameter checkpoint")
    if any(parameter.stop_gradient for _, parameter in parameters):
        raise ValueError("reduced validation does not freeze parameters")
    if any(parameter.dtype != paddle.float32 for _, parameter in parameters):
        raise ValueError("all reduced model parameters must be FP32")
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("tied embedding and output head required")
    training = args.task == "train"
    paddle.set_device(args.device)
    model.to(device=args.device)
    model.train() if training else model.eval()
    graph = FullTrainingGraph(model, args.label_smoothing) if training else ShieldGemma2InferGraph(model)
    graph.train() if training else graph.eval()
    if args.mode == "cinn":
        graph = paddle.jit.to_static(graph, full_graph=True)
    optimizer = (
        paddle.optimizer.AdamW(parameters=model.parameters(), learning_rate=args.learning_rate, weight_decay=0.0)
        if training
        else None
    )
    training_checks = TrainingChecks(model, args.verify_gradients) if training else None
    names = INPUT_NAMES + (("labels",) if training else ())
    inputs = [tuple(paddle.to_tensor(batch[name]) for name in names) for batch in batches]
    assets.update(
        parameter_count=parameter_count,
        trainable_parameter_count=parameter_count,
        parameter_groups=len(parameters),
        text_layers=text_layers,
        vision_layers=vision_layers,
        compute_dtype="float32",
        tf32=False,
        sequence_length=int(inputs[0][0].shape[1]),
        image_size=config["vision_config"]["image_size"],
        head_embedding_shared=True,
        strict_loading=True,
        graph_training=training,
        managed_memory=False,
        recompute_blocks=False,
    )
    write_json(
        args.output / "model.json",
        {
            "assets": assets,
            "source": before_source,
            "hyperparameters": {
                "seed": args.seed,
                "learning_rate": args.learning_rate,
                "label_smoothing": args.label_smoothing,
                "verify_gradients": args.verify_gradients,
            },
        },
    )
    print("REDUCED_MODEL_LOADED " + json.dumps(assets), flush=True)

    records = []
    process_start = time.perf_counter()
    with (paddle.enable_grad() if training else paddle.no_grad()):
        with (args.output / "steps.jsonl").open("x", encoding="utf-8") as stream:
            for step in range(args.steps):
                if args.device == "gpu:0":
                    paddle.device.synchronize()
                started = time.perf_counter()
                outputs = graph(*inputs[step % len(inputs)])
                if training:
                    outputs.backward()
                    training_checks.gradients(model, step)
                    optimizer.step()
                    optimizer.clear_grad()
                if args.device == "gpu:0":
                    paddle.device.synchronize()
                elapsed = time.perf_counter() - started
                row = {"step": step, "batch": step % len(inputs), "step_time_s": elapsed}
                if training:
                    row["loss"] = float(outputs)
                    row["gradient_audited"] = step in training_checks.checked_steps
                    if not math.isfinite(row["loss"]) or row["loss"] < 0:
                        raise FloatingPointError("nonfinite reduced model loss")
                else:
                    logits, probabilities = (value.numpy() for value in outputs)
                    row.update(
                        logits=logits.tolist(),
                        probabilities=probabilities.tolist(),
                        predictions=logits.argmax(-1).tolist(),
                    )
                records.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print("STEP " + json.dumps(row), flush=True)

    steady = records[args.warmup :]
    steady_mean = sum(row["step_time_s"] for row in steady) / len(steady)
    result = {
        "task": args.task,
        "mode": args.mode,
        "device": args.device,
        "dtype": "float32",
        "amp": False,
        "tf32": False,
        "managed_memory": False,
        "recompute_blocks": False,
        "seed": args.seed,
        "learning_rate": args.learning_rate if training else None,
        "optimizer": "AdamW" if training else None,
        "weight_decay": 0.0,
        "label_smoothing": args.label_smoothing,
        "world_size": 1,
        "steps": args.steps,
        "warmup_steps": args.warmup,
        "assets": assets,
        "records": records,
        "steady_mean_step_s": steady_mean,
        "steady_samples_per_s": 1 / steady_mean,
        "first_step_s_includes_trace_compile": records[0]["step_time_s"],
        "loop_wall_s": time.perf_counter() - process_start,
        "process_work_s": time.perf_counter() - process_start,
        "gpu_peak_allocated_bytes": paddle.device.cuda.max_memory_allocated() if args.device == "gpu:0" else None,
        "gpu_peak_reserved_bytes": paddle.device.cuda.max_memory_reserved() if args.device == "gpu:0" else None,
        "compiled_boundary": f"reduced {text_layers}-text/{vision_layers}-vision classifier and CE; optimizer outside graph",
        "timing_scope": "GPU-synchronized forward or forward+loss+backward+AdamW+requested gradient audits; input loading/logging excluded",
        "safety_accuracy_claim": False,
        "code_verified_unchanged": True,
        "environment": {
            "python": platform.python_version(),
            "paddle": paddle.__version__,
            "paddle_commit": paddle.version.commit,
            "cuda": paddle.version.cuda(),
            "cudnn": paddle.version.cudnn(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "physical_gpu_index": args.gpu_index,
            "allocator_strategy": os.environ["FLAGS_allocator_strategy"],
            **before_source,
            "runner_sha256": digest_file(Path(__file__)),
            "graph_sha256": digest_file(MODEL / "classification_graph.py"),
            "loader_sha256": digest_file(MODEL / "run_classification.py"),
        },
    }
    if training:
        result.update(training_checks.finish(model, optimizer, args.output / "training-audit.json"))
    if before_source != source_state(args.source.resolve()):
        raise ValueError("locked PaddleFormers source changed during execution")
    if before_runtime != {name: digest_file(MODEL / name) for name in runtime_names}:
        raise ValueError("reduced runner or runtime helper changed during execution")
    write_json(args.output / "result.json", result)
    print(
        "FINISHED " + json.dumps({key: result[key] for key in ("task", "mode", "steps", "steady_mean_step_s")}),
        flush=True,
    )


def subprocess_check_gpu(gpu_index):
    import subprocess

    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    free_mib, total_mib, utilization = map(int, output.split(","))
    return {"free_mib": free_mib, "total_mib": total_mib, "utilization": utilization}


if __name__ == "__main__":
    main()
