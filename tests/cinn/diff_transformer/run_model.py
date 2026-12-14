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

"""Tiny Diff-Transformer dynamic/CINN train-and-inference entry; not full-model convergence acceptance."""
import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROJECT = REPO.parent
DEFAULT_MODEL_DIR = PROJECT / "assets" / "weights" / "reduced"
DEFAULT_DATA_DIR = PROJECT / "assets" / "datasets" / "tiny_shakespeare"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "cinn"))

from checkpoint_utils import strict_set_state_dict  # noqa: E402

SELECTED_PARAMETERS = [
    "model.embed_tokens.weight",
    "model.layers.0.attn.q_proj.weight",
    "model.layers.0.attn.lambda_q1",
    "model.layers.0.attn.subln.weight",
    "model.layers.0.mlp.0.weight",
    "model.layers.1.attn.v_proj.weight",
    "model.layers.1.attn.o_proj.weight",
    "model.norm.weight",
    "lm_head.weight",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_row(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True, help="Execution mode: eager or CINN")
    parser.add_argument(
        "--task", choices=["train", "infer"], required=True, help="Task: training or independent forward inference"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory for this task; must not exist"
    )
    parser.add_argument(
        "--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Shared initial checkpoint directory"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Tiny Shakespeare dataset directory")
    parser.add_argument("--steps", type=int, default=1000, help="Total training steps, including warmup")
    parser.add_argument("--warmup", type=int, default=50, help="Leading steps excluded from training throughput")
    parser.add_argument(
        "--infer-warmup", type=int, default=50, help="Inference warmup iterations, including first compilation"
    )
    parser.add_argument("--iterations", type=int, default=150, help="Measured inference iterations, excluding warmup")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="AdamW learning rate; small enough that 1000-step trajectories stay within the fixed pointwise tolerances",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size")
    parser.add_argument("--seq-len", type=int, default=128, help="Training sequence length")
    parser.add_argument(
        "--device", default="gpu:0", help="Paddle device name; GPU index is relative to visible devices"
    )
    args = parser.parse_args(argv)
    require(args.steps > 0 and args.iterations > 0, "Steps and iterations must be positive")
    require(0 <= args.warmup < args.steps, "warmup must be smaller than steps")
    require(args.infer_warmup >= 1, "infer-warmup must be at least 1")
    return args


def configure_mode(mode):
    enabled = "true" if mode == "cinn" else "false"
    for flag in ["FLAGS_use_cinn", "FLAGS_prim_all", "FLAGS_prim_enable_dynamic"]:
        os.environ[flag] = enabled
    os.environ["FLAGS_enable_fuse_parallel_matmul_pass"] = "false"
    if mode == "cinn":
        # Real JIT kernel evidence requires IR printing during CINN compilation.
        os.environ["FLAGS_print_ir"] = "true"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["FLAGS_allow_tf32_cublas"] = "0"
    os.environ["FLAGS_allow_tf32_cudnn"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def synchronize(paddle):
    if paddle.device.is_compiled_with_cuda() and str(paddle.get_device()).startswith("gpu"):
        paddle.device.synchronize()


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def memory_stats(paddle):
    if not paddle.device.is_compiled_with_cuda() or not str(paddle.get_device()).startswith("gpu"):
        return {}
    return {
        "peak_allocated_mb": paddle.device.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mb": paddle.device.cuda.max_memory_reserved() / 2**20,
    }


def verify_assets(model_dir, data_dir):
    manifest = read_json(HERE / "asset_manifest.json")
    for group, base in (("model", Path(model_dir)), ("data", Path(data_dir).parent)):
        for name, expected in manifest[group].items():
            resource = Path(base) / name
            require(resource.is_file(), f"Missing resource: {resource}")
            require(resource.stat().st_size == expected["bytes"], f"Size mismatch: {resource}")
            require(sha256_file(resource) == expected["sha256"], f"SHA256 mismatch: {resource}")
    return {
        "asset_manifest_sha256": sha256_file(HERE / "asset_manifest.json"),
        "model_files": {name: sha256_file(Path(model_dir) / name) for name in manifest["model"]},
        "data_files": {name: sha256_file(Path(data_dir).parent / name) for name in manifest["data"]},
    }


def model_source_hashes():
    return {
        str(path.relative_to(REPO)): sha256_file(path)
        for path in sorted((REPO / "paddleformers/transformers/diff_transformer").glob("*.py"))
    }


def build_model(paddle, model_dir):
    from paddleformers.transformers.diff_transformer.configuration import (
        DiffTransformerConfig,
    )
    from paddleformers.transformers.diff_transformer.modeling import (
        DiffTransformerForCausalLM,
    )

    config_dict = read_json(Path(model_dir) / "config.json")
    config = DiffTransformerConfig(**config_dict)
    model = DiffTransformerForCausalLM(config)
    state = paddle.load(str(Path(model_dir) / "model_state.pdparams"))
    parameter_manifest = read_json(Path(model_dir) / "manifest.json")["parameters"]
    require(set(parameter_manifest) == set(state), "Checkpoint keys differ from the parameter manifest")
    for name, expected in parameter_manifest.items():
        tensor = state[name]
        require(list(tensor.shape) == expected["shape"], f"Shape mismatch for {name}")
        require(str(tensor.dtype) == expected["dtype"], f"Dtype mismatch for {name}")
        require(tensor_sha256(tensor) == expected["sha256"], f"Parameter SHA256 mismatch for {name}")
    strict_set_state_dict(model, state)
    for name, parameter in model.named_parameters():
        require(str(parameter.dtype) == "paddle.float32", f"Expected FP32 parameter: {name}")
    return config, model


def compile_blocks(paddle, model, mode):
    if mode == "dynamic":
        return
    strategy = paddle.static.BuildStrategy()
    strategy.build_cinn_pass = True
    for layer in model.model.layers:
        layer.forward = paddle.jit.to_static(layer.forward, full_graph=True, build_strategy=strategy)


def compile_evidence(model, mode):
    if mode == "dynamic":
        return {"scope": "eager", "compiled_layers": 0, "program_cache_counts": []}
    counts = [len(layer.forward.program_cache) for layer in model.model.layers]
    require(all(count > 0 for count in counts), "CINN mode did not compile every decoder block")
    evidence = {
        "scope": "decoder_blocks",
        "compiled_layers": len(counts),
        "program_cache_counts": counts,
        "entry": "paddle.jit.to_static(full_graph=True, build_strategy=BuildStrategy(build_cinn_pass=True))",
        "print_ir": os.environ.get("FLAGS_print_ir") == "true",
        "jit_kernel_log_pattern": "cinn_runtime.jit_kernel",
    }
    print("CINN_COMPILE_EVIDENCE", evidence, flush=True)
    return evidence


def train_batch(np, ids, step, batch_size, seq_len):
    span = ids.size - seq_len - 1
    start = ((step - 1) * batch_size * seq_len) % span
    # Clamp so the full batch window fits; only steps that would otherwise
    # read past the end of the token stream are affected, all others unchanged.
    start = min(start, ids.size - batch_size * seq_len)
    return np.stack(
        [ids[start + index * seq_len : start + index * seq_len + seq_len] for index in range(batch_size)]
    ).astype("int64")


def capture_gradients(paddle, model, step):
    parameters = dict(model.named_parameters())
    rows = []
    for name in SELECTED_PARAMETERS:
        parameter = parameters[name]
        require(parameter.grad is not None, f"Missing gradient for {name}")
        gradient = parameter.grad
        rows.append(
            {
                "step": step,
                "parameter": name,
                "grad_norm": float(paddle.norm(gradient).item()),
                "grad_nonzero_fraction": float((gradient != 0).astype("float32").mean().item()),
                "grad_sha256": tensor_sha256(gradient),
            }
        )
    return rows


def run_training(args):
    import numpy as np
    import paddle

    train_ids = np.load(Path(args.data_dir) / "train_ids.npy")
    require(train_ids.size > args.batch_size * args.seq_len + 1, "Training data is too small")

    paddle.seed(args.seed)
    _, model = build_model(paddle, args.model_dir)
    compile_blocks(paddle, model, args.mode)
    model.train()
    parameters = dict(model.named_parameters())
    for name in SELECTED_PARAMETERS:
        require(name in parameters, f"Unknown selected parameter: {name}")

    optimizer = paddle.optimizer.AdamW(
        learning_rate=args.learning_rate, parameters=model.parameters(), weight_decay=0.01
    )
    initial = {
        name: {
            "norm": float(paddle.norm(parameters[name]).item()),
            "sha256": tensor_sha256(parameters[name]),
        }
        for name in SELECTED_PARAMETERS
    }
    instrumented_steps = {1, max(1, args.steps // 2), args.steps}
    gradient_rows = []
    update_rows = []
    cold_start = None
    losses = []

    for step in range(1, args.steps + 1):
        ids_np = train_batch(np, train_ids, step, args.batch_size, args.seq_len)
        ids = paddle.to_tensor(ids_np)
        input_sha256 = hashlib.sha256(ids_np.tobytes()).hexdigest()
        masks = paddle.ones(ids.shape, dtype="int64")
        snapshot = {}
        if step in instrumented_steps:
            snapshot = {name: parameters[name].numpy().copy() for name in SELECTED_PARAMETERS}
        synchronize(paddle)
        started = time.perf_counter()
        loss, _ = model(ids, labels=ids, attention_mask=masks)
        loss.backward()
        if step in instrumented_steps:
            gradient_rows.extend(capture_gradients(paddle, model, step))
        optimizer.step()
        optimizer.clear_grad()
        synchronize(paddle)
        elapsed = time.perf_counter() - started
        if step == 1:
            cold_start = elapsed
        loss_value = float(loss.item())
        require(math.isfinite(loss_value), f"Nonfinite loss at step {step}")
        losses.append(loss_value)
        append_row(
            args.output / "losses.jsonl",
            {
                "step": step,
                "loss": loss_value,
                "input_sha256": input_sha256,
                "warmup": step <= args.warmup,
                "instrumented": step in instrumented_steps,
            },
        )
        append_row(
            args.output / "timing.jsonl",
            {"step": step, "seconds": elapsed, "samples": args.batch_size, "instrumented": step in instrumented_steps},
        )
        if step in instrumented_steps:
            for name in SELECTED_PARAMETERS:
                delta = parameters[name].numpy() - snapshot[name]
                update_rows.append(
                    {
                        "step": step,
                        "parameter": name,
                        "update_norm": float(np.linalg.norm(delta)),
                        "update_nonzero": bool(np.any(delta != 0)),
                    }
                )
        print(f"CINN_BENCH_LOSS {step} {loss_value:.17g}", flush=True)
        if step == 1 or step % 100 == 0:
            print(f"TRAIN_PROGRESS step={step} loss={loss_value:.6f} seconds={elapsed:.4f}", flush=True)

    final = {
        name: {
            "norm": float(paddle.norm(parameters[name]).item()),
            "sha256": tensor_sha256(parameters[name]),
        }
        for name in SELECTED_PARAMETERS
    }
    paddle.save(model.state_dict(), str(args.output / "final_state.pdparams"))
    evidence = compile_evidence(model, args.mode)
    updated = {
        name: bool(initial[name]["sha256"] != final[name]["sha256"] and final[name]["norm"] > 0) for name in initial
    }
    require(all(updated.values()), "Some selected parameters were not updated during training")
    require(
        all(row["grad_norm"] > 0 and row["grad_nonzero_fraction"] > 0 for row in gradient_rows),
        "Instrumented gradients must be non-zero",
    )
    require(all(row["update_nonzero"] for row in update_rows), "Instrumented optimizer steps must update parameters")
    write_json(
        args.output / "evidence.json",
        {
            "selected_parameters": SELECTED_PARAMETERS,
            "initial": initial,
            "final": final,
            "updated": updated,
            "gradient_rows": gradient_rows,
            "update_rows": update_rows,
            "instrumented_steps": sorted(instrumented_steps),
            "memory": memory_stats(paddle),
        },
    )
    result = {
        "steps": args.steps,
        "loss_steps": len(losses),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "cold_start_seconds": cold_start,
        "warmup": args.warmup,
        "compile_evidence": evidence,
        "parameters_updated": updated,
    }
    write_json(args.output / "completed.json", result)
    print("CINN_BENCH_TRAIN", json.dumps(result, ensure_ascii=False), flush=True)


def run_inference(args):
    import numpy as np
    import paddle

    ids_np = np.load(Path(args.data_dir) / "inference_ids.npy").astype("int64")
    require(ids_np.ndim == 2, "Inference ids must be 2D")
    max_positions = int(read_json(Path(args.model_dir) / "config.json")["max_position_embeddings"])
    require(ids_np.shape[1] <= max_positions, "Inference sequence exceeds max_position_embeddings")
    input_sha256 = hashlib.sha256(ids_np.tobytes()).hexdigest()
    inputs = {
        "input_ids": paddle.to_tensor(ids_np),
        "attention_mask": paddle.ones(ids_np.shape, dtype="int64"),
    }

    paddle.seed(args.seed)
    _, model = build_model(paddle, args.model_dir)
    compile_blocks(paddle, model, args.mode)
    model.eval()

    if paddle.device.is_compiled_with_cuda() and str(paddle.get_device()).startswith("gpu"):
        paddle.device.cuda.reset_max_memory_allocated()
        paddle.device.cuda.reset_max_memory_reserved()
    times = []
    cold_start_ms = None
    prediction = None
    with paddle.no_grad():
        for warmup_index in range(args.infer_warmup):
            synchronize(paddle)
            started = time.perf_counter()
            prediction = model(**inputs)
            synchronize(paddle)
            elapsed_ms = (time.perf_counter() - started) * 1000
            if warmup_index == 0:
                cold_start_ms = elapsed_ms
        for iteration in range(args.iterations):
            synchronize(paddle)
            started = time.perf_counter()
            prediction = model(**inputs)
            synchronize(paddle)
            elapsed_ms = (time.perf_counter() - started) * 1000
            require(math.isfinite(elapsed_ms) and elapsed_ms > 0, "Invalid inference timing")
            times.append(elapsed_ms)
            append_row(args.output / "timing.jsonl", {"iteration": iteration + 1, "milliseconds": elapsed_ms})
        logits = prediction.numpy()
    require(logits.dtype == np.float32, "Logits must be FP32")
    require(np.isfinite(logits).all(), "Nonfinite inference logits")
    np.save(args.output / "logits.npy", logits)
    evidence = compile_evidence(model, args.mode)
    result = {
        "iterations": args.iterations,
        "infer_warmup": args.infer_warmup,
        "cold_start_ms": cold_start_ms,
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "times_ms": times,
        "input_shape": list(ids_np.shape),
        "input_sha256": input_sha256,
        "compile_evidence": evidence,
        "memory": memory_stats(paddle),
    }
    write_json(args.output / "result.json", result)
    write_json(
        args.output / "completed.json",
        {"iterations": len(times), "finite_logits": True, "compile_evidence": evidence},
    )
    print("CINN_BENCH_INFERENCE", json.dumps(result, ensure_ascii=False), flush=True)


def runtime_flags(paddle):
    flags = paddle.get_flags(
        [
            "FLAGS_enable_fuse_parallel_matmul_pass",
            "FLAGS_use_cinn",
            "FLAGS_prim_enable_dynamic",
            "FLAGS_print_ir",
        ]
    )
    from paddle.base import core

    flags["FLAGS_prim_all"] = bool(core._is_fwd_prim_enabled() and core._is_bwd_prim_enabled())
    return flags


def main(argv=None):
    args = parse_args(argv)
    args.model_dir = Path(args.model_dir).resolve()
    args.data_dir = Path(args.data_dir).resolve()
    args.output = Path(args.output).resolve()
    configure_mode(args.mode)
    assets = verify_assets(args.model_dir, args.data_dir)

    import paddle

    import paddleformers

    require(Path(paddleformers.__file__).resolve().is_relative_to(REPO), "PaddleFormers must come from this checkout")
    require(not args.output.exists(), f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)
    paddle.set_device(args.device)
    if str(args.device).startswith("gpu"):
        require(bool(paddle.device.is_compiled_with_cuda()), "Paddle is not compiled with CUDA")
        require(paddle.device.cuda.device_count() > 0, "No visible GPU")

    config = read_json(args.model_dir / "config.json")
    metadata = {
        "mode": args.mode,
        "task": args.task,
        "steps": args.steps,
        "warmup": args.warmup,
        "infer_warmup": args.infer_warmup,
        "iterations": args.iterations,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "dtype": "float32",
        "optimizer": "AdamW(weight_decay=0.01)",
        "input_builder": "rolling_offset=(step-1)*batch_size*seq_len modulo (tokens-seq_len-1), clamped to tokens-batch_size*seq_len",
        "paddle": paddle.__version__,
        "paddle_commit": paddle.version.commit,
        "python": sys.version,
        "cuda": paddle.version.cuda(),
        "cudnn": paddle.version.cudnn(),
        "device": args.device,
        "gpu_name": paddle.device.cuda.get_device_name() if args.device.startswith("gpu") else "cpu",
        "num_hidden_layers": config["num_hidden_layers"],
        "vocab_size": config["vocab_size"],
        "hidden_size": config["hidden_size"],
        "num_attention_heads": config["num_attention_heads"],
        "head_dim": config["head_dim"],
        **assets,
        "config_sha256": sha256_file(args.model_dir / "config.json"),
        "param_manifest_sha256": sha256_file(args.model_dir / "manifest.json"),
        "model_source": model_source_hashes(),
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "flags": runtime_flags(paddle),
        "tf32_environment": {
            key: os.environ[key]
            for key in ["NVIDIA_TF32_OVERRIDE", "FLAGS_allow_tf32_cublas", "FLAGS_allow_tf32_cudnn"]
        },
        "compile_scope": "decoder_blocks; embedding/lm_head/loss remain eager",
    }
    write_json(args.output / "run.json", metadata)
    if args.task == "train":
        run_training(args)
    else:
        run_inference(args)


if __name__ == "__main__":
    main()
