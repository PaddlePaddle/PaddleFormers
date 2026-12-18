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

"""Granite 4.0-350M-base dynamic/CINN training and fixed-input inference entry."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROJECT = REPO.parent
DEFAULT_CHECKPOINT = PROJECT / "assets" / "weights" / "initial"
DEFAULT_DATA = PROJECT / "assets" / "datasets" / "gsm8k"
sys.path.insert(0, str(REPO))

SELECTED_PARAMETERS = [
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.shared_mlp.up_gate_proj.weight",
    "model.layers.27.self_attn.o_proj.weight",
    "model.norm.weight",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    parser.add_argument("--task", choices=["train", "infer"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; must not exist")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--infer-warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--device", default="gpu:0")
    args = parser.parse_args(argv)
    require(args.steps > 0 and args.batch_size > 0 and args.seq_len > 1, "Invalid training shape")
    require(0 <= args.warmup < args.steps, "warmup must be smaller than steps")
    require(args.infer_warmup >= 1 and args.iterations >= 1, "Invalid inference schedule")
    return args


def configure_mode(mode):
    """Set compiler and precision policy before Paddle is imported."""
    os.environ["FLAGS_use_cinn"] = "true" if mode == "cinn" else "false"
    os.environ["ENABLE_CINN_IN_DY2ST"] = "1" if mode == "cinn" else "0"
    os.environ["FLAGS_enable_fuse_parallel_matmul_pass"] = "false"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["FLAGS_allow_tf32_cublas"] = "0"
    os.environ["FLAGS_allow_tf32_cudnn"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def verify_assets(checkpoint_dir, data_dir):
    manifest = read_json(HERE / "asset_manifest.json")
    checkpoint_manifest = read_json(checkpoint_dir / "manifest.json")
    tokenizer_info = read_json(data_dir / "dataset_info.json")
    for name, expected in manifest["model"]["files"].items():
        path = checkpoint_dir / name
        require(path.is_file(), f"Missing checkpoint file: {path}")
        require(path.stat().st_size == expected["bytes"], f"Checkpoint size mismatch: {path}")
        require(sha256_file(path) == expected["sha256"], f"Checkpoint SHA256 mismatch: {path}")
    for name, expected in manifest["data"]["files"].items():
        path = data_dir / name
        require(path.is_file(), f"Missing data file: {path}")
        require(path.stat().st_size == expected["bytes"], f"Data size mismatch: {path}")
        require(sha256_file(path) == expected["sha256"], f"Data SHA256 mismatch: {path}")
    require(
        read_json(checkpoint_dir / "config.json")["model_type"] == "granitemoehybrid",
        "Checkpoint config is not GraniteMoeHybrid",
    )
    return {
        "asset_manifest_sha256": sha256_file(HERE / "asset_manifest.json"),
        "checkpoint_sha256": sha256_file(checkpoint_dir / "model_state.pdparams"),
        "checkpoint_manifest_sha256": sha256_file(checkpoint_dir / "manifest.json"),
        "data_info_sha256": sha256_file(data_dir / "dataset_info.json"),
        "checkpoint_unique_parameters": checkpoint_manifest["unique_parameters"],
        "checkpoint_tensors": checkpoint_manifest["num_tensors"],
        "tokenizer_probe_sha256": tokenizer_info["tokenizer_probe_sha256"],
        "train_ids_sha256": tokenizer_info["train_ids_sha256"],
        "inference_ids_sha256": tokenizer_info["inference_ids_sha256"],
    }


def install_single_gpu_loss_shim(paddle, config):
    """Keep tensor_parallel_utils.parallel_matmul's math without its fleet probe.

    ``parallel_matmul`` unconditionally calls ``fleet.get_hybrid_communicate_group``
    inside a try/except. SOT cannot trace the attribute access to ``_hcg`` on the
    fleet module variable, so the whole model fails to compile. For a single GPU
    with tensor_model_parallel_size == 1 the original function reduces exactly to
    ``matmul(+bias)``; the shim keeps that tensor expression inside the compiled
    graph. It is applied to both modes so the baseline uses identical math.
    """
    import paddleformers.nn.criterion.loss_utils as loss_utils

    require(config.tensor_model_parallel_size == 1, "This CINN entry supports tensor_model_parallel_size=1 only")

    def parallel_matmul_single_gpu(
        lm_output,
        logit_weights,
        bias=None,
        transpose_y=False,
        tensor_model_parallel_size=1,
        tensor_parallel_output=True,
        training=False,
    ):
        logits = paddle.matmul(lm_output, logit_weights, transpose_y=transpose_y)
        if bias is not None:
            logits += bias
        return logits

    loss_utils.parallel_matmul = parallel_matmul_single_gpu


def patch_config_get(paddle, model):
    """Exclude Python-only metadata access from AST translation."""
    from paddleformers.transformers.configuration_utils import PretrainedConfig

    @paddle.jit.not_to_static
    def config_get(self, key, default=None):
        return PretrainedConfig.get(self, key, default)

    seen = set()
    for layer in [model, *model.sublayers()]:
        config = getattr(layer, "config", None)
        if config is not None and id(config) not in seen:
            seen.add(id(config))
            config.get = types.MethodType(config_get, config)


def build_model(paddle, checkpoint_dir):
    from paddleformers.transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(checkpoint_dir))
    config._attn_implementation = "eager"
    config.use_cache = False
    model = AutoModelForCausalLM.from_config(config, dtype="float32")
    state = paddle.load(str(checkpoint_dir / "model_state.pdparams"))
    manifest = read_json(checkpoint_dir / "manifest.json")["parameters"]
    require(set(manifest) == set(state), "Checkpoint keys differ from the parameter manifest")
    for name, expected in manifest.items():
        tensor = state[name]
        require(list(tensor.shape) == expected["shape"], f"Shape mismatch for {name}")
        require(str(tensor.dtype) == expected["dtype"] == "paddle.float32", f"Dtype mismatch for {name}")
        require(bool(paddle.isfinite(tensor).all().item()), f"Non-finite checkpoint tensor: {name}")
    from tests.cinn.checkpoint_utils import strict_set_state_dict

    strict_set_state_dict(model, state)
    require(
        model.state_dict()["model.embed_tokens.weight"].data_ptr() == model.state_dict()["lm_head.weight"].data_ptr(),
        "Word embeddings and lm_head must stay tied",
    )
    return config, model


def build_net(paddle, model, training):
    class Net(paddle.nn.Layer):
        def __init__(self, language_model, is_training):
            super().__init__()
            self.language_model = language_model
            self.is_training = is_training

        def forward(self, ids, mask, labels):
            if self.is_training:
                loss, logits = self.language_model(
                    input_ids=ids, attention_mask=mask, labels=labels, use_cache=False, return_dict=False
                )
                return loss, logits
            return self.language_model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=False)[0]

    return Net(model, training)


def shift_labels(np, ids):
    """Explicit next-token labels: label[t] = ids[t+1]; final position ignored."""
    labels = np.full_like(ids, -100)
    labels[:, :-1] = ids[:, 1:]
    return labels


def train_batch(np, train_ids, step, batch_size, seq_len):
    span = train_ids.size - seq_len
    require(span > 0, "Training token stream is shorter than one sequence")
    starts = [((step - 1) * batch_size + index) * seq_len for index in range(batch_size)]
    wrapped = [start >= span for start in starts]
    starts = [start % span for start in starts]
    ids = np.stack([train_ids[start : start + seq_len] for start in starts]).astype("int64")
    return ids, any(wrapped)


def synchronize(paddle):
    if paddle.device.is_compiled_with_cuda() and str(paddle.get_device()).startswith("gpu"):
        paddle.device.synchronize()


def memory_stats(paddle):
    if not paddle.device.is_compiled_with_cuda() or not str(paddle.get_device()).startswith("gpu"):
        return {}
    return {
        "peak_allocated_mb": paddle.device.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mb": paddle.device.cuda.max_memory_reserved() / 2**20,
    }


def reset_memory(paddle):
    if paddle.device.is_compiled_with_cuda() and str(paddle.get_device()).startswith("gpu"):
        paddle.device.cuda.reset_max_memory_allocated()
        paddle.device.cuda.reset_max_memory_reserved()


def tensor_sha256(tensor):
    return sha256_bytes(tensor.numpy().tobytes())


def compile_evidence(net, mode):
    if mode == "dynamic":
        return {
            "scope": "eager",
            "entry": "paddle.jit.to_static not called",
            "sot_subgraph_marker": None,
        }
    forward = net.forward
    try:
        cache = getattr(forward, "program_cache", None)
    except RuntimeError:
        cache = None
    return {
        "scope": "top-level model tensor entry; SOT graph breaks allowed",
        "entry": "paddle.jit.to_static(wrapper, full_graph=False, backend='CINN')",
        "sot_subgraph_marker": "Compiling subgraph with CINN backend",
        "forward_type": type(forward).__name__,
        "program_cache_entries": None if cache is None else len(cache),
        "env": {key: os.environ.get(key) for key in ["FLAGS_use_cinn", "ENABLE_CINN_IN_DY2ST"]},
    }


def run_training(paddle, np, args, model, net, config):
    train_ids = np.load(args.data_dir / "train_ids.npy")
    require(train_ids.size >= args.steps * args.batch_size * args.seq_len, "Insufficient tokens without cycling")

    optimizer = paddle.optimizer.AdamW(
        learning_rate=args.learning_rate, weight_decay=args.weight_decay, parameters=model.parameters()
    )
    parameters = dict(model.named_parameters())
    for name in SELECTED_PARAMETERS:
        require(name in parameters, f"Unknown selected parameter: {name}")
    initial = {
        name: {"norm": float(paddle.norm(parameters[name]).item()), "sha256": tensor_sha256(parameters[name])}
        for name in SELECTED_PARAMETERS
    }
    gradient_rows, gradient_samples = {}, {}
    cold_start_ms = None
    times, timed_steps = [], []
    losses, wraps = [], 0
    instrumented_step = 1

    reset_memory(paddle)
    for step in range(1, args.steps + 1):
        ids_np, wrapped = train_batch(np, train_ids, step, args.batch_size, args.seq_len)
        wraps += int(wrapped)
        labels_np = shift_labels(np, ids_np)
        ids = paddle.to_tensor(ids_np)
        labels = paddle.to_tensor(labels_np)
        masks = paddle.ones(ids.shape, dtype="int64")
        synchronize(paddle)
        started = time.perf_counter()
        loss, logits = net(ids, masks, labels)
        loss.backward()
        if step == instrumented_step:
            for name, parameter in model.named_parameters():
                require(parameter.grad is not None, f"Missing gradient: {name}")
                gradient = parameter.grad.numpy()
                require(np.isfinite(gradient).all(), f"Non-finite gradient: {name}")
                flat = gradient.reshape(-1)
                gradient_rows[name] = {
                    "nonzero": int(np.count_nonzero(flat)),
                    "max_abs": float(np.abs(flat).max()),
                }
                gradient_samples[name] = flat[np.linspace(0, flat.size - 1, min(1024, flat.size), dtype=int)].copy()
            np.savez(args.output / "gradient_samples.npz", **gradient_samples)
            write_json(args.output / "gradient_audit.json", gradient_rows)
        optimizer.step()
        optimizer.clear_grad(set_to_zero=False)
        synchronize(paddle)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if step == 1:
            cold_start_ms = elapsed_ms
        loss_value = float(loss.item())
        require(np.isfinite(loss_value), f"Non-finite loss at step {step}")
        losses.append(loss_value)
        warmup = step <= args.warmup
        if not warmup and len(times) < 100:
            times.append(elapsed_ms)
            timed_steps.append(step)
        with (args.output / "steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": loss_value,
                        "ms": elapsed_ms,
                        "warmup": warmup,
                        "gradient_diagnostic": step == instrumented_step,
                        "input_sha256": sha256_bytes(ids_np.tobytes()),
                        "labels_sha256": sha256_bytes(labels_np.tobytes()),
                        "wrapped": wrapped,
                    }
                )
                + "\n"
            )
        print(f"GRANITE_LOSS step={step} loss={loss_value:.17g} ms={elapsed_ms:.3f}", flush=True)
        if step == 1 or step % 100 == 0:
            print(f"TRAIN_PROGRESS step={step} loss={loss_value:.6f} ms={elapsed_ms:.4f}", flush=True)
    require(bool(times), "No timed training steps after warmup")

    final = {
        name: {"norm": float(paddle.norm(parameters[name]).item()), "sha256": tensor_sha256(parameters[name])}
        for name in SELECTED_PARAMETERS
    }
    updated = {name: bool(initial[name]["sha256"] != final[name]["sha256"]) for name in initial}
    require(all(updated.values()), "Some selected parameters were not updated")
    require(any(row["nonzero"] > 0 for row in gradient_rows.values()), "All gradients are zero")
    paddle.save(model.state_dict(), str(args.output / "final_state.pdparams"))
    evidence = compile_evidence(net, args.mode)
    result = {
        "status": "completed",
        "mode": args.mode,
        "task": "train",
        "steps": args.steps,
        "warmup": args.warmup,
        "timed_steps": timed_steps,
        "cold_start_ms": cold_start_ms,
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "tokens_per_second": args.batch_size * args.seq_len / (statistics.median(times) / 1000),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "first20_losses": losses[:20],
        "last100_mean": float(sum(losses[-100:]) / len(losses[-100:])),
        "loss_reduction": float(1 - sum(losses[-100:]) / len(losses[-100:]) / (sum(losses[:100]) / len(losses[:100]))),
        "finite_losses": True,
        "wrap_count": wraps,
        "gradient_audit": gradient_rows,
        "updated_parameters": updated,
        "initial_selected": initial,
        "final_selected": final,
        "compile_evidence": evidence,
        "memory": memory_stats(paddle),
    }
    write_json(args.output / "result.json", result)
    print("GRANITE_TRAIN_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)


def run_inference(paddle, np, args, model, net):
    ids_np = np.load(args.data_dir / "infer_ids.npy").astype("int64")
    require(ids_np.shape == (2, args.seq_len), "Inference batch shape mismatch")
    masks_np = np.ones_like(ids_np)
    input_sha = sha256_bytes(ids_np.tobytes())
    labels = paddle.to_tensor(np.load(args.data_dir / "infer_labels.npy").astype("int64"))
    ids = paddle.to_tensor(ids_np)
    masks = paddle.to_tensor(masks_np)
    net.eval()
    reset_memory(paddle)
    times = []
    cold_start_ms = None
    prediction = None
    with paddle.no_grad():
        for index in range(args.infer_warmup + args.iterations):
            synchronize(paddle)
            started = time.perf_counter()
            prediction = net(ids, masks, labels)
            synchronize(paddle)
            elapsed_ms = (time.perf_counter() - started) * 1000
            if index == 0:
                cold_start_ms = elapsed_ms
            if index >= args.infer_warmup:
                times.append(elapsed_ms)
    logits = prediction.numpy()
    require(logits.dtype == np.float32 and np.isfinite(logits).all(), "Invalid inference logits")
    np.save(args.output / "logits.npy", logits)
    np.save(args.output / "argmax.npy", logits.argmax(-1))
    evidence = compile_evidence(net, args.mode)
    result = {
        "status": "completed",
        "mode": args.mode,
        "task": "infer",
        "iterations": args.iterations,
        "infer_warmup": args.infer_warmup,
        "timed_iterations": list(range(args.infer_warmup, args.infer_warmup + args.iterations)),
        "cold_start_ms": cold_start_ms,
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "tokens_per_second": args.batch_size * args.seq_len / (statistics.median(times) / 1000),
        "times_ms": times,
        "input_sha256": input_sha,
        "logits_shape": list(logits.shape),
        "logits_max_abs": float(np.abs(logits).max()),
        "compile_evidence": evidence,
        "memory": memory_stats(paddle),
    }
    write_json(args.output / "result.json", result)
    print("GRANITE_INFER_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)


def runtime_flags(paddle):
    flags = paddle.get_flags(["FLAGS_enable_fuse_parallel_matmul_pass", "FLAGS_use_cinn", "FLAGS_prim_enable_dynamic"])
    from paddle.base import core

    flags["FLAGS_prim_all"] = bool(core._is_fwd_prim_enabled() and core._is_bwd_prim_enabled())
    return {key: value for key, value in flags.items()}


def main(argv=None):
    args = parse_args(argv)
    configure_mode(args.mode)
    args.checkpoint_dir = Path(args.checkpoint_dir).resolve()
    args.data_dir = Path(args.data_dir).resolve()
    args.output = Path(args.output).resolve()
    assets = verify_assets(args.checkpoint_dir, args.data_dir)

    import numpy as np
    import paddle

    import paddleformers

    require(Path(paddleformers.__file__).resolve().is_relative_to(REPO), "PaddleFormers must come from this checkout")
    require(not args.output.exists(), f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)
    paddle.set_device(args.device)
    paddle.set_default_dtype("float32")
    if str(args.device).startswith("gpu"):
        require(bool(paddle.device.is_compiled_with_cuda()), "Paddle is not compiled with CUDA")
        require(paddle.device.cuda.device_count() > 0, "No visible GPU")
    require(paddle.distributed.get_world_size() == 1, "Single-GPU execution only")

    config, model = build_model(paddle, args.checkpoint_dir)
    require(all(str(parameter.dtype) == "paddle.float32" for parameter in model.parameters()), "Expected FP32")
    install_single_gpu_loss_shim(paddle, config)
    patch_config_get(paddle, model)

    from paddleformers.transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint_dir))
    dataset_info = read_json(args.data_dir / "dataset_info.json")
    probe_ids = tokenizer(dataset_info["tokenizer_probe"]["text"], add_special_tokens=False)["input_ids"]
    require(
        sha256_bytes(np.asarray(probe_ids, dtype="int64").tobytes()) == dataset_info["tokenizer_probe_sha256"],
        "AutoTokenizer output differs from the frozen tokenizer probe",
    )

    paddle.seed(args.seed)
    net = build_net(paddle, model, args.task == "train")
    net.train() if args.task == "train" else net.eval()
    if args.mode == "cinn":
        net = paddle.jit.to_static(net, full_graph=False, backend="CINN")

    entry = Path(__file__).parent
    metadata = {
        "mode": args.mode,
        "task": args.task,
        "seed": args.seed,
        "steps": args.steps,
        "warmup": args.warmup,
        "infer_warmup": args.infer_warmup,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "sequence_length": args.seq_len,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "optimizer": "AdamW",
        "precision": "FP32; TF32 disabled; no AMP",
        "attention": "eager (config._attn_implementation untouched, no cache)",
        "label_policy": "explicit next-token shift: label[t]=input_ids[t+1], final position -100",
        "batch_policy": f"row r of step s = train_ids[((s-1)*{args.batch_size}+r)*{args.seq_len}:...]; shuffle=False",
        "initialization": "official ibm-granite/granite-4.0-350m-base weights, FP32 Paddle checkpoint, shared by both modes",
        "compile_scope": "top-level wrapper around GraniteMoeHybridForCausalLM forward + CriterionLayer",
        "sot_policy": "full_graph=False; graph breaks reported by Paddle; no layer freezing",
        "config_get_policy": "Paddle config.get bound as @not_to_static for Python metadata only",
        "loss_shim": (
            "tests-only monkeypatch: tensor_parallel_utils.parallel_matmul replaced by an equivalent "
            "single-GPU matmul(+bias) to remove an untraceable fleet probe; tensor math unchanged"
        ),
        "checkpoint_dir": str(args.checkpoint_dir),
        "data_dir": str(args.data_dir),
        "parameters": int(sum(int(parameter.numel()) for parameter in model.parameters())),
        "tied_word_embeddings": True,
        "config": read_json(args.checkpoint_dir / "config.json"),
        "paddle": paddle.__version__,
        "paddle_commit": paddle.version.commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cuda": paddle.version.cuda(),
        "cudnn": paddle.version.cudnn(),
        "gpu": paddle.device.cuda.get_device_name() if args.device.startswith("gpu") else "cpu",
        "flags": runtime_flags(paddle),
        "source_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "source_diff_sha256": sha256_bytes(subprocess.check_output(["git", "-C", str(REPO), "diff", "HEAD"])),
        "script_sha256": {p.name: sha256_file(p) for p in sorted(entry.glob("*.py"))},
        "shell_sha256": {p.name: sha256_file(p) for p in sorted(entry.glob("*.sh"))},
        "acceptance_sha256": sha256_file(entry / "acceptance.json"),
        "model_source_sha256": {
            f"{name}/{p.name}": sha256_file(p)
            for name in ["granitemoehybrid"]
            for p in sorted((REPO / "paddleformers" / "transformers" / name).glob("*.py"))
        },
        **assets,
    }
    write_json(args.output / "run.json", metadata)
    print("GRANITE_RUN_METADATA " + json.dumps({k: v for k, v in metadata.items() if k != "config"}), flush=True)

    if args.task == "train":
        run_training(paddle, np, args, model, net, config)
    else:
        run_inference(paddle, np, args, model, net)


if __name__ == "__main__":
    main()
