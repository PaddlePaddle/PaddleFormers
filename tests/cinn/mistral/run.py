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

"""Paired Mistral dynamic/CINN forward and training with a shared initial checkpoint."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def worker(args):
    import paddle

    from paddleformers.transformers import MistralConfig, MistralForCausalLM

    paddle.set_device("cpu")
    paddle.seed(23)
    if args.profile == "depth2":
        # Mistral-7B-Instruct-v0.3 dimensions; only depth is reduced (32 -> 2).
        config = MistralConfig(
            vocab_size=32768,
            hidden_size=4096,
            intermediate_size=14336,
            num_hidden_layers=2,
            num_attention_heads=32,
            num_key_value_heads=8,
            max_position_embeddings=32768,
            rope_theta=1000000.0,
            rms_norm_eps=1e-5,
            sliding_window=None,
            fuse_rms_norm=False,
            use_cache=False,
            _attn_implementation="eager",
        )
    else:
        config = MistralConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            sliding_window=4,
            use_sliding_window=True,
            fuse_rms_norm=False,
            use_cache=False,
            _attn_implementation="eager",
        )
    checkpoint = args.output / "checkpoint"
    source = checkpoint if checkpoint.exists() else args.checkpoint_dir
    if source:
        expected = config.to_dict()
        config = MistralConfig.from_pretrained(str(source))
        actual = config.to_dict()
        for key in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
            "rms_norm_eps",
            "rope_theta",
            "sliding_window",
            "layer_types",
            "fuse_rms_norm",
            "use_cache",
            "tie_word_embeddings",
            "attention_dropout",
        ):
            if actual.get(key) != expected.get(key):
                raise ValueError(f"Checkpoint configuration differs from {args.profile}: {key}")
        config._attn_implementation = "eager"
    model = MistralForCausalLM(config)
    if source:
        state = paddle.load(str(source / "initial.pdparams"), return_numpy=True)
        expected = model.state_dict()
        if set(state) != set(expected):
            raise ValueError("Checkpoint parameter names differ")
        for name, tensor in expected.items():
            if state[name].shape != tuple(tensor.shape) or state[name].dtype != np.float32:
                raise ValueError(f"Checkpoint shape or dtype differs: {name}")
            if not np.isfinite(state[name]).all():
                raise ValueError(f"Non-finite checkpoint parameter: {name}")
        model.set_state_dict(state)
        del state, expected
    if not checkpoint.exists():
        checkpoint.mkdir()
        config.save_pretrained(str(checkpoint))
        paddle.save(model.state_dict(), str(checkpoint / "initial.pdparams"))
    identity = {
        "initial_checkpoint_sha256": sha256(checkpoint / "initial.pdparams"),
        "config_sha256": sha256(checkpoint / "config.json"),
        "input_sha256": sha256(args.output / "input_ids.npy"),
        "entry_sha256": sha256(Path(__file__)),
        "model_sha256": sha256(Path(__file__).resolve().parents[3] / "paddleformers/transformers/mistral/modeling.py"),
    }
    paddle.set_device("gpu:0")
    model.to("gpu:0")
    # Initialize a real single-rank HCG before tracing the shared LM head.
    paddle.distributed.fleet.init(is_collective=True)
    raw_model = model

    # Config flags are Python constants, not tensor operations to translate.
    # Keep this adaptation local to the benchmark, as in the OLMo2 entry.
    @paddle.jit.not_to_static
    def config_get(self, key, default=None):
        return MistralConfig.get(self, key, default)

    config.get = types.MethodType(config_get, config)
    if args.backend == "cinn":
        model = paddle.jit.to_static(model, backend="CINN")
    destination = args.output / args.backend
    ids = paddle.to_tensor(np.load(args.output / "input_ids.npy"), dtype="int64")
    losses = []
    train_seconds = []
    infer_seconds = []
    if args.task in ("infer", "all"):
        model.eval()
        with paddle.no_grad():
            for _ in range(args.infer_warmup):
                output = model(input_ids=ids, use_cache=False, return_dict=False)[0]
            for _ in range(args.iterations):
                paddle.device.synchronize()
                start = time.perf_counter()
                output = model(input_ids=ids, use_cache=False, return_dict=False)[0]
                paddle.device.synchronize()
                infer_seconds.append(time.perf_counter() - start)
        if not np.isfinite(output.numpy()).all():
            raise ValueError("Non-finite inference logits")
        np.savez_compressed(destination / "logits.npz", logits=output.numpy())
    if args.task in ("train", "all"):
        model.train()
        optimizer = paddle.optimizer.SGD(learning_rate=1e-3, parameters=model.parameters())
        with (destination / "loss.jsonl").open("w") as handle:
            for index in range(args.steps):
                paddle.device.synchronize()
                start = time.perf_counter()
                loss = model(input_ids=ids, labels=ids, use_cache=False, return_dict=False)[0]
                loss.backward()
                optimizer.step()
                paddle.device.synchronize()
                elapsed = time.perf_counter() - start
                train_seconds.append(elapsed)
                if index == 0:
                    gradients = {
                        name: p.grad.numpy().copy() for name, p in raw_model.named_parameters() if p.grad is not None
                    }
                    if not gradients or not all(np.isfinite(value).all() for value in gradients.values()):
                        raise ValueError("Missing or non-finite gradients")
                    np.savez_compressed(destination / "gradients.npz", **gradients)
                optimizer.clear_grad()
                value = float(loss)
                if not np.isfinite(value):
                    raise ValueError("Non-finite loss")
                losses.append(value)
                handle.write(json.dumps({"step": index + 1, "loss": value, "seconds": elapsed}) + "\n")
                handle.flush()
        paddle.save(raw_model.state_dict(), str(destination / "trained.pdparams"))
    trained_times = train_seconds[args.warmup :]
    scope = (
        "Mistral-7B-Instruct-v0.3 width with 32 -> 2 layers, random initialization, synthetic tokens"
        if args.profile == "depth2"
        else "Randomly initialized two-layer tiny Mistral, synthetic tokens; smoke test only"
    )
    (destination / "result.json").write_text(
        json.dumps(
            {
                "backend": args.backend,
                "steps": len(losses),
                "task": args.task,
                "losses": losses,
                "scope": scope,
                "profile": args.profile,
                "layers": config.num_hidden_layers,
                "hidden_size": config.hidden_size,
                "vocab_size": config.vocab_size,
                "parameters": sum(int(parameter.numel()) for parameter in raw_model.parameters()),
                "batch_size": int(ids.shape[0]),
                "sequence_length": int(ids.shape[1]),
                "warmup": args.warmup,
                "infer_warmup": args.infer_warmup,
                "iterations": args.iterations,
                "training_samples_per_second": len(trained_times) * int(ids.shape[0]) / sum(trained_times)
                if trained_times
                else None,
                "inference_ms": statistics.mean(infer_seconds) * 1000 if infer_seconds else None,
                "inference_seconds": infer_seconds,
                "identity": identity,
                "seed": 23,
                "dtype": "float32",
                "paddle_version": paddle.__version__,
                "paddle_commit": paddle.version.commit,
                "cuda_version": paddle.version.cuda(),
                "cudnn_version": paddle.version.cudnn(),
                "gpu": paddle.device.cuda.get_device_name(),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--profile", choices=("tiny", "depth2"), default="tiny")
    parser.add_argument("--warmup", type=int, default=5, help="Training steps excluded from timing")
    parser.add_argument("--infer-warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--mode", choices=("both", "dynamic", "cinn"), default="both")
    parser.add_argument("--task", choices=("train", "infer", "all"), default="all")
    parser.add_argument("--checkpoint-dir", type=Path, help="Downloaded reduced config.json and initial.pdparams")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--backend", choices=("dynamic", "cinn"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.steps < 1 or args.warmup < 0 or args.infer_warmup < 1 or args.iterations < 1:
        parser.error("steps/iterations/infer-warmup must be positive; warmup must be nonnegative")
    if args.checkpoint_dir:
        args.checkpoint_dir = args.checkpoint_dir.resolve()
    if args.compare_only:
        if not compare(args.output)["passed"]:
            raise SystemExit("Reduced Mistral comparison failed")
        return
    if args.backend:
        worker(args)
        return
    backends = ("dynamic", "cinn") if args.mode == "both" else (args.mode,)
    if (args.mode == "both" and args.output.exists()) or any((args.output / name).exists() for name in backends):
        parser.error("Choose a new output directory; existing evidence is never overwritten")
    shape = (1, 128) if args.profile == "depth2" else (2, 8)
    values = np.arange(1, int(np.prod(shape)) + 1, dtype="int64").reshape(shape)
    if args.output.exists():
        if not np.array_equal(np.load(args.output / "input_ids.npy", allow_pickle=False), values):
            parser.error("Existing saved input differs")
    else:
        args.output.mkdir(parents=True)
        np.save(args.output / "input_ids.npy", values)
    for backend in backends:
        destination = args.output / backend
        destination.mkdir()
        env = dict(
            os.environ,
            NVIDIA_TF32_OVERRIDE="0",
            FLAGS_allocator_strategy="auto_growth",
            FLAGS_allow_tf32_cublas="0",
            FLAGS_allow_tf32_cudnn="0",
        )
        env.pop("FLAGS_use_cinn", None)
        env.pop("FLAGS_prim_all", None)
        with (destination / "run.log").open("w") as log:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--backend", backend],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        if process.returncode:
            raise SystemExit(f"{backend} failed; inspect {destination / 'run.log'}")
    if args.mode == "both" and not compare(args.output)["passed"]:
        raise SystemExit("Reduced Mistral comparison failed")


def compare(output):
    reports = {name: json.loads((output / name / "result.json").read_text()) for name in ("dynamic", "cinn")}
    fields = (
        "steps",
        "profile",
        "layers",
        "hidden_size",
        "vocab_size",
        "parameters",
        "seed",
        "dtype",
        "batch_size",
        "sequence_length",
        "warmup",
        "infer_warmup",
        "iterations",
        "paddle_version",
        "paddle_commit",
        "cuda_version",
        "cudnn_version",
        "gpu",
        "identity",
    )
    if any(reports["dynamic"][key] != reports["cinn"][key] for key in fields):
        raise ValueError("Paired run metadata differs")
    task = reports["dynamic"].get("task", "all")
    if task != reports["cinn"].get("task", "all"):
        raise ValueError("Paired tasks differ")
    artifacts = []
    if task in ("infer", "all"):
        artifacts.append("logits")
    if task in ("train", "all"):
        artifacts.append("gradients")
    comparisons = {}
    errors = {}
    for name in artifacts:
        with np.load(output / f"dynamic/{name}.npz") as left, np.load(output / f"cinn/{name}.npz") as right:
            same_keys = bool(left.files) and set(left.files) == set(right.files)
            comparisons[name] = same_keys
            maximum = 0.0
            total = 0.0
            count = 0
            if same_keys:
                for key in left.files:
                    a, b = left[key], right[key]
                    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                        comparisons[name] = False
                        continue
                    diff = np.abs(a.astype("float64") - b.astype("float64"))
                    maximum = max(maximum, float(diff.max()))
                    total += float(diff.sum())
                    count += int(diff.size)
                    comparisons[name] = comparisons[name] and bool(np.allclose(a, b, rtol=1e-4, atol=1e-5))
            errors[name] = {"max_abs_diff": maximum, "mean_abs_diff": total / count if count else None}
    left_losses = np.asarray(reports["dynamic"]["losses"], dtype="float64")
    right_losses = np.asarray(reports["cinn"]["losses"], dtype="float64")
    comparisons["losses"] = (
        left_losses.shape == right_losses.shape
        and left_losses.size == reports["dynamic"]["steps"]
        and (task == "infer" or left_losses.size > 0)
        and bool(np.isfinite(left_losses).all() and np.isfinite(right_losses).all())
        and bool(np.allclose(left_losses, right_losses, rtol=1e-4, atol=1e-5))
    )
    if left_losses.shape == right_losses.shape and left_losses.size:
        diff = np.abs(left_losses - right_losses)
        errors["losses"] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}
    comparisons["cinn_compilation_observed"] = "Compiling subgraph with CINN backend" in (
        output / "cinn/run.log"
    ).read_text(errors="replace")
    dynamic_log = (output / "dynamic/run.log").read_text(errors="replace")
    comparisons["dynamic_not_compiled"] = "Compiling subgraph with CINN backend" not in dynamic_log
    result = {
        "passed": all(comparisons.values()),
        "checks": comparisons,
        "errors": errors,
        "scope": reports["dynamic"]["scope"],
        "rtol": 1e-4,
        "atol": 1e-5,
        "identity": reports["dynamic"]["identity"],
        "performance": {
            name: {key: reports[name][key] for key in ("inference_ms", "training_samples_per_second")}
            for name in reports
        },
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
