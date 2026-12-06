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

"""Reduced Mistral GPU smoke test with reproducible checkpoints and raw loss logs."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def worker(args):
    import paddle

    from paddleformers.transformers import MistralConfig, MistralForCausalLM

    paddle.set_device("cpu")
    paddle.seed(23)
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
    if args.checkpoint_dir:
        config = MistralConfig.from_pretrained(str(args.checkpoint_dir))
        if (config.num_hidden_layers, config.hidden_size, config.vocab_size) != (2, 16, 64):
            raise ValueError("This reduced fixture requires layers=2, hidden_size=16 and vocab_size=64")
    model = MistralForCausalLM(config)
    if checkpoint.exists():
        model.set_state_dict(paddle.load(str(checkpoint / "initial.pdparams")))
    else:
        if args.checkpoint_dir:
            model.set_state_dict(paddle.load(str(args.checkpoint_dir / "initial.pdparams")))
        checkpoint.mkdir()
        config.save_pretrained(str(checkpoint))
        paddle.save(model.state_dict(), str(checkpoint / "initial.pdparams"))
    paddle.set_device("gpu:0")
    model.to("gpu:0")
    raw_model = model
    if args.backend == "cinn":
        model = paddle.jit.to_static(model, backend="CINN")
    destination = args.output / args.backend
    ids = paddle.to_tensor(np.load(args.output / "input_ids.npy"), dtype="int64")
    losses = []
    if args.task in ("infer", "all"):
        model.eval()
        with paddle.no_grad():
            for _ in range(2):
                output = model(input_ids=ids, use_cache=False, return_dict=False)[0]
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
                if index == 0:
                    gradients = {
                        name: p.grad.numpy().copy() for name, p in raw_model.named_parameters() if p.grad is not None
                    }
                    if not gradients or not all(np.isfinite(value).all() for value in gradients.values()):
                        raise ValueError("Missing or non-finite gradients")
                    np.savez_compressed(destination / "gradients.npz", **gradients)
                optimizer.step()
                optimizer.clear_grad()
                paddle.device.synchronize()
                value = float(loss)
                if not np.isfinite(value):
                    raise ValueError("Non-finite loss")
                losses.append(value)
                handle.write(
                    json.dumps({"step": index + 1, "loss": value, "seconds": time.perf_counter() - start}) + "\n"
                )
                handle.flush()
        paddle.save(raw_model.state_dict(), str(destination / "trained.pdparams"))
    (destination / "result.json").write_text(
        json.dumps(
            {
                "backend": args.backend,
                "steps": len(losses),
                "task": args.task,
                "losses": losses,
                "scope": "Randomly initialized two-layer reduced Mistral; synthetic token IDs; smoke test only",
                "layers": 2,
                "hidden_size": 16,
                "vocab_size": 64,
                "seed": 23,
                "dtype": "float32",
                "paddle_version": paddle.__version__,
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
    parser.add_argument("--mode", choices=("both", "dynamic", "cinn"), default="both")
    parser.add_argument("--task", choices=("train", "infer", "all"), default="all")
    parser.add_argument("--checkpoint-dir", type=Path, help="Downloaded reduced config.json and initial.pdparams")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--backend", choices=("dynamic", "cinn"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.steps < 1:
        parser.error("steps must be positive")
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
    values = np.arange(1, 17, dtype="int64").reshape([2, 8])
    if args.output.exists():
        if not np.array_equal(np.load(args.output / "input_ids.npy", allow_pickle=False), values):
            parser.error("Existing saved input differs")
    else:
        args.output.mkdir(parents=True)
        np.save(args.output / "input_ids.npy", values)
    for backend in backends:
        destination = args.output / backend
        destination.mkdir()
        env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0", FLAGS_allocator_strategy="auto_growth")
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
    fields = ("steps", "layers", "hidden_size", "vocab_size", "seed", "dtype", "paddle_version", "gpu")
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
    for name in artifacts:
        with np.load(output / f"dynamic/{name}.npz") as left, np.load(output / f"cinn/{name}.npz") as right:
            comparisons[name] = set(left.files) == set(right.files) and all(
                np.allclose(left[key], right[key], rtol=1e-4, atol=1e-5) for key in left.files
            )
    comparisons["losses"] = bool(
        np.allclose(reports["dynamic"]["losses"], reports["cinn"]["losses"], rtol=1e-4, atol=1e-5)
    )
    comparisons["cinn_compilation_observed"] = "Compiling subgraph with CINN backend" in (
        output / "cinn/run.log"
    ).read_text(errors="replace")
    result = {"passed": all(comparisons.values()), "checks": comparisons, "scope": reports["dynamic"]["scope"]}
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
