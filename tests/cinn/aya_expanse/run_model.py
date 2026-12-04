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

"""Strict Aya Expanse FP32 dynamic/CINN entry used by the model test PR."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def load_model(checkpoint, training):
    import paddle
    from safetensors import safe_open

    from paddleformers.transformers.cohere.configuration import CohereConfig
    from paddleformers.transformers.cohere.modeling import CohereForCausalLM

    config = CohereConfig.from_pretrained(str(checkpoint))
    config._attn_implementation = "eager"
    config.use_cache = False
    for name in ("attention_dropout", "residual_dropout"):
        if hasattr(config, name):
            setattr(config, name, 0.0)
    config.use_fused_head_and_loss_fn = False
    config.use_filtered_label_loss = False
    model = CohereForCausalLM(config)
    expected = model.state_dict()
    transposed = tuple(
        f"{name}.weight" for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    )
    loaded = {}
    with safe_open(str(checkpoint / "model.safetensors"), framework="numpy") as source:
        for name in source.keys():
            values = np.asarray(source.get_tensor(name), dtype=np.float32)
            if name.endswith(transposed):
                values = values.T.copy()
            if name not in expected or list(values.shape) != list(expected[name].shape):
                raise ValueError(f"unexpected checkpoint tensor: {name}")
            loaded[name] = paddle.to_tensor(values)
    if "lm_head.weight" not in loaded and config.tie_word_embeddings:
        loaded["lm_head.weight"] = loaded["model.embed_tokens.weight"]
    if set(loaded) != set(expected):
        raise ValueError(
            f"strict tensor mismatch: missing={set(expected)-set(loaded)}, extra={set(loaded)-set(expected)}"
        )
    model.set_state_dict(loaded)
    if {str(value.dtype) for value in model.parameters()} != {"paddle.float32"}:
        raise ValueError("FP32 parameters are required")
    model.train() if training else model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--task", choices=("train", "infer"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="gpu:0")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    logits_path = args.output.with_suffix(".logits.npz")
    if args.output.exists() or (args.task == "infer" and logits_path.exists()) or not 0 <= args.warmup < args.steps:
        parser.error("new output and 0 <= warmup < steps are required")
    if args.device == "gpu:0" and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("GPU runs require CUDA_VISIBLE_DEVICES=0")
    if args.device == "cpu" and (args.mode == "cinn" or os.environ.get("CUDA_VISIBLE_DEVICES", "") != ""):
        parser.error("CPU runs only support dynamic mode with hidden CUDA")
    for flag in ("FLAGS_use_cinn", "FLAGS_prim_enable_dynamic", "FLAGS_prim_all"):
        os.environ[flag] = "true" if args.mode == "cinn" else "false"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    sys.path.insert(0, str(ROOT))
    import paddle

    from tests.cinn.aya_expanse.common import (
        checked_file,
        load_batches,
        sha256,
        write_json,
    )

    paddle.set_device(args.device)
    paddle.set_default_dtype("float32")
    paddle.seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = args.checkpoint.resolve()
    manifest = json.loads(checked_file(checkpoint / "checkpoint_manifest.json").read_text())
    for name, entry in manifest["files"].items():
        checked_file(checkpoint / name, entry["sha256"])
    model = load_model(checkpoint, args.task == "train")
    batches, _ = load_batches(args.batches, checkpoint)

    class Graph(paddle.nn.Layer):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, input_ids, attention_mask, position_ids, labels=None):
            output = self.wrapped(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                labels=labels,
                use_cache=False,
                return_dict=False,
            )
            return output[0]

    training = args.task == "train"
    graph = Graph(model)
    graph.train() if training else graph.eval()
    if args.mode == "cinn":
        graph = paddle.jit.to_static(graph, full_graph=True)
    optimizer = (
        paddle.optimizer.AdamW(parameters=model.parameters(), learning_rate=args.learning_rate, weight_decay=0.0)
        if training
        else None
    )
    inputs = []
    names = (
        ("input_ids", "attention_mask", "position_ids", "labels")
        if training
        else ("input_ids", "attention_mask", "position_ids")
    )
    for batch in batches:
        inputs.append(tuple(paddle.to_tensor(batch[name]) for name in names))
    records = []
    logit_outputs = {}
    started = time.perf_counter()
    with paddle.enable_grad() if training else paddle.no_grad():
        for step in range(args.steps):
            if args.device == "gpu:0":
                paddle.device.synchronize()
            tick = time.perf_counter()
            result = graph(*inputs[step % len(inputs)])
            if training:
                result.backward()
                optimizer.step()
                optimizer.clear_grad()
                value = float(result)
                if not np.isfinite(value):
                    raise ValueError("nonfinite loss")
            else:
                value = float(paddle.abs(result).max())
                if not bool(paddle.isfinite(result).all()):
                    raise ValueError("nonfinite logits")
            if args.device == "gpu:0":
                paddle.device.synchronize()
            elapsed = time.perf_counter() - tick
            batch_key = f"batch_{step % len(inputs)}"
            if not training and batch_key not in logit_outputs:
                logit_outputs[batch_key] = result.numpy()
            records.append(
                {
                    "step": step,
                    "warmup": step < args.warmup,
                    "batch": step % len(inputs),
                    "seconds": elapsed,
                    "loss": value if training else None,
                    "max_abs_logit": value if not training else None,
                }
            )
            print(json.dumps(records[-1]), flush=True)
    try:
        source_commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=15
        ).strip()
    except (OSError, subprocess.SubprocessError):
        source_commit = None
    if not training:
        logits_path.parent.mkdir(parents=True, exist_ok=True)
        with logits_path.open("xb") as stream:
            try:
                np.savez(stream, **logit_outputs)
            except BaseException:
                logits_path.unlink(missing_ok=True)
                raise
    steady_seconds = [row["seconds"] for row in records[args.warmup :]]
    mean_step_seconds = sum(steady_seconds) / len(steady_seconds)
    try:
        write_json(
            args.output,
            {
                "model": "aya_expanse",
                "task": args.task,
                "mode": args.mode,
                "device": args.device,
                "dtype": "float32",
                "steps": args.steps,
                "warmup": args.warmup,
                "checkpoint_sha256": sha256(checkpoint / "checkpoint_manifest.json"),
                "batch_manifest_sha256": sha256(args.batches / "manifest.json"),
                "source_commit": source_commit,
                "paddle_commit": paddle.version.commit,
                "seed": args.seed,
                "learning_rate": args.learning_rate if training else None,
                "logits_file": logits_path.name if not training else None,
                "logits_sha256": sha256(logits_path) if not training else None,
                "steady_mean_step_s": mean_step_seconds,
                "steady_samples_per_second": 1.0 / mean_step_seconds,
                "environment": {"python": platform.python_version(), "paddle": paddle.__version__},
                "elapsed_s": time.perf_counter() - started,
                "records": records,
            },
        )
    except BaseException:
        if not training:
            logits_path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
