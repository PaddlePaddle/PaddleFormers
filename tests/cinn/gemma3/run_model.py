#!/usr/bin/env python3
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
"""Checkpoint-backed Gemma3 multimodal dynamic/CINN runner."""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

CINN_SCOPE = "Gemma3MultimodalGraph(full_graph=True)"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the Gemma3 multimodal dynamic/CINN benchmark.")
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--task", choices=("train", "infer"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps < 1 or not 0 <= args.warmup_steps < args.steps:
        parser.error("steps must be positive and warmup-steps must be in [0, steps)")
    if args.task == "train" and args.learning_rate <= 0:
        parser.error("training requires a positive learning rate")
    if args.trial < 1:
        parser.error("trial must be positive")
    return args


def configure_backend(mode):
    """Set CINN flags before importing Paddle or PaddleFormers."""
    use_cinn = mode == "cinn"
    os.environ["FLAGS_prim_enable_dynamic"] = "true" if use_cinn else "false"
    os.environ["FLAGS_prim_all"] = "true" if use_cinn else "false"
    os.environ["FLAGS_use_cinn"] = "true" if use_cinn else "false"
    return use_cinn


def import_runtime():
    """Import GPU dependencies only after CLI parsing and backend setup."""
    repo = str(Path(__file__).resolve().parents[3])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import numpy as np
    import paddle

    from paddleformers.transformers import Gemma3ForConditionalGeneration

    return np, paddle, Gemma3ForConditionalGeneration


def git_commit(repo: Path):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def synchronize(paddle):
    paddle.device.synchronize()


def batch_files(directory: Path):
    files = sorted(directory.resolve().glob("batch-*.npz"))
    if not files:
        raise RuntimeError(f"no preprocessed batches in {directory}")
    return files


def load_batch(path: Path, include_labels: bool, np, paddle):
    names = ("input_ids", "pixel_values", "attention_mask", "position_ids", "token_type_ids")
    if include_labels:
        names += ("labels",)
    with np.load(path) as data:
        return tuple(paddle.to_tensor(data[name]) for name in names)


def make_graph_classes(paddle):
    class Gemma3TrainGraph(paddle.nn.Layer):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, pixel_values, attention_mask, position_ids, token_type_ids, labels):
            outputs = self.model.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                token_type_ids=token_type_ids,
                labels=labels,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=False,
            )
            logits = paddle.matmul(outputs[0], self.model.lm_head.weight, transpose_y=True)
            logits = logits.astype("float32").reshape([-1, self.model.config.text_config.vocab_size])
            labels = labels.reshape([-1])
            per_token_loss = paddle.nn.functional.cross_entropy(logits, labels, reduction="none", ignore_index=-100)
            valid_mask = (labels != -100).astype(per_token_loss.dtype)
            return (per_token_loss * valid_mask).sum() / paddle.clip(valid_mask.sum(), min=1.0)

    class Gemma3InferGraph(paddle.nn.Layer):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, pixel_values, attention_mask, position_ids, token_type_ids):
            outputs = self.model.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                token_type_ids=token_type_ids,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=False,
            )
            return paddle.matmul(outputs[0], self.model.lm_head.weight, transpose_y=True)

    return Gemma3TrainGraph, Gemma3InferGraph


def model_and_graph(args, np, paddle, model_class, use_cinn):
    paddle.set_device(args.device)
    paddle.seed(args.seed)
    np.random.seed(args.seed)
    model = model_class.from_pretrained(str(args.checkpoint.resolve()), dtype="bfloat16")
    train_graph_class, infer_graph_class = make_graph_classes(paddle)
    graph = train_graph_class(model) if args.task == "train" else infer_graph_class(model)
    if use_cinn:
        graph = paddle.jit.to_static(graph, full_graph=True)
    return model, graph


def environment(repo: Path, paddle):
    return {
        "python": platform.python_version(),
        "paddle": paddle.__version__,
        "paddle_commit": paddle.version.commit,
        "cuda": paddle.version.cuda(),
        "cudnn": paddle.version.cudnn(),
        "device": paddle.device.get_device(),
        "paddleformers_commit": git_commit(repo),
    }


def run_train(args, model, graph, files, output, repo, np, paddle, use_cinn):
    model.train()
    optimizer = paddle.optimizer.AdamW(
        learning_rate=args.learning_rate,
        parameters=graph.parameters(),
        weight_decay=0.0,
        multi_precision=True,
    )
    records = []
    for step in range(args.steps):
        batch = load_batch(files[step % len(files)], include_labels=True, np=np, paddle=paddle)
        synchronize(paddle)
        start = time.perf_counter()
        loss = graph(*batch)
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        synchronize(paddle)
        elapsed = time.perf_counter() - start
        loss_value = float(loss.astype("float32"))
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"non-finite loss at step {step}: {loss_value}")
        record = {"step": step, "loss": loss_value, "step_time_s": elapsed}
        records.append(record)
        print("STEP_LOSS " + json.dumps(record, sort_keys=True), flush=True)

    steady = records[args.warmup_steps :]
    summary = {
        "mode": args.mode,
        "task": "train",
        "trial": args.trial,
        "checkpoint": str(args.checkpoint.resolve()),
        "batches": str(args.batches.resolve()),
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW(multi_precision=True)",
        "checkpoint_dtype": "bfloat16",
        "compute_dtype": "bfloat16",
        "loss_dtype": "float32",
        "batch_size": 1,
        "sequence_length": 512,
        "cinn_scope": CINN_SCOPE if use_cinn else "none",
        "static_subgraph_count": 1 if use_cinn else 0,
        "first_step_includes_lazy_trace_and_compile": use_cinn,
        "first_step_time_s": records[0]["step_time_s"],
        "measured_step_start_inclusive": args.warmup_steps,
        "measured_step_end_inclusive": args.steps - 1,
        "mean_steady_step_time_s": sum(item["step_time_s"] for item in steady) / len(steady),
        "losses": [item["loss"] for item in records],
        "records": records,
        "environment": environment(repo, paddle),
    }
    (output / "loss.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in records), encoding="utf-8"
    )
    (output / "train.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_infer(args, model, graph, files, output, repo, np, paddle, use_cinn):
    model.eval()
    records = []
    with paddle.no_grad():
        for step in range(args.steps):
            batch = load_batch(files[step % len(files)], include_labels=False, np=np, paddle=paddle)
            synchronize(paddle)
            start = time.perf_counter()
            logits = graph(*batch)
            synchronize(paddle)
            elapsed = time.perf_counter() - start
            prefix = logits[:, -1, :128].astype("float32")
            checksum = float(prefix.sum())
            abs_checksum = float(prefix.abs().sum())
            if not math.isfinite(checksum) or not math.isfinite(abs_checksum):
                raise FloatingPointError(f"non-finite logits checksum at step {step}")
            records.append(
                {
                    "step": step,
                    "latency_ms": elapsed * 1000.0,
                    "logits_checksum": checksum,
                    "logits_abs_checksum": abs_checksum,
                }
            )
            print("INFER_STEP " + json.dumps(records[-1], sort_keys=True), flush=True)

    steady = records[args.warmup_steps :]
    latencies = [item["latency_ms"] for item in steady]
    summary = {
        "mode": args.mode,
        "task": "infer",
        "trial": args.trial,
        "checkpoint": str(args.checkpoint.resolve()),
        "batches": str(args.batches.resolve()),
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "batch_size": 1,
        "sequence_length": 512,
        "checkpoint_dtype": "bfloat16",
        "scope": "multimodal teacher-forced forward logits; excludes preprocessing and host-to-device transfer",
        "cinn_scope": CINN_SCOPE if use_cinn else "none",
        "static_subgraph_count": 1 if use_cinn else 0,
        "first_step_latency_ms": records[0]["latency_ms"],
        "first_step_includes_lazy_trace_and_compile": use_cinn,
        "measured_step_start_inclusive": args.warmup_steps,
        "measured_step_end_inclusive": args.steps - 1,
        "mean_steady_latency_ms": sum(latencies) / len(latencies),
        "median_steady_latency_ms": float(np.median(latencies)),
        "records": records,
        "environment": environment(repo, paddle),
    }
    (output / "inference.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    use_cinn = configure_backend(args.mode)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    args.checkpoint = args.checkpoint.resolve()
    args.batches = args.batches.resolve()
    np, paddle, model_class = import_runtime()
    repo = Path(__file__).resolve().parents[3]
    model, graph = model_and_graph(args, np, paddle, model_class, use_cinn)
    files = batch_files(args.batches)
    if args.task == "train":
        run_train(args, model, graph, files, output, repo, np, paddle, use_cinn)
    else:
        run_infer(args, model, graph, files, output, repo, np, paddle, use_cinn)


if __name__ == "__main__":
    main()
