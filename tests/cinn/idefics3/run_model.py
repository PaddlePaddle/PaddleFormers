"""Strict Idefics3 FP32 dynamic/CINN training or multimodal inference entry."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common import checked_file, load_batches, sha256, write_json


def validate_batch(batch, manifest, training, config):
    shape = (manifest["batch_size"], manifest["sequence_length"])
    image_shape = (manifest["batch_size"], config.vision_config.num_channels,
                   config.vision_config.image_size, config.vision_config.image_size)
    required = {"input_ids", "pixel_values", "attention_mask", "position_ids"}
    if training:
        required.add("labels")
    if not required.issubset(batch):
        raise ValueError(f"missing batch keys: {sorted(required - set(batch))}")
    for name in ("input_ids", "attention_mask", "position_ids", "labels"):
        if name in batch and (batch[name].dtype != np.int64 or batch[name].shape != shape):
            raise ValueError(f"unexpected {name} shape or dtype")
    if batch["pixel_values"].dtype != np.float32 or batch["pixel_values"].shape != image_shape:
        raise ValueError("unexpected pixel_values shape or dtype")
    image_tokens = int((batch["input_ids"] == config.image_token_id).sum())
    if image_tokens <= 0:
        raise ValueError("fixed batch does not execute the image path")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--task", choices=("train", "infer"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "eval"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="gpu:0")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--capture-logits", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not 0 <= args.warmup < args.steps:
        parser.error("new output and 0 <= warmup < steps are required")
    if args.task == "train" and args.learning_rate <= 0:
        parser.error("training requires a positive learning rate")
    if args.device == "gpu:0" and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("GPU runs require CUDA_VISIBLE_DEVICES=0")
    if args.device == "cpu" and (args.mode == "cinn" or os.environ.get("CUDA_VISIBLE_DEVICES", "") != ""):
        parser.error("CPU runs only support dynamic mode with hidden CUDA")
    for flag in ("FLAGS_use_cinn", "FLAGS_prim_enable_dynamic", "FLAGS_prim_all"):
        os.environ[flag] = "true" if args.mode == "cinn" else "false"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import paddle
    from modeling import graph_class, load_model

    paddle.set_device(args.device)
    paddle.set_default_dtype("float32")
    paddle.seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = args.checkpoint.resolve()
    training = args.task == "train"
    model, loading = load_model(checkpoint, training)
    split = args.split or ("train" if training else "eval")
    batches, manifest, entries = load_batches(args.batches, checkpoint, split)
    for batch in batches:
        validate_batch(batch, manifest, training, model.config)
    names = ("input_ids", "pixel_values", "attention_mask", "position_ids") + (("labels",) if training else ())
    inputs = [tuple(paddle.to_tensor(batch[name]) for name in names) for batch in batches]
    graph = graph_class()(model)
    if args.mode == "cinn":
        graph = paddle.jit.to_static(graph, full_graph=True)
    if training and args.optimizer == "adamw":
        optimizer = paddle.optimizer.AdamW(
            parameters=model.parameters(),
            learning_rate=args.learning_rate,
            weight_decay=0.0,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
        )
    elif training:
        optimizer = paddle.optimizer.SGD(parameters=model.parameters(), learning_rate=args.learning_rate)
    else:
        optimizer = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    captured = {}
    started = time.perf_counter()
    with paddle.enable_grad() if training else paddle.no_grad():
        for step in range(args.steps):
            batch_index = step % len(inputs)
            if args.device == "gpu:0":
                paddle.device.synchronize()
            tick = time.perf_counter()
            result = graph(*inputs[batch_index])
            if training:
                loss_tensor = result
                loss_tensor.backward()
                optimizer.step()
                if args.device == "gpu:0":
                    paddle.device.synchronize()
                elapsed = time.perf_counter() - tick
                loss_value = float(loss_tensor)
                if not np.isfinite(loss_value):
                    raise ValueError("nonfinite training loss")
                gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                if not gradients or not all(bool(paddle.isfinite(gradient).all()) for gradient in gradients):
                    raise ValueError("nonfinite model gradient")
                if {str(gradient.dtype) for gradient in gradients} != {"paddle.float32"}:
                    raise ValueError("FP32 gradients are required")
                optimizer.clear_grad()
            else:
                logits = result
                if args.device == "gpu:0":
                    paddle.device.synchronize()
                elapsed = time.perf_counter() - tick
                if not bool(paddle.isfinite(logits).all()):
                    raise ValueError("nonfinite logits")
                array = logits.numpy()
                predictions = array.argmax(-1)
                if args.capture_logits and batch_index not in captured:
                    path = args.output.with_name(args.output.stem + f"-batch{batch_index}.npz")
                    np.savez(path, logits=array, predictions=predictions)
                    captured[batch_index] = {"path": path.name, "sha256": sha256(path)}
            record = {
                "step": step,
                "batch": batch_index,
                "warmup": step < args.warmup,
                "seconds": elapsed,
                "loss": loss_value if training else None,
            }
            if not training:
                record.update(
                    {
                        "max_abs_logit": float(np.abs(array).max()),
                        "logits_sum": float(array.astype(np.float64).sum()),
                        "predictions_sha256": hashlib.sha256(predictions.tobytes()).hexdigest(),
                    }
                )
            records.append(record)
            print("STEP " + json.dumps(record), flush=True)
    steady = [record["seconds"] for record in records if not record["warmup"]]
    if {str(parameter.dtype) for parameter in model.parameters()} != {"paddle.float32"}:
        raise ValueError("parameter dtype changed during execution")
    write_json(
        args.output,
        {
            "model": "idefics3",
            "task": args.task,
            "mode": args.mode,
            "device": args.device,
            "dtype": "float32",
            "split": split,
            "steps": args.steps,
            "warmup": args.warmup,
            "learning_rate": args.learning_rate if training else None,
            "optimizer": args.optimizer if training else None,
            "seed": args.seed,
            "checkpoint_manifest_sha256": sha256(checkpoint / "checkpoint_manifest.json"),
            "checkpoint_sha256": loading["checkpoint_sha256"],
            "batch_manifest_sha256": sha256(args.batches / "manifest.json"),
            "batches": [{"file": entry["file"], "sha256": entry["sha256"]} for entry in entries],
            "loading": loading,
            "environment": {
                "python": platform.python_version(),
                "paddle": paddle.__version__,
                "cinn": args.mode == "cinn",
            },
            "elapsed_s": time.perf_counter() - started,
            "first_step_s": records[0]["seconds"],
            "steady_mean_s": float(np.mean(steady)),
            "steady_min_s": float(np.min(steady)),
            "steady_max_s": float(np.max(steady)),
            "captured_logits": captured,
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
