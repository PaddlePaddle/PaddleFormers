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

"""Run paired Ovis2 FP32 SFT and image/text forward benchmarks."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from benchmark_utils import checkpoint_hashes, dataset_hashes, sha256_file, tensor_hash


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dynamic", "cinn"), required=True)
    parser.add_argument("--task", choices=("train", "infer"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.steps <= args.warmup or args.warmup < 0 or args.iterations < 1:
        parser.error("steps must exceed warmup; warmup >= 0 and iterations >= 1")
    args.model_dir = args.model_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    args.output = args.output.resolve()
    return args


def runtime_metadata(args, paddle):
    repo = Path(__file__).resolve().parents[3]
    return {
        "mode": args.mode,
        "task": args.task,
        "steps": args.steps,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "precision": "float32",
        "seed": 23,
        "batch_size": 1,
        "checkpoint": checkpoint_hashes(args.model_dir),
        "dataset": dataset_hashes(args.data_dir),
        "source_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "source_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "-C", str(repo), "diff", "HEAD"])
        ).hexdigest(),
        "scripts": {
            p.name: sha256_file(p)
            for p in sorted(Path(__file__).parent.iterdir())
            if p.suffix in (".py", ".sh", ".yaml")
        },
        "paddle": paddle.__version__,
        "paddle_commit": paddle.version.commit,
        "cuda": paddle.version.cuda(),
        "cudnn": paddle.version.cudnn(),
        "gpu": paddle.device.cuda.get_device_name(),
        "compiler_scope": "vision encoder layers and Qwen2 decoder layers",
    }


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_training(args, metadata):
    import importlib

    import paddle
    import yaml
    from cinn_adapter import configure_model
    from paddleformers.cli.train.tuner import run_tuner
    from paddleformers.trainer import TrainerCallback

    workflow = importlib.import_module("paddleformers.cli.train.sft.workflow")
    original_trainer = workflow.SFTTrainer

    class StepLogger(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_step_begin(self, args, state, control, **kwargs):
            paddle.device.synchronize()
            self.started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            paddle.device.synchronize()
            elapsed = time.perf_counter() - self.started
            row = {
                "step": state.global_step,
                "loss": float(self.trainer.benchmark_loss.item()),
                "elapsed_s": elapsed,
                "samples": 1,
                "batch_sha256": tensor_hash(self.trainer.benchmark_inputs),
            }
            if not math.isfinite(row["loss"]):
                raise FloatingPointError(f"Nonfinite loss at step {state.global_step}")
            with (args_output / "steps.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print("OVIS2_STEP " + json.dumps(row), flush=True)

    args_output = args.output

    class BenchmarkTrainer(original_trainer):
        def __init__(self, *trainer_args, **kwargs):
            model = kwargs["model"]
            metadata["cinn_regions"] = configure_model(model, args.mode)
            metadata["parameters"] = sum(int(p.numel()) for p in model.parameters())
            metadata["trainable_parameters"] = sum(int(p.numel()) for p in model.parameters() if not p.stop_gradient)
            if any(p.dtype != paddle.float32 or p.stop_gradient for p in model.parameters()):
                raise ValueError("Expected FP32 full-parameter training")
            super().__init__(*trainer_args, **kwargs)
            self.add_callback(StepLogger(self))
            write_json(args.output / "runtime.json", metadata)

        def training_step(self, model, inputs, step_control=0):
            self.benchmark_inputs = inputs
            result = super().training_step(model, inputs, step_control=step_control)
            self.benchmark_loss = result.detach()
            return result

        def save_model(self, *save_args, **kwargs):
            # Benchmark outputs contain logs; the initial checkpoint stays in model-dir.
            pass

    config = yaml.safe_load((Path(__file__).parent / "train.yaml").read_text(encoding="utf-8"))
    config.update(
        model_name_or_path=str(args.model_dir),
        train_dataset_path=str(args.data_dir / "train.jsonl"),
        eval_dataset_path=str(args.data_dir / "train.jsonl"),
        max_steps=args.steps,
        output_dir=str(args.output / "trainer"),
        logging_dir=str(args.output / "vdl"),
    )
    metadata["training_config"] = {k: v for k, v in config.items() if k not in ("output_dir", "logging_dir")}
    write_json(args.output / "train-config.json", config)
    workflow.SFTTrainer = BenchmarkTrainer
    try:
        run_tuner(config)
    finally:
        workflow.SFTTrainer = original_trainer
    from benchmark_utils import read_steps

    read_steps(args.output / "steps.jsonl", args.steps)
    write_json(args.output / "completed.json", {"steps": args.steps})


def run_inference(args, metadata):
    import numpy as np
    import paddle
    from cinn_adapter import configure_model
    from paddleformers.transformers import AutoProcessor, Ovis2ForConditionalGeneration
    from PIL import Image

    spec = json.loads((args.data_dir / "infer.json").read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(str(args.model_dir))
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n<image>" + spec["question"] + "<|im_end|>\n<|im_start|>assistant\n"
    )
    with Image.open(spec["image"]) as image:
        inputs = processor(images=image.convert("RGB"), text=prompt, return_tensors="pd")
    model = Ovis2ForConditionalGeneration.from_pretrained(
        str(args.model_dir),
        dtype="float32",
        convert_from_hf=True,
        load_via_cpu=True,
        load_checkpoint_format="flex_checkpoint",
        _attn_implementation="eager",
    )
    model.eval()
    metadata["cinn_regions"] = configure_model(model, args.mode)
    metadata["input_sha256"] = tensor_hash(inputs)
    metadata["input_shapes"] = {k: list(v.shape) for k, v in inputs.items()}
    metadata["timing"] = "GPU-synchronized complete image/text forward with all logits; warmup excluded"
    write_json(args.output / "runtime.json", metadata)
    times = []
    with paddle.no_grad(), (args.output / "steps.jsonl").open("w", encoding="utf-8") as stream:
        for index in range(1 + args.warmup + args.iterations):
            paddle.device.synchronize()
            started = time.perf_counter()
            logits = model(**inputs, use_cache=False, return_dict=True).logits
            paddle.device.synchronize()
            elapsed = time.perf_counter() - started
            if index == 0:
                if not bool(paddle.isfinite(logits).all().item()):
                    raise FloatingPointError("Nonfinite inference logits")
                metadata["first_forward_s"] = elapsed
                np.savez_compressed(args.output / "logits-first20.npz", logits=logits[:, :20, :].numpy())
                np.save(args.output / "argmax.npy", logits.argmax(axis=-1).numpy())
            elif index > args.warmup:
                row = {"step": len(times) + 1, "elapsed_s": elapsed}
                times.append(elapsed)
                stream.write(json.dumps(row) + "\n")
                print("OVIS2_INFER " + json.dumps(row), flush=True)
    metadata.update(mean_ms=float(np.mean(times) * 1000), p95_ms=float(np.percentile(times, 95) * 1000))
    write_json(args.output / "runtime.json", metadata)
    write_json(args.output / "completed.json", {"iterations": args.iterations})


def main():
    args = parse_args()
    os.environ["FLAGS_enable_pir_api"] = "1"
    os.environ["FLAGS_use_cinn"] = "1" if args.mode == "cinn" else "0"
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    import paddle

    paddle.set_device("gpu:0")
    paddle.set_default_dtype("float32")
    paddle.seed(23)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = runtime_metadata(args, paddle)
    write_json(args.output / "runtime.json", metadata)
    (run_training if args.task == "train" else run_inference)(args, metadata)


if __name__ == "__main__":
    main()
