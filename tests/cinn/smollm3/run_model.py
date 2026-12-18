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

"""SmolLM3-3B 动态图 / CINN LoRA 训练与独立前向推理测试。"""
import argparse
import functools
import hashlib
import inspect
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from benchmark_utils import (
    HERE,
    REPO,
    append_row,
    model_source_hashes,
    read_json,
    require,
    verify_assets,
    write_json,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True, help="运行模式：动态图或 CINN")
    parser.add_argument("--task", choices=["train", "infer"], required=True, help="任务：LoRA 训练或独立前向推理")
    parser.add_argument("--model-path", type=Path, required=True, help="与资源清单一致的 SmolLM3-3B 权重目录")
    parser.add_argument("--output", type=Path, required=True, help="本次任务的新输出目录，不能已存在")
    parser.add_argument("--steps", type=int, default=300, help="训练总步数，包含预热步")
    parser.add_argument("--warmup", type=int, default=20, help="不计入训练性能统计的前若干步")
    parser.add_argument("--infer-warmup", type=int, default=5, help="推理预热次数，包含首次编译")
    parser.add_argument("--iterations", type=int, default=30, help="推理正式测量次数，不含预热")
    parser.add_argument("--device", default="gpu:0", help="Paddle 设备名，GPU 编号基于可见设备")
    args = parser.parse_args(argv)
    require(args.steps > 0 and args.iterations > 0, "Steps and iterations must be positive")
    require(args.warmup >= 0 and args.infer_warmup >= 1, "Invalid warmup")
    return args


def configure_mode(mode):
    enabled = "true" if mode == "cinn" else "false"
    for flag in ["FLAGS_use_cinn", "FLAGS_prim_all", "FLAGS_prim_enable_dynamic"]:
        os.environ[flag] = enabled
    os.environ["FLAGS_enable_fuse_parallel_matmul_pass"] = "false"
    # Keep RoPE/GQA backward concat out of an inaccurate fusion on the reference Paddle build.
    os.environ["FLAGS_deny_cinn_ops"] = "concat"
    os.environ["FLAGS_enable_cinn_accuracy_check"] = "false"
    os.environ["FLAGS_use_accuracy_compatible_kernel"] = "1"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["FLAGS_allow_tf32_cublas"] = "0"
    os.environ["FLAGS_allow_tf32_cudnn"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def synchronize():
    import paddle

    paddle.device.synchronize()


def compile_layers(core, mode):
    import paddle

    if mode == "cinn":
        for layer in core.model.layers:
            layer.forward = paddle.jit.to_static(layer.forward, full_graph=True, backend="CINN")


def compile_evidence(core, args):
    if args.mode == "dynamic":
        return {"scope": "eager", "compiled_layers": 0}
    counts = [len(layer.forward.program_cache) for layer in core.model.layers]
    require(all(count > 0 for count in counts), "CINN mode did not compile every decoder block")
    evidence = {"scope": "decoder_blocks", "compiled_layers": len(counts), "cache_counts": counts}
    print("CINN_COMPILE_EVIDENCE", evidence, flush=True)
    return evidence


def initialize_lora(model):
    """Initialize adapters deterministically without changing the Trainer update loop."""
    import math
    import re

    import numpy as np
    import paddle

    rows = {}
    for name, layer in model.named_sublayers():
        if not hasattr(layer, "lora_A"):
            continue
        match = re.search(r"model\.layers\.\d+\.(?:self_attn|mlp)\.[^.]+", name)
        require(match is not None, f"Unexpected LoRA name: {name}")
        key = match.group()
        width, rank = map(int, layer.lora_A.shape)
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        values = (
            np.random.default_rng(seed)
            .uniform(-1 / math.sqrt(width), 1 / math.sqrt(width), (width, rank))
            .astype("float32")
        )
        layer.lora_A.set_value(values)
        layer.lora_B.set_value(paddle.zeros_like(layer.lora_B))
        require(layer.scaling == 2.0, "Expected LoRA alpha=16, rank=8")
        rows[key] = {
            "A_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
            "shape": list(values.shape),
            "B_zero": True,
        }
    expected = int(model.model.config.num_hidden_layers) * 7
    require(len(rows) == expected, f"Expected {expected} LoRA modules; got {len(rows)}")
    return rows


def run_training(args):
    import numpy as np
    import yaml

    import paddleformers.cli.train.sft.workflow as workflow
    from paddleformers.cli.launcher import launch
    from paddleformers.cli.train.sft.sft_trainer import SFTTrainer
    from paddleformers.trainer import TrainerCallback
    from paddleformers.transformers.smollm3.modeling import SmolLM3ForCausalLM

    output = args.output
    from paddleformers.datasets.template.template import SmolLM3Template

    SmolLM3Template._get_today = staticmethod(lambda: "07 December 2026")
    state = {"step": 0, "core": None}
    original_create = workflow.create_peft_model
    original_collate = workflow.collate_fn
    original_forward = SmolLM3ForCausalLM.forward
    original_init = SFTTrainer.__init__
    signature = inspect.signature(original_forward)

    @functools.wraps(original_create)
    def create(*positional, **keywords):
        model = original_create(*positional, **keywords)
        core = model.model
        core.config.fuse_rms_norm = False
        state["core"] = core
        write_json(output / "initial_lora.json", initialize_lora(model))
        require(all(str(p.dtype) == "paddle.float32" for p in model.parameters()), "Expected FP32 parameters")
        compile_layers(core, args.mode)
        return model

    @functools.wraps(original_collate)
    def fixed_collate(*positional, **keywords):
        keywords["max_seq_len"] = 512
        return original_collate(*positional, **keywords)

    @functools.wraps(original_forward)
    def forward(self, *positional, **keywords):
        bound = signature.bind(self, *positional, **keywords).arguments
        if bound.get("labels") is None:
            return original_forward(self, *positional, **keywords)
        hashes = {}
        for key, value in bound.items():
            if hasattr(value, "numpy"):
                hashes[key] = hashlib.sha256(value.detach().numpy().tobytes()).hexdigest()
        result = original_forward(self, *positional, **keywords)
        loss = float((result.loss if hasattr(result, "loss") else result[0]).item())
        require(np.isfinite(loss), "Nonfinite training loss")
        state["step"] += 1
        append_row(output / "losses.jsonl", {"step": state["step"], "loss": loss, "input_hashes": hashes})
        print("CINN_BENCH_LOSS", state["step"], format(loss, ".17g"), flush=True)
        return result

    class Timing(TrainerCallback):
        def on_step_begin(self, training_args, trainer_state, control, **kwargs):
            synchronize()
            self.started = time.perf_counter()

        def on_step_end(self, training_args, trainer_state, control, **kwargs):
            synchronize()
            append_row(
                output / "timing.jsonl",
                {"step": trainer_state.global_step, "seconds": time.perf_counter() - self.started, "samples": 1},
            )

        def on_train_end(self, training_args, trainer_state, control, **kwargs):
            require(trainer_state.global_step == args.steps == state["step"], "Incomplete training")
            write_json(
                output / "completed.json",
                {"steps": trainer_state.global_step, "compile_evidence": compile_evidence(state["core"], args)},
            )

    @functools.wraps(original_init)
    def trainer_init(self, *positional, **keywords):
        original_init(self, *positional, **keywords)
        self.add_callback(Timing())

    config = yaml.safe_load((HERE / "configs/lora_fp32.yaml").read_text(encoding="utf-8"))
    config.update(
        model_name_or_path=str(args.model_path),
        train_dataset_path=str(HERE / "data/train.jsonl"),
        eval_dataset_path=str(HERE / "data/train.jsonl"),
        output_dir=str(output / "trainer"),
        logging_dir=str(output / "vdl"),
        max_steps=args.steps,
        overwrite_output_dir=False,
    )
    config_path = output / "training.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    workflow.create_peft_model = create
    workflow.collate_fn = fixed_collate
    SmolLM3ForCausalLM.forward = forward
    SFTTrainer.__init__ = trainer_init
    saved_argv = sys.argv
    try:
        sys.argv = ["paddleformers.cli.launcher", "train", str(config_path)]
        launch()
    finally:
        sys.argv = saved_argv
        workflow.create_peft_model = original_create
        workflow.collate_fn = original_collate
        SmolLM3ForCausalLM.forward = original_forward
        SFTTrainer.__init__ = original_init
    require((output / "completed.json").is_file(), "Trainer did not complete")


def run_inference(args):
    import numpy as np
    import paddle

    from paddleformers.transformers import AutoModelForCausalLM, SmolLM3Config

    config = SmolLM3Config.from_pretrained(str(args.model_path))
    config.fuse_rms_norm = False
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path), config=config, dtype="float32", convert_from_hf=True, load_via_cpu=True
    ).eval()
    compile_layers(model, args.mode)
    ids = np.asarray(read_json(HERE / "data/inference.json")["input_ids"], dtype="int64")
    inputs = {
        "input_ids": paddle.to_tensor(ids),
        "attention_mask": paddle.ones(ids.shape, dtype="int64"),
        "use_cache": False,
        "return_dict": True,
    }
    times = []
    with paddle.no_grad():
        for _ in range(args.infer_warmup):
            model(**inputs)
            synchronize()
        for iteration in range(args.iterations):
            synchronize()
            started = time.perf_counter()
            prediction = model(**inputs)
            synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            times.append(elapsed)
            append_row(args.output / "timing.jsonl", {"iteration": iteration + 1, "milliseconds": elapsed})
        logits = prediction.logits.numpy()
    require(np.isfinite(logits).all(), "Nonfinite inference logits")
    np.save(args.output / "logits.npy", logits)
    result = {
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "times_ms": times,
        "input_shape": list(ids.shape),
        "input_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "compile_evidence": compile_evidence(model, args),
    }
    write_json(args.output / "result.json", result)
    print("CINN_BENCH_INFERENCE", result, flush=True)


def main(argv=None):
    args = parse_args(argv)
    args.model_path = args.model_path.resolve()
    args.output = args.output.resolve()
    configure_mode(args.mode)
    manifest_hash = verify_assets(args.model_path)
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(REPO))
    import paddle

    import paddleformers

    require(Path(paddleformers.__file__).resolve().is_relative_to(REPO), "PaddleFormers must come from this checkout")
    paddle.set_device(args.device)
    paddle.seed(23)
    flags = [
        "FLAGS_enable_fuse_parallel_matmul_pass",
        "FLAGS_deny_cinn_ops",
        "FLAGS_enable_cinn_accuracy_check",
        "FLAGS_use_accuracy_compatible_kernel",
        "FLAGS_use_cinn",
        "FLAGS_prim_enable_dynamic",
    ]
    from paddle.base import core

    runtime_flags = paddle.get_flags(flags)
    runtime_flags["FLAGS_prim_all"] = bool(core._is_fwd_prim_enabled() and core._is_bwd_prim_enabled())
    require(bool(core._is_fwd_prim_enabled()) == (args.mode == "cinn"), "Unexpected forward Prim state")
    require(bool(core._is_bwd_prim_enabled()) == (args.mode == "cinn"), "Unexpected backward Prim state")
    metadata = {
        "mode": args.mode,
        "task": args.task,
        "steps": args.steps,
        "warmup": args.warmup,
        "infer_warmup": args.infer_warmup,
        "iterations": args.iterations,
        "paddle": paddle.__version__,
        "paddle_commit": paddle.version.commit,
        "python": sys.version,
        "cuda": paddle.version.cuda(),
        "cudnn": paddle.version.cudnn(),
        "device": args.device,
        "model_manifest": manifest_hash,
        "model_source": model_source_hashes(),
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "flags": runtime_flags,
        "tf32_environment": {
            key: os.environ[key]
            for key in ["NVIDIA_TF32_OVERRIDE", "FLAGS_allow_tf32_cublas", "FLAGS_allow_tf32_cudnn"]
        },
        "gpu_name": paddle.device.cuda.get_device_name(),
        "num_hidden_layers": 36,
        "template_date": "07 December 2026",
        "training_sequence_length": 512,
        "fuse_rms_norm": False,
        "compile_scope": "decoder_blocks; outer model eager",
        "training": "official SFT; FP32 LoRA rank8 alpha16 dropout0 + AdamW; full layer recompute",
    }
    write_json(args.output / "run.json", metadata)
    if args.task == "train":
        run_training(args)
    else:
        run_inference(args)


if __name__ == "__main__":
    main()
