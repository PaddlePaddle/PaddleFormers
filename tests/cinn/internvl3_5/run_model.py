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

"""InternVL3.5-1B, original pretrained weights at full width and depth; shared initial weights."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import types
from contextlib import nullcontext
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    parser.add_argument("--task", choices=["train", "infer"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=150, help="Total steps, including warmup")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resource-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.warmup < 0:
        parser.error("steps must be positive; warmup must be nonnegative")
    if args.steps <= max(args.warmup, 1 if args.task == "train" else 0):
        parser.error("steps must include timing after warmup and first-step gradient diagnostics")
    return args


def main():
    args = parse_args()
    for key in os.environ:
        if key.startswith("FLAGS_prim") or "blacklist" in key.lower():
            raise RuntimeError(f"Unexpected inherited compiler policy: {key}")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["FLAGS_use_cinn"] = "true" if args.mode == "cinn" else "false"
    os.environ["ENABLE_CINN_IN_DY2ST"] = "1" if args.mode == "cinn" else "0"
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    import numpy as np
    import paddle
    import transformers
    from delivery_utils import parameter_hash, sha256_file
    from model_adapter import (
        DROP_PATH_RATE,
        EXPECTED_FROZEN,
        EXPECTED_UNUSED,
        GRADIENT_PREFIXES,
        LEARNING_RATE,
        MODEL_MODULES,
        SEED,
        WEIGHT_DECAY,
        WEIGHT_FILE,
        attention_policy,
        build_model,
        forward_model,
        prepare_inputs,
        validate_config,
    )
    from paddle.distributed import fleet
    from verify_assets import verify_assets

    from paddleformers.transformers.configuration_utils import PretrainedConfig

    verify_assets(args.checkpoint_dir, args.resource_dir)
    raw = json.loads((args.checkpoint_dir / "config.json").read_text())
    validate_config(raw)
    frozen = json.loads(Path(__file__).with_name("benchmark_identity.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    samples, label_audit, input_hash = prepare_inputs(args.checkpoint_dir, args.resource_dir)
    if input_hash != frozen["input_sha256"]:
        raise ValueError("Preprocessed inputs differ from the frozen experiment")
    (args.output / "label_audit.json").write_text(json.dumps(label_audit, indent=2))
    paddle.set_device("gpu:0")
    paddle.set_default_dtype("float32")
    if paddle.distributed.get_world_size() != 1:
        raise ValueError("This benchmark supports single-GPU execution only")
    fleet.init(is_collective=True)
    paddle.seed(SEED)
    model = build_model(args.checkpoint_dir)
    # The FP32 parameter digest proves that every tensor was converted from the pinned safetensors;
    # a missing or re-initialized key would change it.
    initial_hash = parameter_hash(model)
    parameters = sum(int(value.numel()) for value in model.parameters())
    if initial_hash != frozen["initial_parameter_sha256"] or parameters != frozen["parameters"]:
        raise ValueError("Loaded parameters differ from the recorded experiment")
    frozen_names = {name for name, value in model.named_parameters() if value.stop_gradient}
    if frozen_names != set(EXPECTED_FROZEN):
        raise ValueError(f"Unexpected frozen state: {sorted(frozen_names)}")
    if any(value.dtype != paddle.float32 for value in model.parameters()):
        raise ValueError("Expected FP32 full-parameter training")

    @paddle.jit.not_to_static
    def config_get(self, key, default=None):
        return PretrainedConfig.get(self, key, default)

    # Only Python metadata access is excluded from AST translation. No tensor
    # method or model operator is replaced, and the global class is not patched.
    seen = set()
    for layer in [model, *model.sublayers()]:
        cfg = getattr(layer, "config", None)
        if cfg is not None and id(cfg) not in seen:
            seen.add(id(cfg))
            cfg.get = types.MethodType(config_get, cfg)

    class Net(paddle.nn.Layer):
        def __init__(self, language_model, training):
            super().__init__()
            self.model = language_model
            self.training_task = training

        def forward(self, ids, mask, pixels, labels):
            return forward_model(self.model, ids, mask, pixels, labels, self.training_task)

    net = Net(model, args.task == "train")
    net.train() if args.task == "train" else net.eval()
    if args.mode == "cinn":
        net = paddle.jit.to_static(net, full_graph=False, backend="CINN")
    optimizer = (
        paddle.optimizer.AdamW(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, parameters=model.parameters())
        if args.task == "train"
        else None
    )
    samples = [tuple(paddle.to_tensor(value) for value in sample) for sample in samples]
    entry = Path(__file__).parent
    metadata = dict(
        mode=args.mode,
        task=args.task,
        seed=SEED,
        parameters=parameters,
        config=raw,
        initial_parameter_sha256=initial_hash,
        input_sha256=input_hash,
        initial_checkpoint_sha256=sha256_file(args.checkpoint_dir / WEIGHT_FILE),
        source_commit=subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        source_diff_sha256=hashlib.sha256(
            subprocess.check_output(["git", "-C", str(repo), "diff", "HEAD"])
        ).hexdigest(),
        script_sha256={p.name: sha256_file(p) for p in sorted(entry.glob("*.py"))},
        shell_sha256={p.name: sha256_file(p) for p in sorted(entry.glob("*.sh"))},
        model_sha256={
            f"{name}/{p.name}": sha256_file(p)
            for name in MODEL_MODULES
            for p in sorted((repo / "paddleformers/transformers" / name).glob("*.py"))
        },
        asset_manifest_sha256=sha256_file(entry / "asset_manifest.json"),
        acceptance_sha256=sha256_file(entry / "acceptance.json"),
        paddle=paddle.__version__,
        paddle_commit=paddle.version.commit,
        python=platform.python_version(),
        numpy=np.__version__,
        transformers=transformers.__version__,
        cuda=paddle.version.cuda(),
        cudnn=paddle.version.cudnn(),
        gpu=paddle.device.cuda.get_device_name(),
        precision="FP32; TF32 disabled; no AMP",
        batch=1,
        sequence_length=samples[0][0].shape[1],
        steps=args.steps,
        warmup=args.warmup,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        training_samples=20,
        initialization="pretrained InternVL3_5-1B safetensors converted to FP32; not shrunk",
        drop_path_rate=DROP_PATH_RATE,
        vision_attention="sdp_kernel(math only): plain matmul/softmax, both modes",
        boundary="whole model SOT; automatic graph breaks; no manually selected layers or operator blacklist",
        gradient_clear_policy="clear_grad(set_to_zero=False), both modes",
        inference_scope="fixed image/text forward; initial weights; no cache or generation",
        target_positions=label_audit[0]["positions"],
        label_policy="explicit next-token; prompt/image/padding ignored",
        expected_unused_parameters=EXPECTED_UNUSED,
        frozen_state=EXPECTED_FROZEN,
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)
    times = []
    with attention_policy(), (nullcontext() if optimizer else paddle.no_grad()), (args.output / "steps.jsonl").open(
        "w"
    ) as log:
        for step in range(args.steps):
            inputs = samples[step % 20] if optimizer else samples[0]
            paddle.device.synchronize()
            started = time.perf_counter()
            result = net(*inputs)
            if optimizer:
                result.backward()
                if step == 0:
                    audit, gradients = {}, {}
                    for name, value in model.named_parameters():
                        if name in EXPECTED_FROZEN:
                            audit[name] = dict(frozen_running_stat=True)
                            continue
                        if value.grad is None:
                            if name in EXPECTED_UNUSED:
                                audit[name] = dict(unused=True)
                                continue
                            raise ValueError(f"Missing gradient: {name}")
                        array = value.grad.numpy().reshape(-1)
                        if not np.isfinite(array).all():
                            raise FloatingPointError(f"Nonfinite gradient: {name}")
                        audit[name] = dict(nonzero=int(np.count_nonzero(array)), max_abs=float(np.abs(array).max()))
                        gradients[name] = array[
                            np.linspace(0, len(array) - 1, min(1024, len(array)), dtype=int)
                        ].copy()
                    for prefix in GRADIENT_PREFIXES:
                        if not any(n.startswith(prefix) and v.get("nonzero", 0) for n, v in audit.items()):
                            raise ValueError(f"No nonzero gradients in {prefix}")
                    np.savez(args.output / "gradient_samples.npz", **gradients)
                    (args.output / "gradient_audit.json").write_text(json.dumps(audit, indent=2))
                optimizer.step()
                optimizer.clear_grad(set_to_zero=False)
            paddle.device.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            if not bool(paddle.isfinite(result).all().item()):
                raise FloatingPointError("Nonfinite model output")
            row = dict(
                step=step, ms=elapsed, warmup=step < args.warmup, gradient_diagnostic=bool(optimizer and step == 0)
            )
            if optimizer:
                row["loss"] = float(result.item())
            elif step == 0:
                np.save(args.output / "first_logits_sampled.npy", result[:, ::32, :].numpy())
                np.save(args.output / "first_logits_last.npy", result[:, -1, :].numpy())
                # Positions that predict the class-ID digits and EOS; the strided sample above mostly hits image tokens.
                np.save(args.output / "first_logits_target.npy", result.numpy()[:, label_audit[0]["positions"], :])
                np.save(args.output / "first_argmax.npy", result.argmax(-1).numpy())
            log.write(json.dumps(row) + "\n")
            log.flush()
            if not row["warmup"] and not row["gradient_diagnostic"]:
                times.append(elapsed)
            if step % 100 == 0 or step + 1 == args.steps:
                print(json.dumps(row), flush=True)
    for name, parameter in model.state_dict().items():
        if not bool(paddle.isfinite(parameter).all().item()):
            raise FloatingPointError(f"Nonfinite final parameter: {name}")
    if optimizer:
        for name, value in optimizer.state_dict().items():
            if isinstance(value, paddle.Tensor) and not bool(paddle.isfinite(value).all().item()):
                raise FloatingPointError(f"Nonfinite optimizer state: {name}")
    result = dict(
        metadata,
        status="completed",
        median_ms=float(np.median(times)) if times else None,
        timed_steps=len(times),
        peak_allocated_bytes=paddle.device.cuda.max_memory_allocated(),
        final_checks=dict(parameters_finite=True, optimizer_finite=True),
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print("COMPLETED", flush=True)


if __name__ == "__main__":
    main()
