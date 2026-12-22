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

"""Depth-reduced PaliGemma2 (2 text + 2 vision layers) FP32 training and inference.

Dynamic-graph and CINN runs start from the same depth-reduced checkpoint and replay the
same fixed image-text sample; only --mode differs. Whole-model SOT with automatic graph
breaks, no hand-picked layers and no operator blacklist.
"""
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

REPO = Path(__file__).resolve().parents[3]
ENTRY = Path(__file__).resolve().parents[1]
for _path in (str(REPO), str(ENTRY)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
from checkpoint_utils import strict_set_state_dict

SEED = 23
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
GRADIENT_PREFIXES = ["vision_tower.", "multi_modal_projector.", "language_model."]
MODEL_MODULES = ["paligemma2"]
WEIGHT_FILE = "model_state.pdparams"
MANIFEST_JSON = "checkpoint_manifest.json"
DATA_NPZ = "paligemma2_grace_hopper.npz"
DATA_JSON = "paligemma2_grace_hopper.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    parser.add_argument("--task", choices=["train", "infer"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=None, help="Total steps, including warmup")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--fuse-parallel-matmul",
        choices=("on", "off", "default"),
        default="off",
        help="CINN parallel-matmul pass: off avoids concatenating large MLP weights each step; "
        "default keeps the framework setting (True on Paddle 3.3.0)",
    )
    args = parser.parse_args(argv)
    if args.steps is None:
        args.steps = 300 if args.task == "train" else 150
    if args.steps <= 0 or args.warmup < 0:
        parser.error("steps must be positive; warmup must be nonnegative")
    if args.steps <= args.warmup:
        parser.error("steps must include timed steps after warmup")
    if args.task == "train" and args.steps <= 1:
        parser.error("training needs the step-0 gradient diagnostic plus timed steps")
    return args


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def verify_assets(checkpoint_dir, data_dir):
    manifest = json.loads((checkpoint_dir / MANIFEST_JSON).read_text())
    for name, expected in (
        (WEIGHT_FILE, manifest["model_state_sha256"]),
        ("config.json", manifest["checkpoint_files"]["config.json"]["sha256"]),
    ):
        actual = sha256_file(checkpoint_dir / name)
        if actual != expected:
            raise ValueError(f"{name} sha256 mismatch: {actual} != {expected}")
    meta = json.loads((data_dir / DATA_JSON).read_text())
    if sha256_file(data_dir / meta["image_file"]) != meta["image_sha256"]:
        raise ValueError("Fixed test image does not match the recorded digest")
    return manifest, meta


def build_model(checkpoint_dir, manifest):
    import paddle

    from paddleformers.transformers.paligemma2 import (
        PaliGemma2Config,
        PaliGemma2ForConditionalGeneration,
    )

    config = PaliGemma2Config.from_pretrained(str(checkpoint_dir))
    reduced = manifest["reduced_config"]
    actual = {
        "text_num_hidden_layers": config.text_config.num_hidden_layers,
        "vision_num_hidden_layers": config.vision_config.num_hidden_layers,
        "text_hidden_size": config.text_config.hidden_size,
        "text_intermediate_size": config.text_config.intermediate_size,
        "text_heads": config.text_config.num_attention_heads,
        "text_kv_heads": config.text_config.num_key_value_heads,
        "text_head_dim": config.text_config.hidden_size // config.text_config.num_attention_heads,
        "vocab_size": config.text_config.vocab_size,
        "vision_hidden_size": config.vision_config.hidden_size,
        "vision_intermediate_size": config.vision_config.intermediate_size,
        "vision_heads": config.vision_config.num_attention_heads,
        "image_size": config.vision_config.image_size,
        "patch_size": config.vision_config.patch_size,
        "image_tokens": (config.vision_config.image_size // config.vision_config.patch_size) ** 2,
        "image_token_index": config.image_token_index,
        "projection_dim": config.projection_dim,
    }
    for key, value in actual.items():
        if reduced[key] != value:
            raise ValueError(f"Config differs from the reduced manifest: {key}={value} != {reduced[key]}")

    model = PaliGemma2ForConditionalGeneration(config)
    state = paddle.load(str(checkpoint_dir / WEIGHT_FILE))
    strict_set_state_dict(model, state)
    if any(value.dtype != paddle.float32 for value in model.parameters()):
        raise ValueError("Expected FP32 full-parameter training")
    frozen = [name for name, value in model.named_parameters() if value.stop_gradient]
    if frozen:
        raise ValueError(f"Unexpected frozen parameters: {frozen}")
    if model.lm_head.weight is not model.language_model.embed_tokens.weight:
        raise ValueError("lm_head must stay tied to the input embedding")
    state_total = sum(int(value.numel()) for value in state.values())
    if state_total != manifest["parameters"]:
        raise ValueError(f"Checkpoint parameter count {state_total} differs from the manifest")
    return model, sum(int(value.numel()) for value in model.parameters())


def prepare_inputs(data_dir, manifest, meta):
    image_size = manifest["reduced_config"]["image_size"]
    with np.load(data_dir / DATA_NPZ, allow_pickle=False) as data:
        arrays = {key: np.ascontiguousarray(data[key]) for key in sorted(data.files)}
    digest = hashlib.sha256()
    for key, value in arrays.items():
        digest.update(key.encode())
        digest.update(value.tobytes())
    if digest.hexdigest() != meta["input_sha256"]:
        raise ValueError("Fixed inputs differ from the recorded digest")
    expected = {
        "input_ids": ((1, meta["sequence_length"]), np.int64),
        "attention_mask": ((1, meta["sequence_length"]), np.int64),
        "token_type_ids": ((1, meta["sequence_length"]), np.int64),
        "labels": ((1, meta["sequence_length"]), np.int64),
        "pixel_values": ((1, 3, image_size, image_size), np.float32),
    }
    if sorted(arrays) != sorted(expected):
        raise ValueError(f"Unexpected input arrays: {sorted(arrays)}")
    for key, (shape, dtype) in expected.items():
        if arrays[key].shape != shape or arrays[key].dtype != dtype:
            raise ValueError(f"Unexpected {key}: {arrays[key].shape} {arrays[key].dtype}")
    positions = np.flatnonzero(arrays["labels"][0] != -100)
    if not np.array_equal(positions, np.asarray(meta["target_positions"])):
        raise ValueError("Supervised positions differ from the recorded sample")
    return arrays


def main():
    args = parse_args()
    for key in os.environ:
        if key.startswith("FLAGS_prim") or "blacklist" in key.lower():
            raise RuntimeError(f"Unexpected inherited compiler policy: {key}")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["FLAGS_use_cinn"] = "true" if args.mode == "cinn" else "false"
    os.environ["ENABLE_CINN_IN_DY2ST"] = "1" if args.mode == "cinn" else "0"
    # "default" reproduces the framework policy: do not inject any value, but surface the
    # inherited setting instead of silently mixing policies between the paired runs.
    if args.fuse_parallel_matmul == "default":
        os.environ.pop("FLAGS_enable_fuse_parallel_matmul_pass", None)
    else:
        os.environ["FLAGS_enable_fuse_parallel_matmul_pass"] = "true" if args.fuse_parallel_matmul == "on" else "false"

    import paddle
    import transformers

    from paddleformers.transformers.configuration_utils import PretrainedConfig

    compiler_policy = paddle.get_flags(["FLAGS_enable_fuse_parallel_matmul_pass"])
    actual_fusion = bool(compiler_policy["FLAGS_enable_fuse_parallel_matmul_pass"])
    if args.fuse_parallel_matmul != "default" and actual_fusion != (args.fuse_parallel_matmul == "on"):
        raise RuntimeError(f"Paddle did not apply the requested parallel-matmul policy: {actual_fusion}")
    compiler_policy = dict(compiler_policy, requested_fuse_parallel_matmul=args.fuse_parallel_matmul)

    manifest, meta = verify_assets(args.checkpoint_dir, args.data_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    paddle.set_device("gpu:0")
    paddle.set_default_dtype("float32")
    if paddle.distributed.get_world_size() != 1:
        raise ValueError("This benchmark supports single-GPU execution only")
    from paddle.distributed import fleet

    fleet.init(is_collective=True)
    paddle.seed(SEED)
    model, unique_parameters = build_model(args.checkpoint_dir, manifest)
    arrays = prepare_inputs(args.data_dir, manifest, meta)
    inputs = tuple(
        paddle.to_tensor(arrays[key])
        for key in ("input_ids", "attention_mask", "token_type_ids", "pixel_values", "labels")
    )

    @paddle.jit.not_to_static
    def config_get(self, key, default=None):
        return PretrainedConfig.get(self, key, default)

    # Only Python metadata access is excluded from AST translation. No tensor method or
    # model operator is replaced, and no model code is modified.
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

        def forward(self, ids, mask, ttids, pixels, labels):
            result = self.model(
                input_ids=ids,
                attention_mask=mask,
                token_type_ids=ttids,
                pixel_values=pixels,
                labels=labels if self.training_task else None,
            )
            return result.loss if self.training_task else result.logits

    net = Net(model, args.task == "train")
    if args.task == "train":
        net.train()
    else:
        net.eval()
    if args.mode == "cinn":
        net = paddle.jit.to_static(net, full_graph=False, backend="CINN")
    optimizer = (
        paddle.optimizer.AdamW(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, parameters=model.parameters())
        if args.task == "train"
        else None
    )

    parameter_names = [name for name, _ in model.named_parameters()]
    gradient_prefixes = [prefix for prefix in GRADIENT_PREFIXES if any(n.startswith(prefix) for n in parameter_names)]
    raw_config = json.loads((args.checkpoint_dir / "config.json").read_text())
    metadata = dict(
        mode=args.mode,
        task=args.task,
        seed=SEED,
        parameters=unique_parameters,
        config=raw_config,
        initial_parameter_sha256=parameter_hash(model),
        input_sha256=meta["input_sha256"],
        initial_checkpoint_sha256=sha256_file(args.checkpoint_dir / WEIGHT_FILE),
        checkpoint_manifest_sha256=sha256_file(args.checkpoint_dir / MANIFEST_JSON),
        data_json_sha256=sha256_file(args.data_dir / DATA_JSON),
        source_commit=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        source_diff_sha256=hashlib.sha256(
            subprocess.check_output(["git", "-C", str(REPO), "diff", "HEAD"])
        ).hexdigest(),
        script_sha256={p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        shell_sha256={p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.sh"))},
        model_sha256={
            f"{name}/{p.name}": sha256_file(p)
            for name in MODEL_MODULES
            for p in sorted((REPO / "paddleformers/transformers" / name).glob("*.py"))
        },
        acceptance_sha256=sha256_file(Path(__file__).with_name("acceptance.json")),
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
        sequence_length=int(arrays["input_ids"].shape[1]),
        image_tokens=manifest["reduced_config"]["image_tokens"],
        image_token_index=raw_config["image_token_index"],
        target_positions=meta["target_positions"],
        steps=args.steps,
        warmup=args.warmup,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        training_samples=1,
        prompt=meta["prompt"],
        caption=meta["caption"],
        image_source=meta["image_source"],
        initialization=(
            "depth-reduced from google/paligemma2-3b-pt-448: first 2 layers of both towers copied to FP32; "
            "no random initialization; lm_head tied to the input embedding"
        ),
        boundary="whole model SOT; automatic graph breaks; no manually selected layers or operator blacklist",
        compiler_policy=compiler_policy,
        gradient_prefixes=gradient_prefixes,
        label_policy="shifted next-token cross entropy on the caption suffix; image and prompt positions ignored",
        inference_scope="fixed image+text forward on the initial checkpoint; no cache or generation",
        tied_weights=["lm_head.weight = language_model.embed_tokens.weight"],
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)

    times = []
    ctx = paddle.no_grad() if optimizer is None else nullcontext()
    with (args.output / "steps.jsonl").open("w") as log, ctx:
        for step in range(args.steps):
            paddle.device.synchronize()
            started = time.perf_counter()
            result = net(*inputs)
            if optimizer:
                result.backward()
                if step == 0:
                    audit, gradients = {}, {}
                    for name, value in model.named_parameters():
                        if value.grad is None:
                            raise ValueError(f"Missing gradient: {name}")
                        array = value.grad.numpy().reshape(-1)
                        if not np.isfinite(array).all():
                            raise FloatingPointError(f"Nonfinite gradient: {name}")
                        audit[name] = dict(nonzero=int(np.count_nonzero(array)), max_abs=float(np.abs(array).max()))
                        gradients[name] = array[
                            np.linspace(0, len(array) - 1, min(1024, len(array)), dtype=int)
                        ].copy()
                    for prefix in gradient_prefixes:
                        if not any(n.startswith(prefix) and v["nonzero"] for n, v in audit.items()):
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
                logits_np = result.numpy()
                np.save(args.output / "first_logits_sampled.npy", logits_np[:, ::32, :])
                np.save(args.output / "first_logits_last.npy", logits_np[:, -1, :])
                np.save(args.output / "first_logits_target.npy", logits_np[:, meta["target_positions"], :])
                np.save(args.output / "first_argmax.npy", logits_np.argmax(-1))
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
    try:
        peak = paddle.device.cuda.max_memory_allocated()
    except Exception:
        peak = None
    result = dict(
        metadata,
        status="completed",
        median_ms=float(np.median(times)) if times else None,
        timed_steps=len(times),
        peak_allocated_bytes=peak,
        final_checks=dict(parameters_finite=True, optimizer_finite=optimizer is not None),
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print("COMPLETED", flush=True)


if __name__ == "__main__":
    main()
