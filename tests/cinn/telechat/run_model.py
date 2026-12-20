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

"""TeleChat depth-only FP32 train/inference entry shared by dynamic and CINN."""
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

import numpy as np

# Official TeleChat-1B architecture, reduced in depth only (16 -> 1 decoder layers).
EXPECTED_ARCHITECTURE = {
    "n_layer": 1,
    "hidden_size": 2048,
    "ffn_hidden_size": 5460,
    "n_head": 32,
    "num_key_value_heads": 32,
    "vocab_size": 120000,
    "tie_word_embeddings": False,
}
SHARED_NN_FILES = [
    "paddleformers/nn/lm_head.py",
    "paddleformers/nn/mlp.py",
    "paddleformers/nn/criterion/interface.py",
    "paddleformers/nn/criterion/sft_loss.py",
    "paddleformers/nn/criterion/loss_utils.py",
    "paddleformers/transformers/tensor_parallel_utils.py",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    parser.add_argument("--task", choices=["train", "infer"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000, help="Total iterations, including warmup")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("asset_manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.warmup < 0:
        parser.error("steps must be positive; warmup must be nonnegative")
    if args.steps <= max(args.warmup, 1):
        parser.error("steps must include timing after warmup and the first-step gradient diagnostic")
    return args


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parameter_hash(model):
    """Stable content hash over names, dtype, shape and raw FP32 bytes."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def array_hash(arrays):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = arrays[key]
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def verify_assets(checkpoint_dir, data_dir, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    checked = {}
    for entry in manifest:
        base = checkpoint_dir if entry["kind"] == "checkpoint" else data_dir
        path = Path(base) / entry["file"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Asset size mismatch: {path}")
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise ValueError(f"Asset SHA256 mismatch: {path}")
        checked[entry["kind"] + "/" + entry["file"]] = digest
    return checked


def read_inputs(data_dir, task_name):
    path = Path(data_dir) / f"{task_name}_inputs.npz"
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def load_config(checkpoint_dir):
    from paddleformers.transformers import TelechatConfig

    raw = json.loads((Path(checkpoint_dir) / "config.json").read_text())
    config = TelechatConfig.from_dict(raw)
    config.use_cache = False
    config._attn_implementation = "eager"
    for key, value in EXPECTED_ARCHITECTURE.items():
        actual = getattr(config, key)
        if actual != value:
            raise ValueError(f"Checkpoint architecture mismatch: {key}={actual}, expected {value}")
    return raw, config


def patch_config_get(model, pretrained_config_cls):
    """Keep pure-Python config lookups outside SOT; no tensor op is replaced."""
    import paddle

    @paddle.jit.not_to_static
    def config_get(self, key, default=None):
        return pretrained_config_cls.get(self, key, default)

    seen = set()
    for layer in [model, *model.sublayers()]:
        config = getattr(layer, "config", None)
        if config is not None and id(config) not in seen:
            seen.add(id(config))
            config.get = types.MethodType(config_get, config)
    return len(seen)


def enable_fleet_single_gpu():
    """Initialize the collective group and expose it on the module.

    ``paddleformers`` reads ``fleet.get_hybrid_communicate_group()`` inside
    ``parallel_matmul``. In this Paddle build that module-level alias is a bound
    method of the ``Fleet`` singleton, and SOT binds the module as ``self``, so
    ``self._hcg`` misses the instance attribute. Publishing the very same group
    object on the module keeps the accessor working under SOT. Only Python
    metadata is touched; no tensor computation or model code is replaced.
    """
    import paddle
    import paddle.distributed.fleet as fleet_module
    from paddle.distributed import fleet

    if paddle.distributed.get_world_size() != 1:
        raise ValueError("This benchmark supports single-GPU execution only")
    fleet.init(is_collective=True)
    fleet_module._hcg = fleet.fleet._hcg
    return fleet_module._hcg is not None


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
    entry = Path(__file__).parent
    verify_assets(args.checkpoint_dir, args.data_dir, args.manifest)

    import paddle
    import transformers

    from paddleformers.transformers import TelechatForCausalLM
    from paddleformers.transformers.configuration_utils import PretrainedConfig
    from tests.cinn.checkpoint_utils import strict_set_state_dict

    telechat_file = Path(paddleformers_module_file()).resolve()
    if not str(telechat_file).startswith(str(repo)):
        raise ImportError(f"Imported PaddleFormers outside the checkout: {telechat_file}")
    print(f"PADDLEFORMERS_MODULE {telechat_file}", flush=True)

    raw_config, config = load_config(args.checkpoint_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    config.save_pretrained(str(args.output / "config"))
    inputs = read_inputs(args.data_dir, args.task)
    required = ("input_ids", "attention_mask")
    if args.task == "train":
        required += ("labels",)
    for key in required:
        if key not in inputs:
            raise ValueError(f"Missing input array: {key}")
    if inputs["input_ids"].shape[1] != 64 or inputs["attention_mask"].shape != inputs["input_ids"].shape:
        raise ValueError("Fixed inputs must be [samples, 64]")
    input_digest = array_hash(inputs)
    print(f"INPUT_SHA256 {input_digest}", flush=True)

    paddle.set_device("gpu:0")
    paddle.set_default_dtype("float32")
    shim_applied = enable_fleet_single_gpu()
    paddle.seed(args.seed)
    model = TelechatForCausalLM(config)
    state = paddle.load(str(Path(args.checkpoint_dir) / "initial.pdparams"), return_numpy=True)
    if any(value.dtype != np.float32 or not np.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint must contain finite FP32 parameters")
    strict_set_state_dict(model, state)
    del state
    if any(value.dtype != paddle.float32 or value.stop_gradient for value in model.parameters()):
        raise ValueError("Expected FP32 full-parameter training")
    parameters = sum(int(value.numel()) for value in model.parameters())
    initial_hash = parameter_hash(model)
    patch_config_get(model, PretrainedConfig)

    class Net(paddle.nn.Layer):
        def __init__(self, language_model, training):
            super().__init__()
            self.model = language_model
            self.training_task = training

        def forward(self, ids, mask, labels=None):
            # TeleChat returns (loss, logits, ...) when labels are given and
            # (logits, ...) otherwise (modeling.py forward, return_dict=False).
            return self.model(
                input_ids=ids,
                attention_mask=mask,
                labels=labels if self.training_task else None,
                use_cache=False,
                return_dict=False,
            )[0]

    net = Net(model, args.task == "train")
    net.train() if args.task == "train" else net.eval()
    if args.mode == "cinn":
        # Full static graph: SOT per-call dispatch (~2 ms here) otherwise dominates
        # this 1-layer workload and hides the CINN kernel-level gain.
        net = paddle.jit.to_static(net, full_graph=True, backend="CINN")
    optimizer = (
        paddle.optimizer.AdamW(learning_rate=2e-5, weight_decay=0.01, parameters=model.parameters())
        if args.task == "train"
        else None
    )

    samples = [
        [paddle.to_tensor(inputs[key][index : index + 1]) for key in required]
        for index in range(inputs["input_ids"].shape[0])
    ]

    metadata = dict(
        mode=args.mode,
        task=args.task,
        seed=args.seed,
        parameters=parameters,
        config=raw_config,
        initial_parameter_sha256=initial_hash,
        initial_checkpoint_sha256=sha256_file(Path(args.checkpoint_dir) / "initial.pdparams"),
        input_sha256=input_digest,
        asset_manifest_sha256=sha256_file(args.manifest),
        source_commit=subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        source_diff_sha256=hashlib.sha256(
            subprocess.check_output(["git", "-C", str(repo), "diff", "HEAD"])
        ).hexdigest(),
        script_sha256={p.name: sha256_file(p) for p in sorted(entry.glob("*.py"))},
        shell_sha256={p.name: sha256_file(p) for p in sorted(entry.glob("*.sh"))},
        acceptance_sha256=sha256_file(entry / "acceptance.json"),
        model_sha256={
            "telechat/" + p.name: sha256_file(p)
            for p in sorted((repo / "paddleformers/transformers/telechat").glob("*.py"))
        }
        | {Path(name).name: sha256_file(repo / name) for name in SHARED_NN_FILES},
        paddle=paddle.__version__,
        paddle_commit=paddle.version.commit,
        python=platform.python_version(),
        numpy=np.__version__,
        transformers=transformers.__version__,
        cuda=str(paddle.version.cuda),
        cudnn=paddle.version.cudnn(),
        gpu=paddle.device.cuda.get_device_name(),
        precision="FP32; TF32 disabled; no AMP",
        batch=1,
        sequence_length=64,
        steps=args.steps,
        warmup=args.warmup,
        learning_rate=2e-5,
        weight_decay=0.01,
        input_samples=inputs["input_ids"].shape[0],
        initialization="fixed-seed random depth-only checkpoint; NOT pretrained",
        boundary="whole model full static graph with CINN; no operator blacklist",
        gradient_clear_policy="clear_grad(set_to_zero=False), both modes",
        inference_scope="fixed 64-token forward on initial weights; no cache or generation",
        label_policy="explicit next-token labels; CriterionLayer consumes aligned labels without shifting",
        fleet_hcg_module_shim=shim_applied,
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: v for k, v in metadata.items() if k not in ("config", "script_sha256")}), flush=True)

    times = []
    rows = []
    with (nullcontext() if optimizer else paddle.no_grad()), (args.output / "steps.jsonl").open("w") as log:
        for step in range(args.steps):
            sample = samples[step % len(samples)] if optimizer else samples[0]
            paddle.device.synchronize()
            started = time.perf_counter()
            result = net(*sample)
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
                    for prefix in ("model.embed_tokens.word_embeddings.weight", "model.layers.0.", "lm_head.weight"):
                        if not any(n.startswith(prefix) and v["nonzero"] for n, v in audit.items()):
                            raise ValueError(f"No nonzero gradients in {prefix}")
                    query = model.model.layers[0].self_attention.query.weight
                    before = query.numpy().copy()
                    optimizer.step()
                    audit["parameter_update_max_abs"] = float(np.abs(query.numpy() - before).max())
                    if not audit["parameter_update_max_abs"] > 0:
                        raise ValueError("Optimizer step did not change parameters")
                else:
                    optimizer.step()
                optimizer.clear_grad(set_to_zero=False)
                if step == 0:
                    np.savez(args.output / "gradient_samples.npz", **gradients)
                    (args.output / "gradient_audit.json").write_text(json.dumps(audit, indent=2))
            paddle.device.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            if not bool(paddle.isfinite(result).all().item()):
                raise FloatingPointError(f"Nonfinite model output at step {step}")
            row = dict(
                step=step,
                ms=elapsed,
                warmup=step < args.warmup,
                gradient_diagnostic=bool(optimizer and step == 0),
            )
            if optimizer:
                row["loss"] = float(result.item())
            elif step == 0:
                logits = result.numpy()
                np.save(args.output / "logits.npy", logits)
                np.save(args.output / "first_logits_sampled.npy", logits[:, ::32, :])
                np.save(args.output / "first_logits_last.npy", logits[:, -1, :])
                np.save(args.output / "first_argmax.npy", logits.argmax(-1))
            log.write(json.dumps(row) + "\n")
            log.flush()
            rows.append(row)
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
    timed = times[:100]
    if not timed:
        raise ValueError("No valid timing steps after warmup")
    result = dict(
        metadata,
        status="completed",
        median_ms=float(np.median(timed)),
        timed_steps=len(timed),
        timing_window="steps {}-{}".format(args.warmup, args.warmup + len(timed) - 1),
        compile_cold_start_ms=float(rows[0]["ms"]),
        peak_allocated_bytes=paddle.device.cuda.max_memory_allocated(),
        peak_reserved_bytes=paddle.device.cuda.max_memory_reserved(),
        final_checks=dict(parameters_finite=True, optimizer_finite=bool(optimizer)),
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print("COMPLETED", flush=True)


def paddleformers_module_file():
    import paddleformers.transformers.telechat.modeling as modeling

    return modeling.__file__


if __name__ == "__main__":
    main()
