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

"""Hunyuan Dense V1 0.5B 动态图 / CINN LoRA 训练与独立前向推理测试。

对比口径：
  - 权重：模型仓库里的 bf16 safetensors，直接加载，不做 FP32 转换。
  - 训练：同一份初始权重、同一份固定输入，bf16 LoRA + AdamW，
          动态图与 CINN 各跑 --steps 步，逐步打印 loss。
  - 推理：同一份初始权重、同一固定输入，bf16、eval、关闭 KV cache，
          测量前向 latency 与吞吐。
  - CINN：只编译全部 decoder block 的 forward，
          embedding / RoPE / LM head / loss / 优化器保持动态。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    parser.add_argument("--task", choices=["train", "infer"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--infer-warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--config", default=str(HERE / "configs" / "lora_bf16.yaml"))
    parser.add_argument("--micro", action="store_true", help="使用 10~20 step 的极小测试集")
    return parser.parse_args(argv)


def configure_mode(mode: str) -> None:
    """CINN 相关 FLAGS 必须在 import paddle 之前设置。"""
    os.environ.setdefault("FLAGS_enable_fuse_parallel_matmul_pass", "false")
    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    os.environ.setdefault("FLAGS_cudnn_deterministic", "1")
    if mode == "cinn":
        os.environ["FLAGS_use_cinn"] = "true"
        os.environ["FLAGS_prim_all"] = "true"
        os.environ["FLAGS_prim_enable_dynamic"] = "true"
    else:
        os.environ["FLAGS_use_cinn"] = "false"
        os.environ["FLAGS_prim_all"] = "false"
        os.environ["FLAGS_prim_enable_dynamic"] = "false"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_config(path: str) -> dict:
    import yaml

    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    require(isinstance(config, dict), f"Invalid config file: {path}")
    return config


def synchronize() -> None:
    import paddle

    try:
        paddle.device.synchronize()
    except Exception:
        pass


def build_model(args, config):
    """eager 入口，权重保持 HF 布局，加载时做 AOA 转换。"""
    from paddleformers.transformers import AutoTokenizer, HunYuanDenseV1ForCausalLMDeprecated

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = HunYuanDenseV1ForCausalLMDeprecated.from_pretrained(
        args.model_path,
        dtype=str(config.get("dtype", "bfloat16")),
        convert_from_hf=True,
    )
    return tokenizer, model


def _make_lora_class(paddle):
    class LoRALinear(paddle.nn.Layer):
        def __init__(self, base, rank: int, alpha: int):
            super().__init__()
            self.base = base
            for param in base.parameters():
                param.stop_gradient = True
            in_features, out_features = base.weight.shape
            bound = 1.0 / math.sqrt(in_features)
            self.lora_A = self.create_parameter(
                shape=[in_features, rank],
                dtype=base.weight.dtype,
                default_initializer=paddle.nn.initializer.Uniform(-bound, bound),
            )
            self.lora_B = self.create_parameter(
                shape=[rank, out_features],
                dtype=base.weight.dtype,
                default_initializer=paddle.nn.initializer.Constant(0.0),
            )
            self.scaling = alpha / rank

        def forward(self, hidden_states):
            delta = paddle.matmul(paddle.matmul(hidden_states, self.lora_A), self.lora_B)
            return self.base(hidden_states) + delta * self.scaling

    return LoRALinear


def _resolve_path(root, path: str):
    module = root
    if not path:
        return module
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def inject_lora(model, rank: int, alpha: int, targets) -> int:
    """把名字以 targets 结尾、带 2D weight 的子层替换成 LoRA 包装。"""
    import paddle

    lora_cls = _make_lora_class(paddle)
    targets = set(targets)
    wrapped = 0
    for name, layer in list(model.named_sublayers()):
        if name.rsplit(".", 1)[-1] not in targets:
            continue
        weight = getattr(layer, "weight", None)
        if weight is None or len(weight.shape) != 2:
            continue
        parent_path, _, attr = name.rpartition(".")
        parent = _resolve_path(model, parent_path)
        new_layer = lora_cls(layer, rank, alpha)
        if isinstance(parent, paddle.nn.LayerList):
            parent[int(attr)] = new_layer
        else:
            setattr(parent, attr, new_layer)
        wrapped += 1
    return wrapped


def compile_decoder_layers(model, mode: str) -> int:
    """CINN 模式下逐层编译 decoder block 的 forward。"""
    import paddle

    layers = list(model.model.layers)
    require(len(layers) > 0, "No decoder layers found at model.model.layers")
    if mode == "cinn":
        for layer in layers:
            layer.forward = paddle.jit.to_static(layer.forward, full_graph=True, backend="CINN")
        print(f"CINN_COMPILE_EVIDENCE {json.dumps({'layers': len(layers), 'backend': 'CINN'})}", flush=True)
    else:
        print(f"DYNAMIC_EVIDENCE {json.dumps({'layers': len(layers)})}", flush=True)
    return len(layers)


def build_train_inputs(tokenizer, batch_size: int, seq_length: int, data_path):
    import paddle

    texts = []
    with open(data_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "text" in row:
                texts.append(row["text"])
            else:
                texts.append(f"Question: {row['question']}\nAnswer: {row['answer']}")
    stream = []
    for text in texts:
        stream.extend(tokenizer(text)["input_ids"])
    require(len(stream) > 0, "Empty training data")
    while len(stream) < batch_size * seq_length:
        stream = stream + stream
    rows = [stream[index * seq_length : (index + 1) * seq_length] for index in range(batch_size)]
    return paddle.to_tensor(rows, dtype="int64")


def build_infer_inputs(tokenizer, seq_length: int):
    import paddle

    payload = json.loads((HERE / "data" / "inference.json").read_text(encoding="utf-8"))
    ids = list(tokenizer(payload["prompts"][0])["input_ids"])
    while len(ids) < seq_length:
        ids = ids + ids
    ids = ids[:seq_length]
    return paddle.to_tensor([ids], dtype="int64")


def run_training(args, config, paddle) -> None:
    tokenizer, model = build_model(args, config)
    model.train()
    wrapped = inject_lora(model, int(config["rank"]), int(config["alpha"]), config["targets"])
    require(wrapped > 0, "No LoRA module was injected, check configs/lora_bf16.yaml targets")
    layer_count = compile_decoder_layers(model, args.mode)

    data_key = "micro_data" if args.micro else "train_data"
    data_path = HERE / config[data_key]
    inputs = build_train_inputs(
        tokenizer, int(config["batch_size"]), int(config["seq_length"]), data_path
    )
    params = [param for param in model.parameters() if not param.stop_gradient]
    require(len(params) > 0, "No trainable parameters after freezing the base model")
    optimizer = paddle.optimizer.AdamW(
        learning_rate=float(config["learning_rate"]),
        beta1=float(config["beta1"]),
        beta2=float(config["beta2"]),
        epsilon=float(config["epsilon"]),
        parameters=params,
    )

    losses, step_time_ms = [], []
    for step in range(args.steps):
        synchronize()
        start = time.perf_counter()
        output = model(input_ids=inputs, labels=inputs, use_cache=False, return_dict=True)
        loss = output.loss
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        synchronize()
        step_time_ms.append((time.perf_counter() - start) * 1000.0)
        value = float(loss)
        losses.append(value)
        print(f"CINN_BENCH_LOSS {step} {value:.17g}", flush=True)

    measured = step_time_ms[args.warmup :] or step_time_ms
    summary = {
        "mode": args.mode,
        "task": "train",
        "steps": args.steps,
        "warmup": args.warmup,
        "decoder_layers": layer_count,
        "lora_modules": wrapped,
        "data": data_path.name,
        "dtype": str(config.get("dtype", "bfloat16")),
        "batch_size": int(config["batch_size"]),
        "seq_length": int(config["seq_length"]),
        "learning_rate": float(config["learning_rate"]),
        "step_time_ms_mean": statistics.fmean(measured),
        "step_time_ms_median": statistics.median(measured),
        "step_time_ms_min": min(measured),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "paddle_version": paddle.__version__,
    }
    write_json(Path(args.output) / "run.json", {**summary, "loss": losses, "step_time_ms": step_time_ms})
    print("BENCH_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


def run_inference(args, config, paddle) -> None:
    tokenizer, model = build_model(args, config)
    model.eval()
    layer_count = compile_decoder_layers(model, args.mode)
    inputs = build_infer_inputs(tokenizer, int(config["infer_seq_length"]))
    tokens = int(inputs.shape[0] * inputs.shape[1])

    latencies = []
    with paddle.no_grad():
        for _ in range(args.infer_warmup):
            model(input_ids=inputs, use_cache=False)
            synchronize()
        for index in range(args.iterations):
            synchronize()
            start = time.perf_counter()
            model(input_ids=inputs, use_cache=False)
            synchronize()
            latency = (time.perf_counter() - start) * 1000.0
            latencies.append(latency)
            print(f"CINN_BENCH_INFER {index} {latency:.6f}", flush=True)

    mean_ms = statistics.fmean(latencies)
    summary = {
        "mode": args.mode,
        "task": "infer",
        "decoder_layers": layer_count,
        "iterations": args.iterations,
        "warmup": args.infer_warmup,
        "dtype": str(config.get("dtype", "bfloat16")),
        "seq_length": int(config["infer_seq_length"]),
        "latency_ms_mean": mean_ms,
        "latency_ms_median": statistics.median(latencies),
        "latency_ms_min": min(latencies),
        "tokens_per_second": tokens / (mean_ms / 1000.0),
        "paddle_version": paddle.__version__,
    }
    write_json(Path(args.output) / "run.json", {**summary, "latency_ms": latencies})
    print("BENCH_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    configure_mode(args.mode)

    import paddle

    paddle.set_device(args.device)
    paddle.seed(int(config["seed"]))
    Path(args.output).mkdir(parents=True, exist_ok=True)
    print(
        f"MODE={args.mode} TASK={args.task} dtype={config.get('dtype', 'bfloat16')} "
        f"paddle={paddle.__version__} device={args.device}",
        flush=True,
    )
    if args.task == "train":
        run_training(args, config, paddle)
    else:
        run_inference(args, config, paddle)


if __name__ == "__main__":
    main()
