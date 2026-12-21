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

"""Compare dynamic and CINN prefill on the same weights and fixed input."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import paddle

from paddleformers.transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    configuration_utils,
)


class Prefill(paddle.nn.Layer):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids, use_cache=False, return_dict=False)[0]


def measure(model, inputs, warmup, steps):
    for _ in range(warmup):
        model(inputs)
    paddle.device.synchronize()
    started = time.perf_counter()
    for _ in range(steps):
        model(inputs)
    paddle.device.synchronize()
    return (time.perf_counter() - started) / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--seq_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.seq_length, args.batch_size, args.steps) <= 0 or args.warmup < 0:
        parser.error("batch_size, seq_length and steps must be positive; warmup must be nonnegative")
    paddle.set_device(args.device)
    paddle.seed(42)
    # Configuration lookups are Python metadata, not tensor operations.
    paddle.jit.ignore_module([configuration_utils])
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    config._attn_implementation = "eager"
    config.use_cache = False
    model = Prefill(
        AutoModelForCausalLM.from_pretrained(args.model_name_or_path, config=config, dtype=args.dtype)
    ).eval()
    inputs = (paddle.arange(args.seq_length) % config.vocab_size).expand([args.batch_size, args.seq_length])
    with paddle.no_grad():
        expected = model(inputs).astype("float32").numpy()
        dynamic_seconds = measure(model, inputs, args.warmup, args.steps)
        compiled = paddle.jit.to_static(model, full_graph=True, backend="CINN")
        started = time.perf_counter()
        actual = compiled(inputs).astype("float32").numpy()
        compile_seconds = time.perf_counter() - started
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise RuntimeError("Nonfinite logits in dynamic or CINN output")
        cinn_seconds = measure(compiled, inputs, args.warmup, args.steps)
    difference = actual.astype("float64") - expected.astype("float64")
    report = {
        "scope": "prefill without KV cache; compilation excluded from steady-state timing",
        "shape": list(inputs.shape),
        "dtype": args.dtype,
        "max_abs": float(abs(difference).max()),
        "relative_l2": float(np.linalg.norm(difference) / max(np.linalg.norm(expected), 1e-30)),
        "argmax_agreement": float((actual.argmax(-1) == expected.argmax(-1)).mean()),
        "compile_seconds": compile_seconds,
        "dynamic_seconds": dynamic_seconds,
        "cinn_seconds": cinn_seconds,
        "speedup": dynamic_seconds / cinn_seconds,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
