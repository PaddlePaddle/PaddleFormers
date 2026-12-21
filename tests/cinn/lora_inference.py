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

"""Official complete checkpoint CINN/dynamic prefill comparison on one device."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--model", choices=["minicpm", "mimo", "llava"], required=True)
parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
parser.add_argument("--image-input", type=Path)
args = parser.parse_args()
if args.model == "llava" and args.image_input is None:
    parser.error("LLaVA requires image inputs prepared with its image processor")
if (args.output / "result.json").exists():
    parser.error("Results already exist; choose a new output directory")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import paddle

from paddleformers.transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    configuration_utils,
)

paddle.set_device("gpu:0")
paddle.seed(42)
paddle.jit.ignore_module([configuration_utils])
if args.model == "llava":
    from paddleformers.transformers.llavaonevision1_5.configuration import (
        Llavaonevision1_5Config,
    )

    config = Llavaonevision1_5Config.from_pretrained(str(args.source))
else:
    config = AutoConfig.from_pretrained(str(args.source))
config._attn_implementation = "eager"
config.fuse_rms_norm = False
config.use_cache = False
if args.model == "llava":
    from paddleformers.transformers.llavaonevision1_5.modeling import (
        LLaVAOneVision1_5ForConditionalGeneration,
    )

    model_class = LLaVAOneVision1_5ForConditionalGeneration
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    config.text_config.fuse_rms_norm = False
else:
    model_class = AutoModelForCausalLM
model = model_class.from_pretrained(
    str(args.source),
    config=config,
    dtype=args.dtype,
    load_via_cpu=False,
    load_checkpoint_format="flex_checkpoint",
    convert_from_hf=True,
)
model.eval()
if args.image_input:
    with np.load(args.image_input) as archive:
        inputs = {k: paddle.to_tensor(archive[k]) for k in archive.files}
else:
    tokenizer = AutoTokenizer.from_pretrained(str(args.source))
    tokens = tokenizer(
        "Weather forecasting uses atmospheric observations and physical models to predict future weather. " * 32
    )["input_ids"][:128]
    inputs = {"input_ids": paddle.to_tensor([tokens])}


class Prefill(paddle.nn.Layer):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, batch):
        return self.backbone(**batch, use_cache=False, return_dict=False)[0]


wrapper = Prefill(model).eval()
args.output.mkdir(parents=True, exist_ok=True)
report = dict(
    model=args.model,
    source=str(args.source),
    dtype=args.dtype,
    gpu_load_strategy="native",
    cpu_offload=False,
    seed=42,
    gpu=paddle.device.cuda.get_device_name(),
    paddle=paddle.__version__,
    input_shapes={k: list(v.shape) for k, v in inputs.items()},
    input_sha256={k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in inputs.items()},
    image_included=bool(args.image_input),
    scope="complete official model; same input/device/precision; CINN backend explicit",
    compiler_capture="SOT automatic graph partition" if args.model == "llava" else "full_graph",
)
if args.model == "llava":
    from lora_compilation import CAPTURE

    report["compiler_capture"] = CAPTURE


def call(network):
    with paddle.amp.auto_cast(enable=args.dtype == "bfloat16", dtype="bfloat16"):
        return network(inputs)


def measure(network):
    for _ in range(5):
        call(network)
    paddle.device.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        last = call(network)
    paddle.device.synchronize()
    return (time.perf_counter() - start) / 20, last.astype("float32").numpy()


with paddle.no_grad():
    dynamic_seconds, reference = measure(wrapper)
    if args.model == "llava":
        from lora_compilation import compile_llava_components

        compile_llava_components(model)
        compiled = wrapper
    else:
        compiled = paddle.jit.to_static(wrapper, backend="CINN", full_graph=args.model != "llava")
    start = time.perf_counter()
    call(compiled)
    paddle.device.synchronize()
    first_call = time.perf_counter() - start
    cinn_seconds, actual = measure(compiled)
assert np.isfinite(reference).all() and np.isfinite(actual).all()
delta = actual.astype("float64") - reference.astype("float64")
relative_l2 = float(np.linalg.norm(delta) / np.linalg.norm(reference))
next_token_equal = bool(np.array_equal(actual[:, -1].argmax(-1), reference[:, -1].argmax(-1)))
precision_passed = relative_l2 <= 0.01 and next_token_equal
report.update(
    dynamic_seconds=dynamic_seconds,
    cinn_seconds=cinn_seconds,
    speedup=dynamic_seconds / cinn_seconds,
    first_call_seconds=first_call,
    max_abs=float(abs(delta).max()),
    relative_l2=relative_l2,
    next_token_equal=next_token_equal,
    precision_check=dict(
        relative_l2_limit=0.01,
        scope="local same-precision compiler regression; not task-quality acceptance",
        passed=precision_passed,
    ),
    greedy_tokens_equal=bool(np.array_equal(actual.argmax(-1), reference.argmax(-1))),
    state="complete" if precision_passed else "precision_failed",
)
np.savez(args.output / "outputs.npz", dynamic=reference, cinn=actual)
(args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
if not precision_passed:
    raise SystemExit("CINN inference numerical check failed; outputs and timings preserved for diagnosis")
