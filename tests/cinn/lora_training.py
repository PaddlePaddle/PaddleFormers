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

"""Complete-checkpoint fixed-input LoRA CINN regression, one mode per process."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--length", type=int, default=64)
parser.add_argument("--model", choices=["minicpm", "falcon_h1", "mimo", "llava"], required=True)
parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
parser.add_argument("--image-input", type=Path)
parser.add_argument("--diagnostics", action="store_true", default=True)
args = parser.parse_args()
if args.steps < 1 or args.length < 1:
    parser.error("steps and length must be positive")
if args.model == "llava" and args.image_input is None:
    parser.error("LLaVA requires image inputs prepared with its image processor")
if (args.output / f"{args.mode}_started.json").exists():
    parser.error("This mode already has output; choose a new output directory")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import paddle

from paddleformers.peft import LoRAConfig, LoRAModel
from paddleformers.transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    configuration_utils,
)

paddle.set_device("gpu:0")
paddle.seed(42)
paddle.jit.ignore_module([configuration_utils])
args.output.mkdir(parents=True, exist_ok=True)
model_class = AutoModelForCausalLM
if args.model == "llava":
    from paddleformers.transformers.llavaonevision1_5.configuration import (
        Llavaonevision1_5Config,
    )
    from paddleformers.transformers.llavaonevision1_5.modeling import (
        LLaVAOneVision1_5ForConditionalGeneration,
    )

    config = Llavaonevision1_5Config.from_pretrained(str(args.source))
    model_class = LLaVAOneVision1_5ForConditionalGeneration
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    config.text_config.fuse_rms_norm = False
else:
    config = AutoConfig.from_pretrained(str(args.source))
config._attn_implementation = "eager"
config.fuse_rms_norm = False
config.use_cache = False
if args.image_input:
    assert args.model == "llava"
    with np.load(args.image_input) as archive:
        inputs = {key: paddle.to_tensor(archive[key]) for key in archive.files}
    full_ids = inputs["input_ids"]
    ids, labels = full_ids[:, :-1], full_ids[:, 1:].clone()
    answer_tokens = json.loads(args.image_input.with_suffix(".json").read_text())["answer_tokens"]
    labels[:, :-answer_tokens] = -100
    inputs["input_ids"] = ids
    inputs["position_ids"] = inputs["position_ids"][:, :, :-1]
else:
    tokenizer = AutoTokenizer.from_pretrained(str(args.source))
    text = "Weather forecasting uses atmospheric observations and physical models to predict future weather. " * 32
    tokens = tokenizer(text)["input_ids"][: args.length + 1]
    assert len(tokens) == args.length + 1
    ids = paddle.to_tensor([tokens[:-1]])
    labels = paddle.to_tensor([tokens[1:]])
    inputs = {"input_ids": ids}
kwargs = dict(config=config, dtype=args.dtype)
if args.model in ["minicpm", "mimo", "llava"]:
    kwargs.update(load_checkpoint_format="flex_checkpoint", convert_from_hf=True)
base = model_class.from_pretrained(str(args.source), load_via_cpu=False, **kwargs)
if getattr(config, "tie_word_embeddings", False):
    np.testing.assert_array_equal(base.lm_head.weight.numpy(), base.model.embed_tokens.weight.numpy())
if args.model == "llava":
    target_module = r"model.language_model.layers.*.self_attn.qkv_proj"
elif args.model == "mimo":
    target_module = r"model.layers.*.self_attn.qkv_proj"
else:
    target_module = r"model.layers.*.self_attn.(q_proj|v_proj)"
model = LoRAModel(base, LoRAConfig(r=8, lora_alpha=16, dtype=args.dtype, target_modules=[target_module]))
model.mark_only_lora_as_trainable()
model.train()
trainable = [p for p in model.parameters() if not p.stop_gradient]
assert trainable, "No LoRA targets matched the complete model"
first = [p.numpy().copy() for p in trainable]
diagnostics = None
if args.diagnostics:
    from lora_diagnostics import TrainingDiagnostics

    diagnostics = TrainingDiagnostics(model, trainable, args.output, args.mode)
if args.mode == "cinn":
    if args.model == "llava":
        from lora_compilation import compile_llava_components

        compile_llava_components(base)
    else:
        model = paddle.jit.to_static(model, backend="CINN", full_graph=args.model != "llava")
optimizer = paddle.optimizer.Adam(learning_rate=1e-5, parameters=trainable)
metadata = dict(
    model=args.model,
    source=str(args.source),
    mode=args.mode,
    gpu_load_strategy="native",
    cpu_offload=False,
    seed=42,
    learning_rate=1e-5,
    dtype=args.dtype,
    seq_len=ids.shape[1],
    batch_size=1,
    lora_rank=8,
    steps=args.steps,
    warmup=5,
    gpu=paddle.device.cuda.get_device_name(),
    paddle=paddle.__version__,
    dataset_convergence=False,
    compiler_environment={k: v for k, v in os.environ.items() if k.startswith("FLAGS_cinn")},
    compiler_capture="SOT automatic graph partition" if args.model == "llava" else "full_graph",
    input_sha256=hashlib.sha256(
        b"".join(value.numpy().tobytes() for value in inputs.values()) + labels.numpy().tobytes()
    ).hexdigest(),
    input_shapes={key: list(value.shape) for key, value in inputs.items()},
    image_included=bool(args.image_input),
    scope="complete official model; fixed real text; q/v LoRA; fixed-sample numerical/performance regression",
)
if args.model in ["mimo", "llava"]:
    metadata["scope"] = metadata["scope"].replace("q/v LoRA", "fused qkv LoRA")
if args.model == "llava":
    from lora_compilation import CAPTURE

    metadata["compiler_capture"] = CAPTURE
    metadata["scope"] += "; CINN boundary: " + CAPTURE
if args.image_input:
    metadata[
        "scope"
    ] += "; complete vision tower and language model; real 560x560 image; image tokens masked in caption training loss"
(args.output / f"{args.mode}_started.json").write_text(json.dumps(metadata, indent=2))
durations, losses = [], []
with (args.output / f"{args.mode}.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["step", "loss", "seconds"])
    for step in range(args.steps + 5):
        paddle.device.synchronize()
        started = time.perf_counter()
        with paddle.amp.auto_cast(enable=args.dtype == "bfloat16", dtype="bfloat16"):
            logits = model(**inputs, use_cache=False, return_dict=False)[0]
            loss = paddle.nn.functional.cross_entropy(logits.astype("float32"), labels)
        loss.backward()
        if step == 0:
            assert all(p.grad is not None and bool(paddle.isfinite(p.grad).all()) for p in trainable)
            assert any(float(p.grad.abs().max()) > 0 for p in trainable)
            if diagnostics:
                diagnostics.first_backward(trainable, logits)
        optimizer.step()
        optimizer.clear_grad()
        paddle.device.synchronize()
        elapsed = time.perf_counter() - started
        value = float(loss)
        assert np.isfinite(value)
        if diagnostics:
            diagnostics.loss(step, value)
        if step >= 5:
            durations.append(elapsed)
            losses.append(value)
            writer.writerow([step - 4, value, elapsed])
            stream.flush()
        if step % 50 == 0:
            print(args.model, args.mode, step, value, elapsed, flush=True)
assert any(not np.array_equal(old, p.numpy()) for old, p in zip(first, trainable))
metadata.update(
    seconds=float(np.mean(durations)),
    samples_per_second=1 / float(np.mean(durations)),
    first_loss=losses[0],
    final_loss=losses[-1],
    losses=losses,
    finite_gradients=True,
    adapter_updated=True,
    state="complete",
)
if diagnostics:
    metadata.update(diagnostics.finish(trainable))
(args.output / f"{args.mode}.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps({k: v for k, v in metadata.items() if k != "losses"}, indent=2), flush=True)
