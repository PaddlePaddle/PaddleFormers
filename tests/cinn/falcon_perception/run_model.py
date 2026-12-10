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

import os

os.environ["FLAGS_allow_tf32_cublas"] = "0"
os.environ["FLAGS_allow_tf32_cudnn"] = "0"
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import paddle
from checkpoint import load_model
from falcon_cinn_optimization import enable_cinn_inference
from PIL import Image, ImageOps
from pycocotools import mask as coco

p = argparse.ArgumentParser()
p.add_argument("--model-dir", type=Path, required=True)
p.add_argument("--image", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--mode", choices=["dynamic", "cinn", "compare"], default="compare")
p.add_argument("--runs", type=int, default=10)
p.add_argument("--warmup", type=int, default=3)
p.add_argument("--max-new-tokens", type=int, default=64)
args = p.parse_args()
if args.runs < 2 or args.warmup < 0 or args.max_new_tokens < 1:
    p.error("Require runs >= 2, warmup >= 0 and max-new-tokens >= 1")
root = args.output_dir.resolve()
root.mkdir(parents=True, exist_ok=True)
paddle.set_device("gpu:0")
paddle.seed(42)
model = load_model(args.model_dir, device="gpu:0")
original = (model.layers, model.itok_upsampler.cross_decode.cross_attn)
variants = {"original_eager": original} if args.mode == "compare" else {}
selected = {
    "dynamic": ["optimized_eager"],
    "cinn": ["optimized_cinn"],
    "compare": ["optimized_eager", "optimized_cinn"],
}[args.mode]
handles = {}
for mode, backend in [("optimized_eager", None), ("optimized_cinn", "CINN")]:
    if mode not in selected:
        continue
    h = enable_cinn_inference(model, backend=backend, optimize_window=True)
    variants[mode] = (model.layers, model.itok_upsampler.cross_decode.cross_attn)
    handles[mode] = h
    h.restore()


def apply(mode):
    modules = original if mode == "original_eager" else variants[mode]
    model.layers, model.itok_upsampler.cross_decode.cross_attn = modules


image = Image.open(args.image).convert("RGB")


def run(image=image, query="cat", max_dimension=512):
    with paddle.no_grad():
        return model.generate(
            image, query, min_dimension=256, max_dimension=max_dimension, max_new_tokens=args.max_new_tokens
        )[0]


def timed():
    paddle.device.synchronize()
    start = time.perf_counter()
    r = run()
    paddle.device.synchronize()
    return (time.perf_counter() - start) * 1000, r


first = {}
predictions = {}
for mode in variants:
    apply(mode)
    ms, r = timed()
    first[mode] = ms
    predictions[mode] = r
    for _ in range(args.warmup):
        timed()
    print("WARMED", mode, ms, len(r), flush=True)
results = {mode: [] for mode in variants}
names = list(variants)
for round in range(args.runs):
    order = names[round % len(names) :] + names[: round % len(names)]
    if round % 2:
        order = list(reversed(order))
    for mode in order:
        apply(mode)
        ms, r = timed()
        assert r == predictions[mode]
        results[mode].append(ms)
        print("TIMING", round, mode, ms, flush=True)
summary = {
    "method": "Same process and weights, configured warmup runs after first run; rotated/reversed mode order; synchronized wall time of full generate excluding disk IO, weight load, compile and profiler.",
    "dtype": "float32",
    "tf32": False,
    "runs": args.runs,
    "warmup": args.warmup,
    "mode": args.mode,
    "max_new_tokens": args.max_new_tokens,
    "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
    "paddle_version": paddle.__version__,
    "config": {"min_dimension": 256, "max_dimension": 512, "query": "cat", "seed": 42},
    "performance": {
        mode: {
            "latencies_ms": times,
            "mean_ms": statistics.mean(times),
            "median_ms": statistics.median(times),
            "stdev_ms": statistics.stdev(times),
            "first_ms": first[mode],
            "num_instances": len(predictions[mode]),
        }
        for mode, times in results.items()
    },
}
if "original_eager" in summary["performance"]:
    baseline = summary["performance"]["original_eager"]["mean_ms"]
    for result in summary["performance"].values():
        result.update(
            speedup_x=baseline / result["mean_ms"], latency_reduction_percent=(1 - result["mean_ms"] / baseline) * 100
        )
if args.mode == "compare":
    dynamic = summary["performance"]["optimized_eager"]["mean_ms"]
    cinn = summary["performance"]["optimized_cinn"]["mean_ms"]
    summary["compiler_comparison"] = {
        "dynamic_ms": dynamic,
        "cinn_ms": cinn,
        "speedup_x": dynamic / cinn,
        "latency_reduction_percent": (1 - cinn / dynamic) * 100,
        "scope": "Same optimized implementation; backend=None versus CINN",
    }
(root / "summary.json").write_text(json.dumps(summary, indent=2))
for mode, pred in predictions.items():
    (root / (mode + "-predictions.json")).write_text(json.dumps(pred, indent=2))


# Compare the first 20 prefill positions plus every decode logit, every sampled
# token, every box and every final mask. These instrumented calls are not timed.
def capture(case):
    old = model.forward
    calls = [0]
    tokens = []
    logits = []

    def forward(*a, **kw):
        if calls[0]:
            tokens.extend(kw["tokens"].numpy()[0].tolist())
        r = old(*a, **kw)
        arr = r[0].numpy()
        logits.append(arr[:, :20].copy() if calls[0] == 0 else arr.copy())
        calls[0] += 1
        return r

    model.forward = forward
    try:
        r = run(*case)
    finally:
        model.forward = old
    return {"tokens": tokens, "predictions": r, "logits": logits}


def decode(mask):
    return coco.decode({"size": mask["size"], "counts": mask["counts"].encode()}).astype(bool)


def compare(a, b):
    assert len(a["logits"]) == len(b["logits"])
    pre = np.abs(a["logits"][0].astype("float64") - b["logits"][0].astype("float64"))
    dd = [np.abs(x.astype("float64") - y.astype("float64")) for x, y in zip(a["logits"][1:], b["logits"][1:])]
    ious = []
    for x, y in zip(a["predictions"], b["predictions"]):
        m, n = decode(x["mask_rle"]), decode(y["mask_rle"])
        union = int((m | n).sum())
        ious.append(float((m & n).sum() / union) if union else 1.0)
    n = len(a["predictions"])
    samecount = n == len(b["predictions"])
    geom = samecount and all(
        x["xy"] == y["xy"] and x["hw"] == y["hw"] for x, y in zip(a["predictions"], b["predictions"])
    )
    finite = all(np.isfinite(x).all() for x in b["logits"])
    result = {
        "first20_max_abs": float(pre.max()),
        "first20_mean_abs": float(pre.mean()),
        "decode_max_abs": max((float(x.max()) for x in dd), default=0.0),
        "decode_mean_abs": float(sum(x.sum() for x in dd) / sum(x.size for x in dd)) if dd else 0.0,
        "tokens_identical": a["tokens"] == b["tokens"],
        "generated_tokens": b["tokens"],
        "num_instances": len(b["predictions"]),
        "count_identical": samecount,
        "geometry_identical": geom,
        "masks_iou": ious,
        "finite": bool(finite),
    }
    result["passed"] = (
        finite
        and pre.max() <= 0.01
        and result["decode_max_abs"] <= 0.01
        and result["tokens_identical"]
        and samecount
        and geom
        and all(x >= 0.99 for x in ious)
    )
    return result


cases = {
    "four_cats": (image, "cat", 512),
    "flipped_cats": (ImageOps.mirror(image), "cat", 512),
    "dog_query": (image, "dog", 512),
    "smaller_image": (image, "cat", 384),
}
validation = {}
for name, case in cases.items():
    apply("original_eager")
    reference = capture(case)
    validation[name] = {}
    for mode in selected:
        apply(mode)
        actual = capture(case)
        result = compare(reference, actual)
        validation[name][mode] = result
        print("ACCURACY", name, mode, json.dumps(result), flush=True)
        assert result["passed"], (name, mode, result)
summary["validation"] = validation
(root / "summary.json").write_text(json.dumps(summary, indent=2))
# Verify restore removes the installed paths, rather than leaving a global patch.
apply("original_eager")
restored = run()
if "original_eager" in predictions:
    assert restored == predictions["original_eager"]
else:
    assert restored == predictions[selected[0]]
summary["restore_passed"] = True
summary["profile"] = {
    "collected": False,
    "reason": "Profiler is separate from performance and accuracy acceptance. See dated reference traces in model space.",
}
apply("original_eager")
(root / "summary.json").write_text(json.dumps(summary, indent=2))
print("FINAL_SUCCESS", json.dumps(summary["performance"]), flush=True)
