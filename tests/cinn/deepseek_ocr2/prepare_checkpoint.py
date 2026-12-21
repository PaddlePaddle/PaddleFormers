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

"""Create the shared random initial checkpoint once; never save trained weights."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resource-dir", type=Path, required=True)
    parser.add_argument("--device", default="gpu:0")
    args = parser.parse_args()
    import paddle
    from delivery_utils import parameter_hash, sha256_file
    from model_adapter import SEED, build_model, prepare_inputs
    from paddle.distributed import fleet

    args.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    raw = json.loads(Path(__file__).with_name("benchmark_config.json").read_text())
    paddle.set_device(args.device)
    paddle.set_default_dtype("float32")
    fleet.init(is_collective=True)
    paddle.seed(SEED)
    model = build_model(raw)
    samples, audits, input_hash = prepare_inputs(args.resource_dir)
    if any(value.dtype != paddle.float32 for value in model.parameters()):
        raise ValueError("Expected FP32 initial parameters")
    path = args.checkpoint_dir / "initial.pdparams"
    paddle.save(model.state_dict(), str(path))
    (args.checkpoint_dir / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
    receipt = dict(
        seed=SEED,
        initialization="random constructor defaults; not pretrained",
        bytes=path.stat().st_size,
        sha256=sha256_file(path),
        initial_parameter_sha256=parameter_hash(model),
        input_sha256=input_hash,
        parameters=sum(int(p.numel()) for p in model.parameters()),
        input_shapes=[list(x.shape) for x in samples[0]],
        label_audit=audits,
    )
    (args.checkpoint_dir / "creation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
