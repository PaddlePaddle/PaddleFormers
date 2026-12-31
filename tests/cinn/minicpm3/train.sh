#!/usr/bin/env bash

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

set -euo pipefail
case "${1:-}" in
  dynamic|cinn) mode="$1"; shift ;;
  *) echo "Usage: MODEL_DIR=... TRAIN_PARQUET=... bash $0 dynamic|cinn [train.py options]" >&2; exit 2 ;;
esac
: "${MODEL_DIR:?Set MODEL_DIR to the original MiniCPM3-4B weights/tokenizer directory}"
: "${TRAIN_PARQUET:?Set TRAIN_PARQUET to the official GSM8K main/train parquet}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
python_bin="${PYTHON:-python}"
gpu_ids="${GPUS:-0,1,2,3,4,5,6,7}"
output_dir="${OUTPUT_DIR:-$repo_root/output/cinn/minicpm3}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
unset FLAGS_use_cinn FLAGS_prim_all
export NVIDIA_TF32_OVERRIDE=0 FLAGS_allocator_strategy=auto_growth
exec "$python_bin" -m paddle.distributed.launch \
  --log_dir "${output_dir}_${mode}_launch" --gpus "$gpu_ids" \
  --master "${MASTER:-127.0.0.1:8097}" --nnodes 1 --rank 0 --run_mode collective \
  "$script_dir/train.py" --model-dir "$MODEL_DIR" --parquet "$TRAIN_PARQUET" \
  --mode "$mode" --output-dir "$output_dir" "$@"
