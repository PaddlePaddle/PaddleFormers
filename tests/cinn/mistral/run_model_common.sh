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
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$here/../../.." && pwd)"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
args=(--mode "${MODE:-both}" --task "${TASK:-all}" --steps "${STEPS:-20}"
    --profile "${PROFILE:-tiny}" --warmup "${WARMUP:-5}"
    --infer-warmup "${INFER_WARMUP:-5}" --iterations "${ITERATIONS:-30}"
    --output "${RESULTS_DIR:-$repo_root/output/cinn/mistral-reduced}")
if [[ -n ${CHECKPOINT_DIR:-} ]]; then args+=(--checkpoint-dir "$CHECKPOINT_DIR"); fi
exec "${PYTHON_BIN:-${PYTHON:-python}}" "$here/run.py" "${args[@]}" "$@"
