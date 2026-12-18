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
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    PYTHON_BIN="$CONDA_PREFIX/bin/python"
  else
    PYTHON_BIN=python3
  fi
fi
CHECKPOINT_DIR=${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the external ShieldGemma2 checkpoint}
CINN_RESOURCE_DIR=${CINN_RESOURCE_DIR:?Set CINN_RESOURCE_DIR to the external ShieldGemma2 data root}
PADDLEFORMERS_DIR=${PADDLEFORMERS_DIR:-$(cd "$HERE/../../.." && pwd)}
MODE=${MODE:-dynamic}; TASK=${TASK:-all}; DEVICE=${DEVICE:-gpu:0}
case "$MODE" in dynamic|cinn) ;; *) exit 2;; esac
case "$TASK" in train|infer|all) ;; *) exit 2;; esac
case "$DEVICE" in cpu|gpu:0) ;; *) exit 2;; esac
GPU_INDEX=${GPU_INDEX:-0}
[[ "$GPU_INDEX" =~ ^[0-9]+$ ]] || exit 2
export GPU_INDEX SHIELD_GEMMA_GPU_INDEX="$GPU_INDEX"
OUT=${RESULTS_DIR:-${OUTPUT_DIR:-$HERE/results/$MODE-$TASK}}
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mkdir -p "$(dirname "$OUT")"
run_one() {
  local split=$1 task=$2
  local output="$OUT-$split" batch="$CINN_RESOURCE_DIR/data/docling-structure-20261201-17x14/${split}-batches"
  [[ ! -e "$output" && ! -e "${output}.log" ]] || { echo "Refusing to overwrite $output or its log" >&2; exit 3; }
  export PADDLEFORMERS_DIR PADDLEFORMERS_PROJECT="$(cd "$HERE/../../.." && pwd)"
  if [[ "$DEVICE" == cpu ]]; then export CUDA_VISIBLE_DEVICES=; else export CUDA_VISIBLE_DEVICES="$GPU_INDEX"; fi
  "$PYTHON_BIN" "$HERE/verify_assets.py" shieldgemma2 "$CHECKPOINT_DIR" "$CINN_RESOURCE_DIR"
  local args=(--source "$PADDLEFORMERS_DIR" --checkpoint "$CHECKPOINT_DIR" --batches "$batch" --task "$task" --mode "$MODE" --device "$DEVICE" --steps "${STEPS:-20}" --warmup "${WARMUP:-0}" --learning-rate "${LEARNING_RATE:-1e-6}" --label-smoothing "${LABEL_SMOOTHING:-0.1}" --output "$output")
  [[ "$task" == train ]] && args+=(--verify-gradients)
  timeout --foreground --signal=TERM --kill-after="${TIMEOUT_KILL_AFTER_S:-30}s" "${TIMEOUT_S:-7200}s" \
    "$PYTHON_BIN" -u "$HERE/run.py" "${args[@]}" 2>&1 | tee "${output}.log"
  if [[ "$MODE" == cinn ]]; then grep -q 'Compiling subgraph with CINN backend' "${output}.log"; fi
}
if [[ "$TASK" == all ]]; then run_one train train; run_one eval infer; elif [[ "$TASK" == infer ]]; then run_one eval infer; else run_one train train; fi
