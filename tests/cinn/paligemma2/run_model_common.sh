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
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the depth-reduced PaliGemma2 checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the prepared fixed image-text sample}"
export CHECKPOINT_DIR DATA_DIR
MODE=${MODE:-dynamic}
TASK=${TASK:-all}
case "$MODE" in dynamic|cinn) ;; *) echo 'MODE must be dynamic or cinn' >&2; exit 2 ;; esac
case "$TASK" in train|infer|all) ;; *) echo 'TASK must be train, infer or all' >&2; exit 2 ;; esac
PYTHON_BIN=${PYTHON_BIN:-python}
GPU_ID=${GPU_ID:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID
if [[ -z ${FORCE_GPU:-} ]]; then
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_ID" 2>/dev/null | head -1 || true)
    if [[ ${used:-} =~ ^[0-9]+$ ]] && (( used > 10000 )); then
        echo "GPU $GPU_ID reports ${used} MiB in use; pass FORCE_GPU=1 to override" >&2
        exit 5
    fi
fi
if [[ -n ${RESUME:-} ]]; then
    echo 'Resume is not supported: each comparison starts from the reduced checkpoint.' >&2
    exit 2
fi
output_root=${RESULTS_DIR:-$here/results}
mkdir -p "$output_root"
run_task() {
    local task=$1
    local output="$output_root/$MODE-$task"
    [[ ! -e "$output" ]] || { echo "Refusing to overwrite $output" >&2; exit 3; }
    local args=(--mode "$MODE" --task "$task" --output "$output"
        --checkpoint-dir "$CHECKPOINT_DIR" --data-dir "$DATA_DIR"
        --warmup "${WARMUP:-50}"
        --fuse-parallel-matmul "${CINN_FUSE_PARALLEL_MATMUL:-off}")
    if [[ "$task" = infer ]]; then
        args+=(--steps "${INFER_STEPS:-150}")
    else
        args+=(--steps "${STEPS:-300}")
    fi
    "$PYTHON_BIN" "$here/run_model.py" "${args[@]}" 2>&1 | tee "$output.log"
    if [[ "$MODE" = cinn ]]; then
        grep -q 'Compiling subgraph with CINN backend' "$output.log" || { echo 'Missing CINN compile marker' >&2; exit 4; }
    elif grep -q 'Compiling subgraph with CINN backend' "$output.log"; then
        echo 'Unexpected CINN compilation in the dynamic baseline' >&2
        exit 4
    fi
}
if [[ "$TASK" = all ]]; then run_task train; run_task infer; else run_task "$TASK"; fi
