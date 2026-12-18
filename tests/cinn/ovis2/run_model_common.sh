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
: "${MODEL_DIR:?Set MODEL_DIR to the Ovis2 checkpoint directory}"
: "${DATA_DIR:?Run prepare_data.py and set DATA_DIR}"
MODE=${MODE:-dynamic}
TASK=${TASK:-all}
case "$MODE" in dynamic) label=dy ;; cinn) label=cinn ;; *) echo "Invalid MODE: $MODE" >&2; exit 2 ;; esac
case "$TASK" in train|infer|all) ;; *) echo "Invalid TASK: $TASK" >&2; exit 2 ;; esac
PYTHON_BIN=${PYTHON_BIN:-python}
RESULTS_DIR=${RESULTS_DIR:-$here/results}
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
run_task() {
    local task=$1
    local output="$RESULTS_DIR/${task}_log/${label}"
    local logfile="$RESULTS_DIR/${task}_log/${label}.log"
    [[ ! -e "$output" && ! -e "$logfile" ]] || { echo "Output already exists: $output or $logfile" >&2; exit 2; }
    mkdir -p "$(dirname -- "$logfile")"
    "$PYTHON_BIN" -u "$here/run_model.py" --mode "$MODE" --task "$task" \
        --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --output "$output" \
        --steps "${STEPS:-500}" --warmup "${WARMUP:-20}" --iterations "${INFER_STEPS:-100}" \
        2>&1 | tee "$logfile"
    if [[ "$MODE" = cinn ]]; then
        grep -q 'Compiling subgraph with CINN backend' "$logfile" || { echo 'Missing CINN compilation marker' >&2; exit 3; }
    elif grep -q 'Compiling subgraph with CINN backend' "$logfile"; then
        echo 'Unexpected CINN compilation in the dynamic baseline' >&2
        exit 3
    fi
}
if [[ "$TASK" = all ]]; then run_task train; run_task infer; else run_task "$TASK"; fi
