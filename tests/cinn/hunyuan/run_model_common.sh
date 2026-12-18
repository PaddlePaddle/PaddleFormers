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
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL_PATH:?Set MODEL_PATH to the Hunyuan-Dense-V1-0.5B-Instruct directory}"
export PYTHON_BIN=${PYTHON_BIN:-python}
export RESULTS_DIR=${RESULTS_DIR:-"${SCRIPT_DIR}/results"}
export MODE=${MODE:?MODE must be dynamic or cinn}
export TOKENIZERS_PARALLELISM=false
TASK=${TASK:-all}
case "$MODE" in dynamic|cinn) ;; *) echo "Invalid MODE: $MODE" >&2; exit 2 ;; esac
case "$TASK" in all|train|infer) ;; *) echo "Invalid TASK: $TASK" >&2; exit 2 ;; esac
if [[ -n ${GPU_ID:-} ]]; then export CUDA_VISIBLE_DEVICES="$GPU_ID"; fi
mkdir -p "$RESULTS_DIR/scripts/train_log" "$RESULTS_DIR/scripts/infer_log"
run_task() {
    local task=$1 log
    if [[ $task == train ]]; then
        log="$RESULTS_DIR/scripts/train_log/$([[ $MODE == dynamic ]] && echo dy || echo cinn).log"
    else
        log="$RESULTS_DIR/scripts/infer_log/$([[ $MODE == dynamic ]] && echo dy || echo cinn).log"
    fi
    if [[ -e "$log" || -e "$RESULTS_DIR/$MODE-$task" ]]; then
        echo "Refusing to overwrite existing run: $log" >&2
        exit 2
    fi
    extra=()
    if [[ "${MICRO:-0}" == "1" ]]; then extra+=(--micro); fi
    "$PYTHON_BIN" -u "$SCRIPT_DIR/run_model.py" \
        --mode "$MODE" --task "$task" --model-path "$MODEL_PATH" \
        --output "$RESULTS_DIR/$MODE-$task" --steps "${STEPS:-300}" \
        --warmup "${WARMUP:-20}" --infer-warmup "${INFER_WARMUP:-5}" \
        --iterations "${ITERATIONS:-30}" --device "${DEVICE:-gpu:0}" \
        "${extra[@]}" 2>&1 | tee "$log"
    if [[ $MODE == cinn ]]; then
        grep -q "Compiling subgraph with CINN backend" "$log" || {
            echo "No CINN subgraph was compiled; check backend fallback in $log" >&2
            exit 1
        }
    fi
}
if [[ $TASK == all || $TASK == train ]]; then run_task train; fi
if [[ $TASK == all || $TASK == infer ]]; then run_task infer; fi
