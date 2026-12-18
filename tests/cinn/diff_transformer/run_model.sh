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
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)

: "${RUN_ID:?Set RUN_ID to a new experiment id}"
MODE=${MODE:-dynamic}
STAGE=${STAGE:-formal}
TASK=${TASK:-all}
GPU_ID=${GPU_ID:-0}
PYTHON_BIN=${PYTHON_BIN:-python}
MODEL_DIR=${MODEL_DIR:-"$PROJECT_ROOT/assets/weights/reduced"}
DATA_DIR=${DATA_DIR:-"$PROJECT_ROOT/assets/datasets/tiny_shakespeare"}

case "$MODE" in dynamic|cinn) ;; *) echo "Invalid MODE: $MODE" >&2; exit 2 ;; esac
case "$STAGE" in smoke|formal) ;; *) echo "Invalid STAGE: $STAGE" >&2; exit 2 ;; esac
case "$TASK" in all|train|infer) ;; *) echo "Invalid TASK: $TASK" >&2; exit 2 ;; esac

if [[ "$STAGE" == smoke ]]; then
    STEPS=${STEPS:-20}
    WARMUP=${WARMUP:-5}
    INFER_WARMUP=${INFER_WARMUP:-5}
    ITERATIONS=${ITERATIONS:-10}
else
    STEPS=${STEPS:-1000}
    WARMUP=${WARMUP:-50}
    INFER_WARMUP=${INFER_WARMUP:-50}
    ITERATIONS=${ITERATIONS:-150}
fi

if [[ "$MODE" == dynamic ]]; then
    TAG=dy
else
    TAG=cinn
fi
export CUDA_VISIBLE_DEVICES="$GPU_ID"

run_task() {
    local task=$1 output log
    if [[ "$STAGE" == smoke ]]; then
        output="$PROJECT_ROOT/experiments/smoke/$RUN_ID/$MODE-$task"
    else
        output="$PROJECT_ROOT/experiments/$MODE/$RUN_ID/$task"
    fi
    log="$PROJECT_ROOT/logs/$task/$RUN_ID/$STAGE-$TAG.log"
    mkdir -p "$(dirname "$log")" "$(dirname "$output")"
    if [[ -e "$output" || -e "$log" ]]; then
        echo "Refusing to overwrite existing run: $output or $log" >&2
        exit 2
    fi
    "$PYTHON_BIN" -u "$SCRIPT_DIR/run_model.py" \
        --mode "$MODE" --task "$task" \
        --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
        --output "$output" --steps "$STEPS" --warmup "$WARMUP" \
        --infer-warmup "$INFER_WARMUP" --iterations "$ITERATIONS" \
        --device gpu:0 2>&1 | tee "$log"
    if [[ "$MODE" == cinn ]]; then
        local count
        count=$(grep -c "cinn_runtime.jit_kernel" "$log" || true)
        if [[ "$count" -le 0 ]]; then
            echo "Missing cinn_runtime.jit_kernel evidence in $log" >&2
            exit 1
        fi
        printf '{"count": %d, "pattern": "cinn_runtime.jit_kernel", "log": "%s"}\n' "$count" "$log" \
            > "$output/cinn_jit_kernel_evidence.json"
    fi
}

if [[ "$TASK" == all || "$TASK" == train ]]; then
    run_task train
fi
if [[ "$TASK" == all || "$TASK" == infer ]]; then
    run_task infer
fi
