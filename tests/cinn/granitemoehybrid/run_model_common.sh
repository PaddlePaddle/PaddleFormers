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

# Shared launcher. Every path is derived from this file, so the directory can be
# moved; override PROJECT_ROOT/CHECKPOINT_DIR/DATA_DIR/RESULTS_DIR when needed.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd -- "$SCRIPT_DIR/../../../.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-python}
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
MODE=${MODE:-dynamic}
TASK=${TASK:-all}
STAGE=${STAGE:-formal}
GPU_ID=${GPU_ID:-0}
MIN_FREE_MIB=${MIN_FREE_MIB:-4096}
MAX_UTILIZATION=${MAX_UTILIZATION:-90}
ALLOW_BUSY_GPU=${ALLOW_BUSY_GPU:-0}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"$PROJECT_ROOT/assets/weights/initial"}
DATA_DIR=${DATA_DIR:-"$PROJECT_ROOT/assets/datasets/gsm8k"}
RESULTS_DIR=${RESULTS_DIR:-"$PROJECT_ROOT/experiments/cinn/$RUN_ID"}

case "$MODE" in dynamic|cinn) ;; *) echo "Invalid MODE: $MODE" >&2; exit 2 ;; esac
case "$TASK" in all|train|infer) ;; *) echo "Invalid TASK: $TASK" >&2; exit 2 ;; esac
case "$STAGE" in smoke|formal) ;; *) echo "Invalid STAGE: $STAGE" >&2; exit 2 ;; esac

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

mkdir -p "$RESULTS_DIR"
export PYTHONPATH="$PROJECT_ROOT/PaddleFormers${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

if command -v nvidia-smi >/dev/null 2>&1 && [[ "$ALLOW_BUSY_GPU" != "1" ]]; then
    gpu_info=$(nvidia-smi --id="$GPU_ID" --query-gpu=name,memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
    if [[ -n "$gpu_info" ]]; then
        free_mib=$(echo "$gpu_info" | awk -F, '{gsub(/ /, "", $2); print $2}')
        utilization=$(echo "$gpu_info" | awk -F, '{gsub(/ /, "", $3); print $3}')
        if [[ "$free_mib" =~ ^[0-9]+$ && "$utilization" =~ ^[0-9]+$ ]]; then
            echo "GPU_INFO $gpu_info"
            if (( free_mib < MIN_FREE_MIB )); then
                echo "GPU $GPU_ID has only ${free_mib} MiB free (< ${MIN_FREE_MIB} MiB); aborting" >&2
                exit 3
            fi
            if (( utilization > MAX_UTILIZATION )); then
                echo "GPU $GPU_ID utilization is ${utilization}% (> ${MAX_UTILIZATION}%); aborting" >&2
                echo "Set ALLOW_BUSY_GPU=1 to override, or choose another GPU_ID" >&2
                exit 3
            fi
        else
            echo "WARNING: unparsable nvidia-smi output, skipping idle check"
        fi
    else
        echo "WARNING: nvidia-smi could not query GPU $GPU_ID, skipping idle check"
    fi
fi

run_task() {
    local task=$1
    local output="$RESULTS_DIR/$MODE-$task"
    local log="$RESULTS_DIR/$MODE-$task.log"
    if [[ -e "$output" || -e "$log" ]]; then
        echo "Refusing to overwrite existing run: $output or $log" >&2
        exit 2
    fi
    echo "=== RUN $MODE/$task STAGE=$STAGE RUN_ID=$RUN_ID ==="
    "$PYTHON_BIN" -u "$SCRIPT_DIR/run_model.py" \
        --mode "$MODE" --task "$task" \
        --checkpoint-dir "$CHECKPOINT_DIR" --data-dir "$DATA_DIR" \
        --output "$output" --device gpu:0 \
        --steps "$STEPS" --warmup "$WARMUP" \
        --infer-warmup "$INFER_WARMUP" --iterations "$ITERATIONS" \
        2>&1 | tee "$log"

    if [[ "$MODE" == "cinn" ]]; then
        local count
        count=$(grep -F "Compiling subgraph with CINN backend" "$log" | grep -vc "^GRANITE_" || true)
        if [[ "${count:-0}" -lt 1 ]]; then
            echo "Missing 'Compiling subgraph with CINN backend' evidence in $log" >&2
            exit 1
        fi
        printf '{"task": "%s", "count": %d, "pattern": "Compiling subgraph with CINN backend", "log": "%s"}\n' \
            "$task" "$count" "$log" > "$output/cinn_compile_evidence.json"
    elif grep -F "Compiling subgraph with CINN backend" "$log" | grep -qv "^GRANITE_"; then
        echo "Unexpected CINN compilation in the dynamic baseline: $log" >&2
        exit 1
    fi

    if [[ "$task" == "train" ]]; then
        local losses
        losses=$(grep -cF "GRANITE_LOSS step=" "$log" || true)
        if [[ "${losses:-0}" -ne "$STEPS" ]]; then
            echo "Expected $STEPS per-step losses, found ${losses:-0} in $log" >&2
            exit 1
        fi
    fi
}

if [[ "$TASK" == "all" || "$TASK" == "train" ]]; then
    run_task train
fi
if [[ "$TASK" == "all" || "$TASK" == "infer" ]]; then
    run_task infer
fi
echo "RESULTS_DIR=$RESULTS_DIR"
