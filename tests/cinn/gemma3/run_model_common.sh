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
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the downloaded Gemma3 checkpoint}"
: "${BATCHES_DIR:?Set BATCHES_DIR to the directory containing fixed-train/ and fixed-eval/}"

MODE=${MODE:-dynamic}
TASK=${TASK:-all}
PYTHON_BIN=${PYTHON_BIN:-python}
DEVICE=${DEVICE:-gpu:0}
export ASSET_MANIFEST=${ASSET_MANIFEST:-$here/asset_manifest.json}
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}

case "$MODE" in
    dynamic|cinn) ;;
    *) echo "MODE must be dynamic or cinn" >&2; exit 2 ;;
esac
case "$TASK" in
    train|infer|all) ;;
    *) echo "TASK must be train, infer, or all" >&2; exit 2 ;;
esac

read -r -a verify_data_sets <<< "${VERIFY_DATA_SETS:-fixed-train fixed-eval}"
"$PYTHON_BIN" "$here/verify_assets.py" "$CHECKPOINT_DIR" "$BATCHES_DIR" \
    --manifest "$ASSET_MANIFEST" --data-sets "${verify_data_sets[@]}"

output_root=${RESULTS_DIR:-$here/results}
mkdir -p "$output_root"

run_task() {
    local task=$1
    local output="$output_root/$MODE-$task"
    local batches
    local steps
    local warmup
    [[ ! -e "$output" ]] || { echo "Refusing to overwrite $output" >&2; exit 3; }

    if [[ "$task" = train ]]; then
        batches=${TRAIN_BATCHES:-$BATCHES_DIR/fixed-train}
        steps=${STEPS:-20}
        warmup=${WARMUP_STEPS:-2}
    else
        batches=${EVAL_BATCHES:-$BATCHES_DIR/fixed-eval}
        steps=${INFER_STEPS:-100}
        warmup=${INFER_WARMUP_STEPS:-20}
    fi

    local args=(
        --mode "$MODE"
        --task "$task"
        --checkpoint "$CHECKPOINT_DIR"
        --batches "$batches"
        --steps "$steps"
        --warmup-steps "$warmup"
        --device "$DEVICE"
        --output "$output"
    )
    if [[ "$task" = train ]]; then
        args+=(--learning-rate "${LEARNING_RATE:-1e-6}")
    fi
    "$PYTHON_BIN" "$here/run_model.py" "${args[@]}" 2>&1 | tee "$output.log"
    if [[ "$MODE" = cinn ]]; then
        grep -q "Compiling subgraph with CINN backend" "$output.log" || {
            echo "Missing CINN compile marker" >&2
            exit 4
        }
    fi
}

if [[ "$TASK" = all ]]; then
    run_task train
    run_task infer
else
    run_task "$TASK"
fi
