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

# Run smoke then formal stages serially; any failure stops the pipeline before the next stage.
# Smoke and formal stages share RUN_ID but use disjoint output paths:
#   smoke:  experiments/smoke/$RUN_ID/$MODE-$task, logs/$task/$RUN_ID/smoke-$TAG.log
#   formal: experiments/$MODE/$RUN_ID/$task,       logs/$task/$RUN_ID/formal-$TAG.log
# Set FORMAL_ONLY=1 with SMOKE_RUN_ID to skip smoke after verifying the recorded smoke
# pass and its consistency with the current model source, weights, data and tolerances.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
SMOKE_RUN_ID=${SMOKE_RUN_ID:-$RUN_ID}
FORMAL_ONLY=${FORMAL_ONLY:-0}
GPU_ID=${GPU_ID:-0}
MIN_FREE_MIB=${MIN_FREE_MIB:-4096}
MAX_UTILIZATION=${MAX_UTILIZATION:-90}
ALLOW_BUSY_GPU=${ALLOW_BUSY_GPU:-0}
PIPELINE_DIR="$PROJECT_ROOT/logs/pipeline/$RUN_ID"
STATUS_FILE="$PIPELINE_DIR/status"

mkdir -p "$PIPELINE_DIR"
echo "$$" > "$PIPELINE_DIR/pipeline.pid"
echo "running" > "$STATUS_FILE"
cat > "$PIPELINE_DIR/command.txt" <<EOF
# Activate the Python environment with Paddle and PaddleFormers first, then:
cd $PROJECT_ROOT
RUN_ID=$RUN_ID SMOKE_RUN_ID=$SMOKE_RUN_ID FORMAL_ONLY=$FORMAL_ONLY GPU_ID=$GPU_ID nohup bash PaddleFormers/tests/cinn/diff_transformer/run_all.sh >/dev/null 2>&1 &
echo \$! > $PIPELINE_DIR/launcher.pid
EOF

finish() {
    local code=$?
    if [[ $code -eq 0 ]]; then
        echo "passed" > "$STATUS_FILE"
        if [[ -d "$PROJECT_ROOT/delivery/cinn/$RUN_ID/logs" ]]; then
            cp "$STATUS_FILE" "$PROJECT_ROOT/delivery/cinn/$RUN_ID/logs/status"
        fi
    else
        echo "failed:$code" > "$STATUS_FILE"
    fi
    exit "$code"
}
trap finish EXIT
exec > >(tee -a "$PIPELINE_DIR/pipeline.log") 2>&1

echo "RUN_ID=$RUN_ID SMOKE_RUN_ID=$SMOKE_RUN_ID FORMAL_ONLY=$FORMAL_ONLY GPU_ID=$GPU_ID PIPELINE_DIR=$PIPELINE_DIR"
if command -v nvidia-smi >/dev/null 2>&1; then
    gpu_info=$(nvidia-smi --id="$GPU_ID" --query-gpu=name,memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
    if [[ -z "$gpu_info" ]]; then
        echo "WARNING: nvidia-smi could not query GPU $GPU_ID; continuing without an idle check"
    else
        echo "GPU_INFO $gpu_info" | tee "$PIPELINE_DIR/gpu.txt"
        free_mib=$(echo "$gpu_info" | awk -F, '{gsub(/ /, "", $2); print $2}')
        utilization=$(echo "$gpu_info" | awk -F, '{gsub(/ /, "", $3); print $3}')
        if [[ "$ALLOW_BUSY_GPU" != "1" ]]; then
            if [[ "$free_mib" -lt "$MIN_FREE_MIB" ]]; then
                echo "GPU $GPU_ID has only ${free_mib} MiB free (< ${MIN_FREE_MIB} MiB); aborting" >&2
                exit 3
            fi
            if [[ "$utilization" -gt "$MAX_UTILIZATION" ]]; then
                echo "GPU $GPU_ID utilization is ${utilization}% (> ${MAX_UTILIZATION}%); aborting" >&2
                echo "Set ALLOW_BUSY_GPU=1 to override, or choose another GPU_ID" >&2
                exit 3
            fi
        fi
    fi
else
    echo "WARNING: nvidia-smi not found; continuing without an idle check"
fi

export RUN_ID SMOKE_RUN_ID FORMAL_ONLY GPU_ID PYTHON_BIN

if [[ "$FORMAL_ONLY" == "1" ]]; then
    echo "=== VERIFY SMOKE RECORD ($SMOKE_RUN_ID) ==="
    "$PYTHON_BIN" "$SCRIPT_DIR/verify_smoke_record.py" \
        --smoke-dir "$PROJECT_ROOT/experiments/smoke/$SMOKE_RUN_ID"
else
    echo "=== SMOKE dynamic ==="
    STAGE=smoke TASK=all bash "$SCRIPT_DIR/run_model.sh"
    echo "=== SMOKE cinn ==="
    STAGE=smoke TASK=all bash "$SCRIPT_DIR/run_model_cinn.sh"
    echo "=== SMOKE comparison ==="
    "$PYTHON_BIN" "$SCRIPT_DIR/compare_results.py" \
        --dynamic-train "$PROJECT_ROOT/experiments/smoke/$RUN_ID/dynamic-train" \
        --dynamic-infer "$PROJECT_ROOT/experiments/smoke/$RUN_ID/dynamic-infer" \
        --cinn-train "$PROJECT_ROOT/experiments/smoke/$RUN_ID/cinn-train" \
        --cinn-infer "$PROJECT_ROOT/experiments/smoke/$RUN_ID/cinn-infer" \
        --output "$PROJECT_ROOT/experiments/smoke/$RUN_ID/comparison.json"
fi

echo "=== FORMAL dynamic ==="
STAGE=formal TASK=all bash "$SCRIPT_DIR/run_model.sh"
echo "=== FORMAL cinn ==="
STAGE=formal TASK=all bash "$SCRIPT_DIR/run_model_cinn.sh"
echo "=== FORMAL comparison ==="
"$PYTHON_BIN" "$SCRIPT_DIR/compare_results.py" \
    --dynamic-train "$PROJECT_ROOT/experiments/dynamic/$RUN_ID/train" \
    --dynamic-infer "$PROJECT_ROOT/experiments/dynamic/$RUN_ID/infer" \
    --cinn-train "$PROJECT_ROOT/experiments/cinn/$RUN_ID/train" \
    --cinn-infer "$PROJECT_ROOT/experiments/cinn/$RUN_ID/infer" \
    --output "$PROJECT_ROOT/experiments/comparison/$RUN_ID/comparison.json"

echo "=== DELIVERY ==="
"$PYTHON_BIN" "$SCRIPT_DIR/assemble_delivery.py" \
    --comparison "$PROJECT_ROOT/experiments/comparison/$RUN_ID/comparison.json" \
    --dynamic-train "$PROJECT_ROOT/experiments/dynamic/$RUN_ID/train" \
    --dynamic-infer "$PROJECT_ROOT/experiments/dynamic/$RUN_ID/infer" \
    --cinn-train "$PROJECT_ROOT/experiments/cinn/$RUN_ID/train" \
    --cinn-infer "$PROJECT_ROOT/experiments/cinn/$RUN_ID/infer" \
    --pipeline-dir "$PIPELINE_DIR" \
    --logs-root "$PROJECT_ROOT/logs" \
    --run-id "$RUN_ID" \
    --output "$PROJECT_ROOT/delivery/cinn/$RUN_ID"

echo "PIPELINE PASSED"
echo "PIPELINE_DIR=$PIPELINE_DIR"
echo "COMPARISON=$PROJECT_ROOT/experiments/comparison/$RUN_ID/comparison.json"
echo "DELIVERY=$PROJECT_ROOT/delivery/cinn/$RUN_ID"
