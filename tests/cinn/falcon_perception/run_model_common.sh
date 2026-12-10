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
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${PADDLEFORMERS_REPO:-$(cd -- "$SCRIPT_DIR/../../.." && pwd)}"
: "${MODEL_PATH:?Set MODEL_PATH to the downloaded Falcon-Perception Paddle weights}"
MODE=${MODE:-dynamic}
TASK=${TASK:-infer}
case "$MODE" in dynamic|cinn) ;; *) echo 'MODE must be dynamic or cinn' >&2; exit 2 ;; esac
if [[ "$TASK" != infer ]]; then
    echo 'Falcon-Perception provides inference only; set TASK=infer.' >&2
    exit 2
fi
PYTHON_BIN=${PYTHON_BIN:-python}
RESULTS_DIR=${RESULTS_DIR:-"$SCRIPT_DIR/results"}
IMAGE_PATH=${IMAGE_PATH:-"$SCRIPT_DIR/assets/sample_four_cats.png"}
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export FLAGS_allow_tf32_cublas=0
export FLAGS_allow_tf32_cudnn=0
export TOKENIZERS_PARALLELISM=false
if [[ -n "${GPU_ID:-}" ]]; then export CUDA_VISIBLE_DEVICES="$GPU_ID"; fi
output="$RESULTS_DIR/$MODE-infer"
log_name=dy
if [[ "$MODE" == cinn ]]; then log_name=cinn; fi
log_file="$RESULTS_DIR/scripts/infer_log/$log_name.log"
if [[ -e "$output" || -e "$log_file" ]]; then
    echo "Refusing to overwrite $output or $log_file; use a new RESULTS_DIR." >&2
    exit 3
fi
mkdir -p "$(dirname -- "$log_file")"
"$PYTHON_BIN" -u "$SCRIPT_DIR/run_model.py" \
    --mode "$MODE" --model-dir "$MODEL_PATH" --image "$IMAGE_PATH" \
    --output-dir "$output" --runs "${ITERATIONS:-10}" \
    --warmup "${WARMUP:-3}" --max-new-tokens "${MAX_NEW_TOKENS:-64}" 2>&1 | tee "$log_file"
if [[ "$MODE" == cinn ]]; then
    grep -q 'Compiling subgraph with CINN backend' "$log_file" || {
        echo 'Missing CINN compile marker' >&2; exit 4;
    }
elif grep -q 'Compiling subgraph with CINN backend' "$log_file"; then
    echo 'Unexpected CINN compilation in the dynamic baseline' >&2
    exit 4
fi
