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
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to matching weights, config and tokenizer}"
mode=${MODE:-dynamic}
task=${TASK:-all}
case "$mode" in dynamic|cinn) ;; *) echo "MODE must be dynamic or cinn" >&2; exit 2 ;; esac
case "$task" in train|infer|all) ;; *) echo "TASK must be train, infer or all" >&2; exit 2 ;; esac
if [[ $# != 0 ]]; then
    echo 'Configure this entry point with environment variables; use train.sh/infer.sh for Python options.' >&2
    exit 2
fi
if [[ -n ${RESUME:-} ]]; then
    echo 'Each comparison starts from the same initial weights; RESUME is unsupported.' >&2
    exit 2
fi
export PYTHON="${PYTHON_BIN:-${PYTHON:-python}}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
results_dir=${RESULTS_DIR:-$repo_root/output/cinn/minicpm3}
common_args=()
case "${NATIVE_PADDLE:-0}" in
    0) ;;
    1) common_args+=(--native-paddle) ;;
    *) echo 'NATIVE_PADDLE must be 0 or 1' >&2; exit 2 ;;
esac
if [[ "$task" == train || "$task" == all ]]; then
    : "${TRAIN_PARQUET:?Set TRAIN_PARQUET to the official GSM8K main/train parquet}"
    train_dir="$results_dir/train"
    if [[ -e "$train_dir/${mode}_rank0.jsonl" || -e "${train_dir}_${mode}_launch" ]]; then
        echo "Refusing to overwrite existing $mode training evidence" >&2
        exit 3
    fi
    OUTPUT_DIR="$train_dir" bash "$script_dir/train.sh" "$mode" \
        --steps "${STEPS:-300}" "${common_args[@]}"
fi
if [[ "$task" == infer || "$task" == all ]]; then
    CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" bash "$script_dir/infer.sh" \
        --mode "$mode" --output "$results_dir/infer" --seq-len "${SEQ_LEN:-128}" \
        --runs "${INFER_RUNS:-5}" --warmup "${WARMUP:-2}" "${common_args[@]}"
fi
