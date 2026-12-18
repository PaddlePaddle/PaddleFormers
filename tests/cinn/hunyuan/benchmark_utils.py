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

"""CINN 对比用的日志解析与统计工具。"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

LOSS_RE = re.compile(r"CINN_BENCH_LOSS\s+(\d+)\s+([0-9eE+\-.]+)")
INFER_RE = re.compile(r"CINN_BENCH_INFER\s+(\d+)\s+([0-9eE+\-.]+)")


def read_losses(path: str | Path) -> list[float]:
    """从日志中按 step 顺序读出 loss。"""
    rows: dict[int, float] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = LOSS_RE.search(line)
        if match:
            rows[int(match.group(1))] = float(match.group(2))
    return [rows[step] for step in sorted(rows)]


def read_latencies(path: str | Path) -> list[float]:
    rows: dict[int, float] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = INFER_RE.search(line)
        if match:
            rows[int(match.group(1))] = float(match.group(2))
    return [rows[index] for index in sorted(rows)]


def diff_stats(reference: list[float], candidate: list[float]) -> dict:
    """逐 step 计算 |candidate - reference|。"""
    length = min(len(reference), len(candidate))
    if length == 0:
        raise ValueError("No overlapping steps between the two logs")
    diffs = [abs(candidate[index] - reference[index]) for index in range(length)]
    head_diffs = diffs[: min(20, length)]
    head_rel = [
        diff / abs(reference[index]) if reference[index] else float("inf")
        for index, diff in enumerate(head_diffs)
    ]
    return {
        "steps": length,
        "first20_max_abs": max(head_diffs),
        "first20_max_rel": max(head_rel),
        "max_abs": max(diffs),
        "mean_abs": statistics.fmean(diffs),
    }


def tail_stats(reference: list[float], candidate: list[float], ratio: float = 0.1) -> dict:
    """只统计尾部 ratio 比例的步，用于看长程 loss 是否漂移。"""
    length = min(len(reference), len(candidate))
    if length == 0:
        raise ValueError("No overlapping steps between the two logs")
    count = max(1, int(length * ratio))
    diffs = [abs(candidate[index] - reference[index]) for index in range(length - count, length)]
    ref_tail = statistics.fmean(reference[length - count : length])
    return {
        "tail_steps": count,
        "tail_mean_abs": statistics.fmean(diffs),
        "tail_reference_mean_loss": ref_tail,
        "tail_relative": statistics.fmean(diffs) / abs(ref_tail) if ref_tail else float("inf"),
    }


def speedup(reference_ms: float, candidate_ms: float) -> float:
    return reference_ms / candidate_ms if candidate_ms > 0 else float("inf")


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
