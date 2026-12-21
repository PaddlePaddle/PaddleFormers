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

"""对比动态图与 CINN 的 loss 曲线、训练/推理性能，输出结论与图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_utils import (
    diff_stats,
    load_json,
    read_latencies,
    read_losses,
    speedup,
    tail_stats,
)

HERE = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(HERE / "results"), help="RESULTS_DIR")
    parser.add_argument("--acceptance", default=str(HERE / "acceptance.json"))
    parser.add_argument("--plot", action="store_true", help="额外输出 loss 对比图")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    results = Path(args.results)
    thresholds = load_json(args.acceptance)

    dy_train_log = results / "scripts" / "train_log" / "dy.log"
    cinn_train_log = results / "scripts" / "train_log" / "cinn.log"
    dy_infer_log = results / "scripts" / "infer_log" / "dy.log"
    cinn_infer_log = results / "scripts" / "infer_log" / "cinn.log"

    summary: dict = {}
    failed = False

    # 1) loss 曲线
    if dy_train_log.is_file() and cinn_train_log.is_file():
        dy_losses = read_losses(dy_train_log)
        cinn_losses = read_losses(cinn_train_log)
        head = diff_stats(dy_losses, cinn_losses)
        tail = tail_stats(dy_losses, cinn_losses, thresholds["tail_ratio"])
        summary["loss"] = {**head, **tail}
        head_ok = head["first20_max_rel"] <= thresholds["first20_rel_atol"] or (
            head["first20_max_abs"] <= thresholds["first20_abs_floor"]
        )
        tail_ok = tail["tail_relative"] <= thresholds["tail_relative"] or (
            tail["tail_mean_abs"] <= thresholds["tail_mae_absolute_floor"]
        )
        summary["loss"]["first20_pass"] = head_ok
        summary["loss"]["tail_pass"] = tail_ok
        failed = failed or not (head_ok and tail_ok)
    else:
        summary["loss"] = {"skipped": "train logs not found"}

    # 2) 训练性能
    dy_train = results / "dynamic-train" / "run.json"
    cinn_train = results / "cinn-train" / "run.json"
    if dy_train.is_file() and cinn_train.is_file():
        dy = load_json(dy_train)["step_time_ms_mean"]
        cinn = load_json(cinn_train)["step_time_ms_mean"]
        ratio = speedup(dy, cinn)
        summary["train_speedup"] = {
            "dynamic_step_time_ms": dy,
            "cinn_step_time_ms": cinn,
            "speedup": ratio,
            "pass": ratio >= thresholds["min_speedup"],
        }
        failed = failed or ratio < thresholds["min_speedup"]
    else:
        summary["train_speedup"] = {"skipped": "run.json not found"}

    # 3) 推理性能
    dy_infer = results / "dynamic-infer" / "run.json"
    cinn_infer = results / "cinn-infer" / "run.json"
    if dy_infer.is_file() and cinn_infer.is_file():
        dy = load_json(dy_infer)["latency_ms_mean"]
        cinn = load_json(cinn_infer)["latency_ms_mean"]
        ratio = speedup(dy, cinn)
        summary["infer_speedup"] = {
            "dynamic_latency_ms": dy,
            "cinn_latency_ms": cinn,
            "speedup": ratio,
            "pass": ratio >= thresholds["min_speedup"],
        }
        failed = failed or ratio < thresholds["min_speedup"]
    else:
        summary["infer_speedup"] = {"skipped": "run.json not found"}

    # 4) 平均提升（训练 + 推理）
    speedups = [
        item["speedup"]
        for item in (summary.get("train_speedup"), summary.get("infer_speedup"))
        if isinstance(item, dict) and "speedup" in item
    ]
    if speedups:
        average = sum(speedups) / len(speedups)
        summary["average_speedup"] = {
            "value": average,
            "improvement": average - 1.0,
            "pass_min": average >= thresholds["min_speedup"],
            "pass_target": average >= thresholds["target_speedup"],
        }

    summary["overall_pass"] = not failed
    out = results / "summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nsummary written to {out}")

    if args.plot and dy_train_log.is_file() and cinn_train_log.is_file():
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed, skip plot")
            return 0 if not failed else 1
        dy_losses = read_losses(dy_train_log)
        cinn_losses = read_losses(cinn_train_log)
        plt.figure(figsize=(8, 5))
        plt.plot(range(len(dy_losses)), dy_losses, label="dynamic")
        plt.plot(range(len(cinn_losses)), cinn_losses, label="cinn")
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        plot_path = results / "loss_compare.png"
        plt.savefig(plot_path, dpi=150)
        print(f"plot written to {plot_path}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
