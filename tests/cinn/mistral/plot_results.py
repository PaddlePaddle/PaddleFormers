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

"""Plot unsmoothed paired loss curves and their absolute difference."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Paired run directory containing dynamic/ and cinn/")
    parser.add_argument("--destination", type=Path, help="Plot destination; defaults to the run directory")
    args = parser.parse_args()
    destination = args.destination or args.output
    destination.mkdir(parents=True, exist_ok=True)
    reports = {name: json.loads((args.output / name / "result.json").read_text()) for name in ("dynamic", "cinn")}
    losses = {name: np.asarray(report["losses"]) for name, report in reports.items()}
    if not len(losses["dynamic"]) or losses["dynamic"].shape != losses["cinn"].shape:
        parser.error("Both backends must have the same nonempty loss sequence")
    steps = np.arange(1, len(losses["dynamic"]) + 1)
    for name in ("dynamic", "cinn"):
        plt.plot(steps, losses[name], label=name)
    plt.xlabel("Optimizer step")
    plt.ylabel("Raw loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination / "loss_comparison.png", dpi=150)
    plt.close()
    plt.plot(steps, np.abs(losses["dynamic"] - losses["cinn"]))
    plt.xlabel("Optimizer step")
    plt.ylabel("Absolute loss difference")
    plt.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    plt.tight_layout()
    plt.savefig(destination / "loss_diff.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
