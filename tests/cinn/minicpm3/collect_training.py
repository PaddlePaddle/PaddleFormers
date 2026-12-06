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

"""Verify and package original MiniCPM3 rank logs without importing Paddle."""

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
from pathlib import Path


def load_run(source):
    all_rows, metadata, launch_paths = {}, {}, {}
    first = json.loads((source / "dynamic_rank0.jsonl").read_text().splitlines()[0])
    world_size, steps = first["world_size"], first["steps"]
    if world_size < 1 or steps < 1:
        raise ValueError("Non-positive world size or step count")
    for mode in ("dynamic", "cinn"):
        for rank in range(world_size):
            path = source / f"{mode}_rank{rank}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            meta, values = rows[0], rows[1:]
            if meta.get("kind") != "metadata" or meta.get("mode") != mode or meta.get("rank") != rank:
                raise ValueError(f"Incorrect metadata: {path.name}")
            common = {key: value for key, value in meta.items() if key not in ("rank", "mode")}
            expected = {key: value for key, value in first.items() if key not in ("rank", "mode")}
            if common != expected:
                raise ValueError(f"Mismatched run metadata: {path.name}")
            if [row.get("step") for row in values] != list(range(1, steps + 1)):
                raise ValueError(f"Incomplete or duplicate steps: {path.name}")
            for row in values:
                numbers = [row["loss"], row["seconds"], *row.get("micro_losses", [])]
                if not all(math.isfinite(value) for value in numbers) or row["seconds"] <= 0:
                    raise ValueError(f"Invalid loss or duration: {path.name}, step {row['step']}")
            launch = source.parent / f"{source.name}_{mode}_launch" / f"workerlog.{rank}"
            text = launch.read_text(errors="replace")
            if f"COMPUTE_COMPLETE {rank} {mode}" not in text:
                raise ValueError(f"Missing completion marker: {launch}")
            if mode == "cinn" and "Compiling subgraph with CINN backend" not in text:
                raise ValueError(f"Missing CINN compilation marker: {launch}")
            all_rows[(mode, rank)], metadata[(mode, rank)] = values, meta
            launch_paths[(mode, rank)] = launch
    return world_size, steps, all_rows, metadata, launch_paths


def collect(source, output):
    world_size, steps, rows, metadata, launch_paths = load_run(source)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="minicpm3-", dir=output.parent) as temporary:
        staged = Path(temporary) / "delivery"
        logs = staged / "scripts/train_log"
        raw = logs / "raw"
        raw.mkdir(parents=True)
        manifest, comparison = [], {}
        for mode, filename in (("dynamic", "dy.log"), ("cinn", "cinn.log")):
            meta = dict(metadata[(mode, 0)])
            meta.update(rank="all", loss_scope="arithmetic mean of rank-local microbatch means; not token weighted")
            combined = []
            for index in range(steps):
                combined.append(
                    {
                        "step": index + 1,
                        "loss": statistics.fmean(rows[(mode, rank)][index]["loss"] for rank in range(world_size)),
                        "seconds": max(rows[(mode, rank)][index]["seconds"] for rank in range(world_size)),
                    }
                )
            with (logs / filename).open("w") as handle:
                for row in [meta, *combined]:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            comparison[mode] = {
                "steps": steps,
                "all_losses_finite": True,
                "last_30_mean_loss": statistics.fmean(row["loss"] for row in combined[-30:]),
                "median_step_seconds_after_20": statistics.median(row["seconds"] for row in combined[20:])
                if steps > 20
                else None,
            }
            for rank in range(world_size):
                for original, name in [
                    (source / f"{mode}_rank{rank}.jsonl", f"{mode}_rank{rank}.jsonl"),
                    (launch_paths[(mode, rank)], f"{mode}_workerlog.{rank}"),
                ]:
                    destination = raw / name
                    shutil.copyfile(original, destination)
                    manifest.append(
                        {
                            "source": str(original.resolve()),
                            "path": str(destination.relative_to(staged)),
                            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                        }
                    )
        comparison[
            "validation_scope"
        ] = "Original artifact completeness and finite losses; no accuracy or speed acceptance asserted"
        (logs / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        (logs / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        os.replace(staged, output)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.source.resolve(), args.output_dir.resolve()), indent=2))


if __name__ == "__main__":
    main()
