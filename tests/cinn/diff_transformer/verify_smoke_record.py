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

"""Verify a passed smoke record matches the current model, weights, data and tolerances.

Used by the formal-only pipeline entry (FORMAL_ONLY=1) to prove the recorded smoke run
belongs to the exact same checkout, assets and thresholds before skipping smoke.
CPU-only: hashing and git metadata checks, no Paddle import, no GPU access.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ASSETS = REPO.parent / "assets"

sys.path.insert(0, str(HERE))

from compare_results import TOLERANCES  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_smoke_record(smoke_dir):
    comparison_path = smoke_dir / "comparison.json"
    require(comparison_path.is_file(), f"Missing smoke comparison: {comparison_path}")
    comparison = read_json(comparison_path)
    require(comparison.get("stage") == "smoke", "comparison.json is not a smoke record")
    checks = comparison.get("checks", {})
    require(bool(checks) and all(checks.values()), "Smoke comparison has failed or missing checks")
    require(comparison.get("tolerances") == TOLERANCES, "Tolerances changed since the smoke run")
    for mode in ["dynamic", "cinn"]:
        require((smoke_dir / f"{mode}-train" / "run.json").is_file(), f"Missing smoke run metadata: {mode}-train")
        require(
            (smoke_dir / f"{mode}-train" / "completed.json").is_file(),
            f"Missing smoke completion record: {mode}-train",
        )
    return read_json(smoke_dir / "dynamic-train" / "run.json")


def verify_current_consistency(run):
    manifest = read_json(HERE / "asset_manifest.json")
    model_dir = ASSETS / "weights" / "reduced"
    data_dir = ASSETS / "datasets"
    require(
        sha256_file(HERE / "asset_manifest.json") == run["asset_manifest_sha256"],
        "Asset manifest changed since the smoke run",
    )
    for group, base in (("model", model_dir), ("data", data_dir)):
        for name in manifest[group]:
            resource = base / name
            require(resource.is_file(), f"Missing asset: {resource}")
            require(sha256_file(resource) == run[f"{group}_files"][name], f"Asset changed since the smoke run: {name}")
    require(sha256_file(model_dir / "config.json") == run["config_sha256"], "Model config changed since the smoke run")
    require(
        sha256_file(model_dir / "manifest.json") == run["param_manifest_sha256"],
        "Parameter manifest changed since the smoke run",
    )
    sources = {
        str(path.relative_to(REPO)): sha256_file(path)
        for path in sorted((REPO / "paddleformers/transformers/diff_transformer").glob("*.py"))
    }
    require(sources == run["model_source"], "Model source changed since the smoke run")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    require(head == run["repo_head"], "Repository HEAD changed since the smoke run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-dir", type=Path, required=True, help="Passed smoke run directory, e.g. experiments/smoke/<id>"
    )
    args = parser.parse_args()
    smoke_dir = args.smoke_dir.resolve()
    run = verify_smoke_record(smoke_dir)
    verify_current_consistency(run)
    print("SMOKE_RECORD_VERIFIED", smoke_dir)


if __name__ == "__main__":
    main()
