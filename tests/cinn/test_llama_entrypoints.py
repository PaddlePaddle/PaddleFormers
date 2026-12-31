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

"""CPU-only launcher/checksum contracts; these do not execute model kernels."""

import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.cinn.llama_assets import HASH_CHUNK_BYTES
from tests.cinn.llama_assets import main as verify_assets
from tests.cinn.llama_cli import parse_args

ROOT = Path(__file__).parent.resolve()
MODELS = ("llama4", "llama_guard4")


class LlamaEntrypointTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = {"PATH": os.environ["PATH"]}
        self.env.update(
            CINN_RESOURCE_DIR=str(self.root / "resources"),
            CHECKPOINT_DIR=str(self.root / "weights"),
            RESULTS_DIR=str(self.root / "results"),
            CALL_LOG=str(self.root / "calls.jsonl"),
        )
        Path(self.env["CINN_RESOURCE_DIR"]).mkdir()
        # Stub only the Python subprocess, leaving the real shell entrypoints
        # intact. This checks argv/environment routing, not GPU execution.
        python = self.root / "capture-python"
        python.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['CALL_LOG'], 'a') as out:\n"
            "    out.write(json.dumps({'args': sys.argv[1:], "
            "'manifest': os.environ['ASSET_MANIFEST']}) + '\\n')\n"
            "if sys.argv[1].endswith('verify_assets.py'):\n"
            "    sys.exit(int(os.environ.get('VERIFY_EXIT', '0')))\n"
            "print('Compiling subgraph with CINN backend')\n"
        )
        python.chmod(0o700)
        self.env["PYTHON_BIN"] = str(python)

    def launch(self, model, script, **overrides):
        log = Path(self.env["CALL_LOG"])
        log.write_text("")
        result = subprocess.run(
            ["bash", str(ROOT / model / script)],
            env={**self.env, **overrides},
            capture_output=True,
            text=True,
            timeout=30,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        return result, calls

    def test_default_delivery_settings_in_both_modes(self):
        for model in MODELS:
            for script, mode in (("run_model.sh", "dynamic"), ("run_model_cinn.sh", "cinn")):
                with self.subTest(model=model, mode=mode):
                    result, calls = self.launch(model, script)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(len(calls), 3)
                    self.assertTrue(calls[0]["args"][0].endswith("verify_assets.py"))
                    for call in calls:
                        self.assertEqual(call["manifest"], str(ROOT / model / "asset_manifest_original_width.json"))
                        args = call["args"]
                        self.assertEqual(args[args.index("--resource-dir") + 1], self.env["CINN_RESOURCE_DIR"])
                    for call, task in zip(calls[1:], ("train", "infer")):
                        args = call["args"]
                        self.assertEqual(args[args.index("--mode") + 1], mode)
                        self.assertEqual(args[args.index("--config") + 1], self.env["CINN_RESOURCE_DIR"] + "/assets")
                        self.assertIn("--real", args)
                        self.assertIn("--freeze-large-embeddings", args)
                        self.assertEqual("--freeze-moe" in args, model == "llama4")
                        self.assertEqual("--compile-vision" in args, model == "llama_guard4")
                        checkpoint = "initial.pdparams" if task == "train" else "inference.pdparams"
                        self.assertEqual(
                            args[args.index("--checkpoint") + 1], self.env["CHECKPOINT_DIR"] + "/" + checkpoint
                        )
                        if task == "train":
                            self.assertEqual(args[args.index("--steps") + 1], "500")
                        else:
                            self.assertEqual(args[args.index("--warmup") + 1], "2")
                            self.assertEqual(args[args.index("--iterations") + 1], "20")

    def test_explicit_overrides_and_task_aliases(self):
        for model in MODELS:
            for script, task in (("train.sh", "train"), ("infer.sh", "infer")):
                with self.subTest(model=model, task=task):
                    result, calls = self.launch(
                        model,
                        script,
                        ASSET_MANIFEST="custom.json",
                        MODEL_CONFIG="custom-assets",
                        FREEZE_LARGE_EMBEDDINGS="0",
                        FREEZE_MOE="0",
                        STEPS="37",
                        INFER_WARMUP_STEPS="3",
                        INFER_STEPS="7",
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[0]["manifest"], "custom.json")
                    args = calls[1]["args"]
                    self.assertEqual(args[args.index("--config") + 1], "custom-assets")
                    self.assertNotIn("--freeze-large-embeddings", args)
                    self.assertNotIn("--freeze-moe", args)
                    if task == "train":
                        self.assertEqual(args[args.index("--steps") + 1], "37")
                    else:
                        self.assertEqual(args[args.index("--warmup") + 1], "3")
                        self.assertEqual(args[args.index("--iterations") + 1], "7")

    def test_failed_verification_never_launches_model(self):
        for model in MODELS:
            with self.subTest(model=model):
                result, calls = self.launch(model, "run_model.sh", VERIFY_EXIT="9")
                self.assertEqual(result.returncode, 9)
                self.assertEqual(len(calls), 1)

    def test_verifier_import_and_missing_arguments(self):
        for model in MODELS:
            with self.subTest(model=model):
                with mock.patch.object(Path, "read_text", side_effect=AssertionError("Import must not read files")):
                    entry = runpy.run_path(str(ROOT / model / "verify_assets.py"))
                with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
                    entry["main"]([])
                with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
                    entry["main"]([str(self.root)])

    def test_explicit_resource_and_config_validation(self):
        for kind in ("text", "guard"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "assets").mkdir()
                (root / "data").mkdir()
                config = root / "assets/config.json"
                config.write_text('{"hidden_size": 5120}')
                data = root / ("data/gsm8k_24.jsonl" if kind == "text" else "data/images24.npz")
                data.touch()
                argv = ["--mode", "dynamic", "--output", "unused", "--real"]
                with self.assertRaises(SystemExit):
                    parse_args(kind, argv)
                argv += ["--resource-dir", str(root)]
                options = parse_args(kind, argv)
                self.assertEqual(options.kind, kind)
                self.assertEqual(options.config, config.parent)
                override = root / "override.json"
                override.write_text(config.read_text())
                self.assertEqual(parse_args(kind, argv + ["--config", str(override)]).config, override)
                override.write_text('{"hidden_size": 64}')
                with self.assertRaises(SystemExit):
                    parse_args(kind, argv + ["--config", str(override)])
                with self.assertRaises(SystemExit):
                    parse_args(kind, argv + ["--kind", kind])

    def test_config_override_is_verified_against_manifest(self):
        config = self.root / "assets/config.json"
        config.parent.mkdir()
        config.write_bytes(b'{"hidden_size":5120}')
        data = config.read_bytes()
        entry = dict(kind="asset", file="assets/config.json", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps([entry]))
        override = self.root / "override.json"
        override.write_bytes(data)
        argv = [str(self.root), "--resource-dir", str(self.root), "--config", str(override)]
        with mock.patch.dict(os.environ, {}, clear=True):
            verify_assets(manifest, argv)
            override.write_bytes(b'{"hidden_size":1024}')
            with self.assertRaisesRegex(ValueError, "Asset mismatch"):
                verify_assets(manifest, argv)

    def test_default_manifest_and_streamed_checksum(self):
        data = b"checkpoint" * 200000  # Cross the 1 MiB hash chunk boundary.
        weight = self.root / "initial.pdparams"
        weight.write_bytes(data)
        entry = {"kind": "weight", "file": weight.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for model in MODELS:
            for valid in (True, False):
                with self.subTest(model=model, valid=valid):
                    manifest = {"files": [{**entry, "sha256": entry["sha256"] if valid else "0" * 64}]}
                    reads, sizes = [], []

                    class BoundedStream(io.BytesIO):
                        def read(self, size=-1):
                            if not 0 < size <= HASH_CHUNK_BYTES:
                                raise AssertionError("Use bounded reads of at most 1 MiB")
                            chunk = super().read(size)
                            reads.append(size)
                            sizes.append(len(chunk))
                            return chunk

                    verifier = runpy.run_path(str(ROOT / model / "verify_assets.py"))["main"]
                    with mock.patch.dict(os.environ, self.env, clear=True), mock.patch.object(
                        Path, "read_text", autospec=True, return_value=json.dumps(manifest)
                    ) as read:
                        with mock.patch.object(Path, "open", return_value=BoundedStream(data)) as opened:
                            if valid:
                                verifier([str(self.root), "--resource-dir", self.env["CINN_RESOURCE_DIR"]])
                            else:
                                with self.assertRaisesRegex(ValueError, "Asset mismatch"):
                                    verifier([str(self.root), "--resource-dir", self.env["CINN_RESOURCE_DIR"]])
                        opened.assert_called_once_with("rb")
                        self.assertGreater(len(reads), 1)
                        self.assertEqual(sum(sizes), len(data))
                        read.assert_called_once_with(ROOT / model / "asset_manifest_original_width.json")


if __name__ == "__main__":
    unittest.main()
