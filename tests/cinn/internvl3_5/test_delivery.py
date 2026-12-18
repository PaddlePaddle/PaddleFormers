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

import hashlib
import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
WEIGHT = "model.safetensors"
utils = runpy.run_path(str(ROOT / "delivery_utils.py"))
downloads = runpy.run_path(str(ROOT / "download_resources.py"))
suite = runpy.run_path(str(ROOT / "run_suite.py"))
runner = runpy.run_path(str(ROOT / "run_model.py"))


class Response(io.BytesIO):
    status = 200


class DeliveryTest(unittest.TestCase):
    def test_default_timing_and_invalid_short_run(self):
        argv = [
            "--mode",
            "dynamic",
            "--task",
            "train",
            "--output",
            "unused",
            "--checkpoint-dir",
            "unused",
            "--resource-dir",
            "unused",
        ]
        args = runner["parse_args"](argv)
        self.assertGreater(args.steps, args.warmup)
        with self.assertRaises(SystemExit):
            runner["parse_args"](argv + ["--steps", "20", "--warmup", "50"])

    def test_data_reconstruction_assets_are_shipped(self):
        self.assertTrue((ROOT / "prepare_data.py").is_file())
        selection = json.dumps(json.loads((ROOT / "image_selection.json").read_text()), indent=2).encode()
        spec = next(
            x
            for x in json.loads((ROOT / "asset_manifest.json").read_text())
            if x["file"] == "data/images_manifest.json"
        )
        self.assertEqual(len(selection), spec["bytes"])
        self.assertEqual(hashlib.sha256(selection).hexdigest(), spec["sha256"])

    def test_default_single_round(self):
        self.assertEqual(suite["parse_args"](["--output", "unused"]).repeats, 1)

    def test_next_token_labels(self):
        ids = np.array([[10, 7, 8, 21, 22, 2]])
        labels = np.array([[-100, -100, -100, 21, 22, 2]])
        np.testing.assert_array_equal(utils["shift_labels"](ids, labels), [[-100, -100, 21, 22, 2, -100]])
        with self.assertRaises(ValueError):
            utils["shift_labels"](np.array([[1, 2]]), np.array([[1, 3]]))

    def test_only_pretrained_weight_is_required(self):
        entries = json.loads((ROOT / "asset_manifest.json").read_text())
        self.assertEqual([x["file"] for x in entries if x["file"].endswith((".pdparams", ".safetensors"))], [WEIGHT])
        self.assertTrue(all("bytes" in x and "sha256" in x for x in entries))
        self.assertTrue(all("url" in x for x in entries if x["kind"] == "weight"))

    def test_token_is_host_scoped_and_not_redirected(self):
        url = "https://git.aistudio.baidu.com/api/v1/repos/owner/name/media/config.json?ref=0"
        request = downloads["build_request"](url, "secret")
        self.assertEqual(request.unredirected_hdrs, {"Authorization": "token secret"})
        self.assertNotIn("Authorization", request.headers)
        for other in ("https://example.invalid/config.json", url.replace("https://", "http://")):
            self.assertFalse(downloads["build_request"](other, "secret").unredirected_hdrs)
        self.assertFalse(downloads["build_request"](url).unredirected_hdrs)

    def test_download_verified_and_bad_existing_file_preserved(self):
        payload = b"shared pretrained checkpoint"
        spec = dict(url="https://example.invalid/test", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / WEIGHT
            self.assertEqual(downloads["fetch"](spec, path, lambda *a, **k: Response(payload)), "downloaded_verified")
            self.assertEqual(
                downloads["fetch"](spec, path, lambda *a, **k: self.fail("unexpected download")), "existing_verified"
            )
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                downloads["fetch"](spec, path)
            self.assertEqual(path.read_bytes(), b"bad")

    def test_truncated_download_is_not_installed(self):
        spec = dict(url="https://example.invalid/test", bytes=99, sha256="wrong")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / WEIGHT
            with self.assertRaises(ValueError):
                downloads["fetch"](spec, path, lambda *a, **k: Response(b"short"))
            self.assertEqual(list(Path(directory).iterdir()), [])
