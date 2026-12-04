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

import copy
import hashlib
import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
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
        self.assertEqual(args.fuse_parallel_matmul, "off")
        self.assertEqual(runner["parse_args"](argv + ["--fuse-parallel-matmul", "on"]).fuse_parallel_matmul, "on")
        with self.assertRaises(SystemExit):
            runner["parse_args"](argv + ["--steps", "20", "--warmup", "50"])

    def test_image_sizes_remain_host_metadata(self):
        sample = [np.array([index], dtype="int64") for index in range(5)]
        sample[3] = np.array([[224, 224], [112, 224]], dtype="int64")
        copied = []

        def to_tensor(value):
            copied.append(value)
            return value.copy()

        prepared = runner["prepare_device_sample"](sample, to_tensor)
        self.assertEqual(prepared[3], ((224, 224), (112, 224)))
        self.assertEqual(len(copied), 4)
        self.assertTrue(all(value is not sample[3] for value in copied))
        for original, value in zip(sample, prepared):
            np.testing.assert_array_equal(original, value)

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

    def test_suite_defaults_to_one_round(self):
        self.assertEqual(suite["parse_args"](["--output", "unused"]).repeats, 1)
        self.assertEqual(suite["parse_args"](["--output", "unused", "--repeats", "3"]).repeats, 3)

    def test_shift_predicts_next_token_and_masks_last(self):
        ids = np.array([[10, 7, 8, 21, 22, 2]], dtype=np.int64)
        labels = np.array([[-100, -100, -100, 21, 22, 2]], dtype=np.int64)
        np.testing.assert_array_equal(utils["shift_labels"](ids, labels), [[-100, -100, 21, 22, 2, -100]])

    def test_invalid_labels_rejected(self):
        with self.assertRaises(ValueError):
            utils["shift_labels"](np.array([[1, 2]]), np.array([[1, 3]]))
        with self.assertRaises(ValueError):
            utils["shift_labels"](np.array([[1, 2]]), np.array([[-100, -100]]))

    def test_missing_effective_padding_config_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "effective model config"):
            utils["prepare_inputs"](None, None, {"text_config": {}}, None)

    def test_width_changes_rejected(self):
        config = {
            "text_config": dict(
                hidden_size=5120,
                intermediate_size=32768,
                vocab_size=131072,
                num_hidden_layers=1,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
            ),
            "vision_config": dict(
                hidden_size=1024,
                intermediate_size=4096,
                num_hidden_layers=1,
                num_attention_heads=16,
                image_size=1540,
                patch_size=14,
            ),
            "image_token_index": 10,
            "vision_feature_layer": -1,
            "spatial_merge_size": 2,
            "tie_word_embeddings": False,
        }
        utils["validate_config"](config)
        for section in ("text_config", "vision_config"):
            changed = copy.deepcopy(config)
            changed[section]["hidden_size"] //= 2
            with self.subTest(section=section), self.assertRaises(ValueError):
                utils["validate_config"](changed)

    def test_manifest_contains_only_initial_weight(self):
        entries = json.loads((ROOT / "asset_manifest.json").read_text())
        weights = [v["file"] for v in entries if v["file"].endswith(".pdparams")]
        self.assertEqual(weights, ["initial.pdparams"])
        self.assertTrue(all("sha256" in v and "bytes" in v for v in entries))

    def test_download_verified_and_reusable_without_network(self):
        payload = b"known initial checkpoint"
        spec = dict(url="https://example.invalid/file", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "initial.pdparams"
            result = downloads["fetch"](spec, path, lambda *a, **kw: Response(payload))
            self.assertEqual(result, "downloaded_verified")
            self.assertEqual(path.read_bytes(), payload)
            result = downloads["fetch"](spec, path, lambda *a, **kw: self.fail("unexpected download"))
            self.assertEqual(result, "existing_verified")

    def test_bad_download_not_published(self):
        for payload, expected_size, expected_hash in [
            (b"abc", 2, hashlib.sha256(b"ab").hexdigest()),
            (b"abc", 4, hashlib.sha256(b"abcd").hexdigest()),
            (b"abc", 3, hashlib.sha256(b"bad").hexdigest()),
        ]:
            with self.subTest(size=expected_size), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "initial.pdparams"
                spec = dict(url="https://example.invalid/file", bytes=expected_size, sha256=expected_hash)
                with self.assertRaises(ValueError):
                    downloads["fetch"](spec, path, lambda *a, **kw: Response(payload))
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_existing_bad_file_and_symlink_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "initial.pdparams"
            path.write_bytes(b"bad")
            spec = dict(url="https://example.invalid/file", bytes=2, sha256="no")
            with self.assertRaises(ValueError):
                downloads["fetch"](spec, path)
            self.assertEqual(path.read_bytes(), b"bad")
            link = Path(directory) / "link"
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                downloads["fetch"](spec, link)

    def test_partial_http_response_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            response = Response(b"abc")
            response.status = 206
            spec = dict(url="https://example.invalid/file", bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())
            with self.assertRaises(ValueError):
                downloads["fetch"](spec, Path(directory) / "weight", lambda *a, **kw: response)


if __name__ == "__main__":
    unittest.main()
