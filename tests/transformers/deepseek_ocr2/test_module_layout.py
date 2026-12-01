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

import unittest

from paddleformers.transformers import AutoModel, AutoModelForConditionalGeneration
from paddleformers.transformers.deepseek_ocr2 import modeling, modeling_legacy
from paddleformers.transformers.deepseek_ocr2.configuration_legacy import (
    DeepseekOCR2Config,
)
from tests.transformers.deepseek_ocr2.test_native import native_config


class DeepseekOcr2ModuleLayoutTest(unittest.TestCase):
    def test_auto_dispatch_does_not_require_legacy_reexports(self):
        self.assertFalse(hasattr(modeling, "DeepseekOCR2Model"))
        self.assertFalse(hasattr(modeling, "load_image"))
        for config, module in ((native_config(), modeling), (DeepseekOCR2Config(), modeling_legacy)):
            for auto, suffix in (
                (AutoModel, "Model"),
                (AutoModelForConditionalGeneration, "ForConditionalGeneration"),
            ):
                prefix = "DeepseekOcr2" if module is modeling else "DeepseekOCR2"
                with self.subTest(prefix=prefix, suffix=suffix):
                    resolved = auto._get_model_class_from_config(None, None, config=config.to_dict())
                    self.assertIs(resolved, getattr(module, prefix + suffix))


if __name__ == "__main__":
    unittest.main()
