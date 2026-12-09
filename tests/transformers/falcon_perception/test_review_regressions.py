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

"""Regression checks for initialization, CPU normalization, and optional RLE dependencies."""
import subprocess
import sys

import numpy as np
import paddle
import pytest

from paddleformers.transformers.falcon_perception.anyup import (
    AnyUp,
    AnyUpRoPE,
    AttentionWrapper,
)
from paddleformers.transformers.falcon_perception.norm import rms_norm


@pytest.fixture(autouse=True)
def cpu_device():
    previous = paddle.get_device()
    paddle.set_device("cpu")
    yield
    paddle.set_device(previous)


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(4,), (3, 4)])
def test_cpu_rms_norm_matches_numpy(dtype, shape):
    values = paddle.to_tensor(np.linspace(-2, 2, 24).reshape(2, 3, 4), dtype=dtype)
    weight = paddle.to_tensor(np.linspace(0.5, 1.5, np.prod(shape)).reshape(shape), dtype=dtype)
    actual = rms_norm(values, shape, weight)
    x = values.astype("float64").numpy()
    w = weight.astype("float64").numpy()
    eps = np.finfo(np.float64 if dtype == "float64" else np.float32).eps
    axes = tuple(range(x.ndim - len(shape), x.ndim))
    expected = x / np.sqrt(np.mean(x**2, axis=axes, keepdims=True) + eps) * w
    expected = paddle.to_tensor(expected, dtype=dtype).astype("float64").numpy()
    assert actual.dtype == values.dtype
    np.testing.assert_allclose(actual.astype("float64").numpy(), expected, atol=1e-6, rtol=1e-6)
    assert bool(paddle.isfinite(rms_norm(paddle.zeros([2, 4]), [4])).all())


def test_anyup_initialization_is_reproducible_and_forward_is_finite():
    paddle.seed(42)
    first = AnyUpRoPE(16)
    attention = AttentionWrapper(16)
    paddle.seed(42)
    second = AnyUpRoPE(16)
    np.testing.assert_array_equal(first.freqs.numpy(), second.freqs.numpy())
    np.testing.assert_array_equal(attention.in_proj_bias.numpy(), np.zeros(48))
    assert float(paddle.abs(first.freqs).sum()) > 0
    assert float(paddle.abs(attention.in_proj_weight).sum()) > 0
    from paddleformers.transformers.falcon_perception.attention import WindowMask

    model = AnyUp(qk_dim=16, num_heads=4).eval()
    with paddle.no_grad():
        output = model(paddle.randn([1, 3, 8, 8]), paddle.randn([1, 8, 2, 2]), WindowMask(8, 8, 2, 2))
    assert output.shape == [1, 8, 8, 8]
    assert bool(paddle.isfinite(output).all())


def test_model_import_does_not_require_pycocotools():
    code = """
import importlib.abc
import sys
class BlockCoco(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'pycocotools' or fullname.startswith('pycocotools.'):
            raise ModuleNotFoundError('Blocked optional dependency')
sys.meta_path.insert(0, BlockCoco())
import paddle
from paddleformers.transformers import FalconPerceptionForSegmentation
assert 'pycocotools' not in sys.modules
try:
    FalconPerceptionForSegmentation._mask_to_coco_rle(paddle.ones([1, 2, 2], dtype='bool'))
except ImportError as error:
    assert 'pip install pycocotools' in str(error)
else:
    raise AssertionError('Expected actionable optional dependency error')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_tokenizer_is_local_only_and_disables_remote_code(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from paddleformers.transformers import FalconPerceptionForSegmentation
    from paddleformers.transformers.falcon_perception.modeling import AutoTokenizer
    from tests.transformers.falcon_perception.test_auto import tiny_config

    calls = []
    tokenizer = SimpleNamespace(special_tokens_map={})

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return tokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    model = FalconPerceptionForSegmentation(tiny_config())
    model.config._name_or_path = str(tmp_path)
    assert model._get_tokenizer() is tokenizer
    assert model._get_tokenizer() is tokenizer
    assert calls == [(str(tmp_path), {"local_files_only": True, "trust_remote_code": False})]
    del model._tokenizer
    model.config._name_or_path = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="local model directory"):
        model._get_tokenizer()
    assert len(calls) == 1


@pytest.mark.parametrize("case", ["pad", "tokens", "pixels", "count"])
def test_spatial_positions_reject_invalid_inputs(case):
    from paddleformers.transformers import FalconPerceptionConfig
    from paddleformers.transformers.falcon_perception.processing import get_pos_thw

    config = FalconPerceptionConfig()
    tokens = paddle.full([1, 1], config.img_id, dtype="int64")
    pixels = paddle.ones([1, 1, 16, 16], dtype="int64")
    pad = 0
    if case == "pad":
        pad = None
    elif case == "tokens":
        tokens = tokens.flatten()
    elif case == "pixels":
        pixels = pixels.squeeze(0)
    else:
        tokens = paddle.full([1, 2], config.img_id, dtype="int64")
    with pytest.raises(ValueError):
        get_pos_thw(tokens, pixels, config, 16, pad_token_id=pad)


def test_image_processor_round_trip_uses_paddle_base(tmp_path):
    from paddleformers.transformers.falcon_perception import (
        FalconPerceptionImageProcessor,
    )
    from paddleformers.transformers.image_processing_utils import BaseImageProcessor

    processor = FalconPerceptionImageProcessor(16, 1, do_resize=False)
    assert isinstance(processor, BaseImageProcessor)
    processor.save_pretrained(str(tmp_path))
    restored = FalconPerceptionImageProcessor.from_pretrained(str(tmp_path))
    image = np.zeros([8, 12, 3], dtype="uint8")
    np.testing.assert_array_equal(processor.preprocess([image])[0], restored.preprocess([image])[0])


def test_missing_falcon_dependencies_do_not_break_other_models():
    code = """
import importlib.abc
import sys
import paddle
class BlockFalconExtras(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'einops', 'pycocotools'}:
            raise ModuleNotFoundError('Blocked optional dependency', name=fullname)
for name in list(sys.modules):
    if name.split('.')[0] in {'einops', 'pycocotools'}:
        del sys.modules[name]
sys.meta_path.insert(0, BlockFalconExtras())
from paddleformers.transformers import AutoModel, LlamaConfig, LlamaModel
from paddleformers.transformers import FalconPerceptionConfig, FalconPerceptionForSegmentation
from paddleformers.transformers.falcon_perception.anyup import AnyUp
from paddleformers.transformers.falcon_perception.processing import _compute_image_spatial_positions
config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
    max_position_embeddings=32, architectures=['LlamaModel'])
assert isinstance(AutoModel.from_config(config), LlamaModel)
for build in (
    lambda: FalconPerceptionForSegmentation(FalconPerceptionConfig()),
    lambda: AnyUp(),
    lambda: _compute_image_spatial_positions(paddle.ones([1,16,16]),16),
):
    try:
        build()
    except ImportError as error:
        assert 'pip install' in str(error) and 'einops' in str(error)
    else:
        raise AssertionError('Missing Falcon dependency must be actionable')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_logit_comparison_does_not_require_mask_extras():
    from pathlib import Path

    code = """
import importlib.abc
import importlib.util
import sys
import numpy as np
class BlockMaskExtras(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pycocotools', 'scipy'}:
            raise ModuleNotFoundError('Blocked optional dependency', name=fullname)
sys.meta_path.insert(0, BlockMaskExtras())
spec = importlib.util.spec_from_file_location('comparison_without_mask_extras', sys.argv[1])
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)
assert comparison.metrics(np.zeros([2]), np.zeros([2]))['max_abs'] == 0.0
assert comparison.compare_predictions([], [], 0.99, 0)['passed']
try:
    comparison.compare_predictions([{}], [{}], 0.99, 0)
except ImportError as error:
    assert 'pip install -r tests/transformers/falcon_perception/requirements.txt' in str(error)
else:
    raise AssertionError('Missing comparison dependency must be actionable')
"""
    script = Path(__file__).with_name("reference_comparison.py")
    result = subprocess.run([sys.executable, "-c", code, str(script)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
