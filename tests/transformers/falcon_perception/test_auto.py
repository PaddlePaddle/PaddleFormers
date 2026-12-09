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

"""Exercise AutoConfig, AutoModel and standard checkpoint round trips."""
import json
import shutil

import numpy as np
import paddle
import pytest
from safetensors.numpy import save_file

from paddleformers.transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForConditionalGeneration,
    FalconPerceptionConfig,
    FalconPerceptionForSegmentation,
)

UNSUPPORTED_AUTO_CLASSES = (AutoModelForCausalLM, AutoModelForConditionalGeneration)


def tiny_config(**kwargs):
    return FalconPerceptionConfig(
        dim=16,
        n_layers=1,
        n_heads=2,
        head_dim=8,
        n_kv_heads=1,
        ffn_dim=24,
        vocab_size=300,
        max_seq_len=32,
        coord_enc_dim=8,
        coord_dec_dim=16,
        coord_out_dim=16,
        size_enc_dim=8,
        size_dec_dim=16,
        size_out_dim=16,
        do_segmentation=False,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def device():
    previous = paddle.get_device()
    paddle.set_device("cpu")
    yield
    paddle.set_device(previous)


@pytest.fixture
def hf_checkpoint(tmp_path):
    """Use HF architecture and Linear layout, including non-square weights."""
    config = tiny_config(architectures=["FalconPerceptionForSegmentation"])
    model = FalconPerceptionForSegmentation(config)
    rng = np.random.default_rng(123)
    linear = {f"{name}.weight" for name, layer in model.named_sublayers() if isinstance(layer, paddle.nn.Linear)}
    expected = {
        key: rng.normal(size=list(tensor.shape)).astype("float32") for key, tensor in model.state_dict().items()
    }
    values = {key: value.T.copy() if key in linear else value for key, value in expected.items()}
    config.save_pretrained(str(tmp_path))
    save_file(values, str(tmp_path / "model.safetensors"))
    return tmp_path, expected


def test_auto_config_and_model_type_fallback(tmp_path):
    # No architecture and no model-name hint in the path: resolve model_type.
    tiny_config().save_pretrained(str(tmp_path))
    config = AutoConfig.from_pretrained(str(tmp_path))
    assert type(config) is FalconPerceptionConfig
    assert type(FalconPerceptionForSegmentation._from_config(config)) is FalconPerceptionForSegmentation
    assert isinstance(AutoModel.from_config(config), FalconPerceptionForSegmentation)
    for auto_class in UNSUPPORTED_AUTO_CLASSES:
        with pytest.raises((AttributeError, ValueError)):
            auto_class.from_config(config)


def test_explicit_model_loads_hf_weights(hf_checkpoint):
    directory, expected = hf_checkpoint
    model = AutoModel.from_pretrained(str(directory), dtype="float32", local_files_only=True)
    assert type(model) is FalconPerceptionForSegmentation
    assert not model.training
    assert model.weight_loading_info["num_transposed"] > 0
    for key, value in model.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), expected[key])


def test_explicit_model_loads_hf_subfolder(hf_checkpoint, tmp_path):
    directory, expected = hf_checkpoint
    nested = tmp_path / "nested"
    nested.mkdir()
    for name in ("config.json", "model.safetensors"):
        shutil.copy2(directory / name, nested / name)
    config = AutoConfig.from_pretrained(str(nested))
    model = FalconPerceptionForSegmentation.from_pretrained(
        str(tmp_path), subfolder="nested", config=config, cache_dir=str(tmp_path / "cache"), local_files_only=True
    )
    assert model.weight_loading_info["source"] == str(nested)
    for key, value in model.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), expected[key])


def test_auto_ignores_original_remote_code(hf_checkpoint):
    directory, _ = hf_checkpoint
    path = directory / "config.json"
    values = json.loads(path.read_text())
    values["auto_map"] = {
        "AutoConfig": "configuration_broken.BrokenConfig",
        "AutoModelForCausalLM": "modeling_broken.BrokenModel",
    }
    path.write_text(json.dumps(values))
    for name in ("configuration_broken.py", "modeling_broken.py"):
        (directory / name).write_text('raise RuntimeError("Original HF code must not run")\n')
    assert type(AutoConfig.from_pretrained(str(directory))) is FalconPerceptionConfig
    assert type(FalconPerceptionForSegmentation.from_pretrained(str(directory))) is FalconPerceptionForSegmentation


def test_auto_from_config_dtype_restores_default():
    previous = paddle.get_default_dtype()
    try:
        paddle.set_default_dtype("float64")
        model = FalconPerceptionForSegmentation._from_config(tiny_config(), dtype="float32")
        assert model.dtype == paddle.float32
        assert paddle.get_default_dtype() == "float64"
        with pytest.raises(ValueError, match="Supported dtypes"):
            FalconPerceptionForSegmentation._from_config(tiny_config(), dtype="float16")
        assert paddle.get_default_dtype() == "float64"
    finally:
        paddle.set_default_dtype(previous)


def test_auto_cached_inference():
    from paddleformers.transformers.falcon_perception.modeling import KVCache

    model = FalconPerceptionForSegmentation._from_config(tiny_config()).eval()
    ids = paddle.to_tensor([[12, 13, 14, 15]], dtype="int64")
    mask = model.get_attention_mask(paddle.to_tensor([[12, 13, 14, 15, 16]]))
    cache = KVCache(1, 32, model.config.n_heads, model.config.head_dim, model.config.n_layers)
    with paddle.no_grad():
        logits, hidden = model(
            tokens=ids,
            attention_mask=mask,
            kv_cache=cache,
            rope_pos_t=paddle.arange(4, dtype="int64")[None],
            rope_pos_hw=paddle.full([1, 4, 2], float("nan")),
        )
        assert logits.shape == [1, 4, 300]
        assert hidden.shape == [1, 4, 16]
        assert cache.get_pos() == 4
        assert bool(paddle.isfinite(logits).all())
        logits, hidden = model(tokens=paddle.to_tensor([[16]]), attention_mask=mask, kv_cache=cache)
        assert logits.shape == [1, 1, 300]
        assert hidden.shape == [1, 1, 16]
        assert cache.get_pos() == 5
        assert bool(paddle.isfinite(logits).all())


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_auto_save_reload_preserves_exact_weights(hf_checkpoint, tmp_path, native, sharded):
    from paddleformers.transformers.model_utils import PretrainedModel

    directory, expected = hf_checkpoint
    model = AutoModel.from_pretrained(str(directory), dtype="float32")
    assert isinstance(model, PretrainedModel)
    output = tmp_path / "saved"
    kwargs = {"max_shard_size": "2KB"} if sharded else {}
    if native:
        kwargs.update(save_checkpoint_format="naive", save_safetensors=False)
    model.save_pretrained(str(output), **kwargs)
    assert (output / "config.json").is_file()
    restored = AutoModel.from_pretrained(str(output), dtype="float32")
    assert isinstance(restored, FalconPerceptionForSegmentation)
    assert restored.weight_loading_info["num_transposed"] == (
        0 if native else len(model._checkpoint_spec(model.config)[1])
    )
    for key, value in restored.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), expected[key])
    assert restored.get_input_embeddings().weight is not restored.get_output_embeddings().weight
    assert restored.config.tie_word_embeddings is False
    assert not restored.training


@pytest.mark.parametrize("auto_class", UNSUPPORTED_AUTO_CLASSES)
def test_unsupported_auto_tasks_reject_loading(hf_checkpoint, auto_class):
    directory, _ = hf_checkpoint
    with pytest.raises(ValueError, match="supports AutoModel"):
        auto_class.from_pretrained(str(directory))


def test_auto_model_rejects_text_task_without_poisoning_config_loading(hf_checkpoint, monkeypatch):
    directory, _ = hf_checkpoint
    monkeypatch.setattr(AutoModel, "_name_mapping", AutoModel._name_mapping.copy())
    with pytest.raises(ValueError, match="supports AutoModel"):
        AutoModel.from_pretrained(str(directory), task="ForCausalLM")
    assert isinstance(AutoModel.from_config(tiny_config()), FalconPerceptionForSegmentation)


def test_pretrained_embeddings_and_initialization():
    from paddleformers.transformers.model_utils import PretrainedModel

    paddle.seed(123)
    first = AutoModel.from_config(tiny_config())
    paddle.seed(123)
    second = AutoModel.from_config(tiny_config())
    assert isinstance(first, PretrainedModel)
    for key, value in first.state_dict().items():
        assert bool(paddle.isfinite(value).all())
        np.testing.assert_array_equal(value.numpy(), second.state_dict()[key].numpy())
    inputs = paddle.nn.Embedding(300, 16)
    outputs = paddle.nn.Linear(16, 300, bias_attr=False)
    first.set_input_embeddings(inputs)
    first.set_output_embeddings(outputs)
    assert first.get_input_embeddings() is inputs
    assert first.get_output_embeddings() is outputs
    with pytest.raises(ValueError, match="separate input and output weights"):
        tiny_config(tie_word_embeddings=True)


def test_saved_unspecified_dtype_defaults_to_fp32(tmp_path):
    tiny_config(dtype=None).save_pretrained(str(tmp_path))
    config = AutoConfig.from_pretrained(str(tmp_path))
    model = AutoModel.from_config(config)
    assert model.dtype == paddle.float32


def test_falcon_dispatch_preserves_other_auto_models():
    from paddleformers.transformers import LlamaConfig, LlamaForCausalLM, LlamaModel

    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        architectures=["LlamaModel"],
    )
    assert isinstance(AutoModel.from_config(config), LlamaModel)
    assert isinstance(AutoModelForCausalLM.from_config(config), LlamaForCausalLM)
