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

"""Strict checkpoint validation around the standard PaddleFormers loader."""
from pathlib import Path

import paddle
from safetensors import safe_open

from ..model_utils import PretrainedModel
from .configuration import FalconPerceptionConfig


def load_pretrained_model(model_class, path, *args, dtype=None, config=None, **kwargs):
    local_only = kwargs.pop("local_files_only", False)
    kwargs.pop("trust_remote_code", None)
    if local_only and not Path(path).expanduser().is_dir():
        raise ValueError(f"Expected a local model directory: {path}")
    resource_kwargs = {key: kwargs.get(key) for key in ("cache_dir", "download_hub", "subfolder")}
    resource_kwargs["subfolder"] = resource_kwargs["subfolder"] or ""
    if config is None:
        config = FalconPerceptionConfig.from_pretrained(path, **resource_kwargs)
    if not isinstance(config, FalconPerceptionConfig):
        raise TypeError("Falcon requires a FalconPerceptionConfig.")
    dtype = dtype if dtype is not None else config.dtype
    if dtype in (None, "None"):
        dtype = "float32"
    if dtype not in ("float32", "bfloat16"):
        raise ValueError("Supported dtypes: float32, bfloat16 (experimental).")
    archive, shards, metadata, is_sharded = model_class._resolve_model_file_path(
        path,
        config=config,
        convert_from_hf=kwargs.get("convert_from_hf", True),
        use_safetensors=kwargs.get("use_safetensors"),
        variant=kwargs.get("variant"),
        **resource_kwargs,
    )
    files = shards if is_sharded else [archive]
    native = all(str(filename).endswith(".pdparams") for filename in files)
    shapes, linear_keys = model_class._checkpoint_spec(config)
    seen = set()
    supplied_state = kwargs.get("state_dict")
    if supplied_state is not None:
        raise ValueError("Pass a checkpoint directory instead of state_dict for strict Falcon loading.")
    native_state = {}
    for filename in files:
        if native:
            tensors = paddle.load(filename, return_numpy=True)
            items = [(key, tuple(value.shape)) for key, value in tensors.items()]
            native_state.update(tensors)
        else:
            with safe_open(str(filename), framework="np") as handle:
                items = [(key, tuple(handle.get_slice(key).get_shape())) for key in handle.keys()]
        for key, shape in items:
            if key in seen:
                raise ValueError(f"Duplicate checkpoint tensor: {key}")
            seen.add(key)
            if key not in shapes:
                raise ValueError(f"Unexpected checkpoint tensor: {key}")
            target = shape[::-1] if not native and key in linear_keys else shape
            if target != shapes[key]:
                raise ValueError(f"Shape mismatch for {key}: source {shape}, target {shapes[key]}")
    missing = sorted(set(shapes) - seen)
    if missing:
        raise ValueError(f"Missing checkpoint tensors: {missing}")
    if native:
        kwargs.update(state_dict=native_state, load_checkpoint_format="naive", convert_from_hf=False)
    model = PretrainedModel.from_pretrained.__func__(model_class, path, *args, config=config, dtype=dtype, **kwargs)
    model.config._name_or_path = str(Path(files[0]).resolve().parent)
    model.eval()
    model.weight_loading_info = {
        "num_loaded": len(seen),
        "num_transposed": 0 if native else len(linear_keys),
        "missing_keys": [],
        "unexpected_keys": [],
        "source": model.config._name_or_path,
        "format": "paddle-native-pdparams" if native else "hf-safetensors",
        "dtype": dtype,
    }
    return model
