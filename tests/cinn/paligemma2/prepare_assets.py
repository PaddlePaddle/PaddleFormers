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

"""Prepare the depth-reduced PaliGemma2-3B-PT-448 checkpoint and the fixed image-text sample.

Checkpoint sources (mutually exclusive):
  --stage checkpoint   rebuild from the upstream BF16 google/paligemma2-3b-pt-448 files
  --stage download     fetch and verify the checkpoint and fixed sample from AIStudio
  --stage all          reuse/build/download checkpoint, then download+verify the fixed sample
  --stage data         download and SHA256-verify the fixed sample from AIStudio (idempotent)
  --stage rebuild-data rebuild the fixed sample locally from matplotlib's image (optional fallback)

Only the first N layers of each tower are kept; every other tensor is copied from the
official BF16 checkpoint and cast to FP32. No tensor is randomly initialized. The
`lm_head` of the upstream checkpoint is tied to the input embedding (the BF16 file
does not store a separate `lm_head.weight`), so the tied copy is explicit.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REDUCED_VISION_LAYERS = 2
REDUCED_TEXT_LAYERS = 2
PROMPT = "caption en"
CAPTION = "A portrait of a woman wearing a navy uniform and a headset."
AISTUDIO_REPO_URL = "https://git.aistudio.baidu.com/PaddleCFD/PaliGemma2-3B-PT-448-CINN.git"
AISTUDIO_COMMIT = "5962e67ff6f325529920788cde592bcdefbaf8f1"
AISTUDIO_SUBDIR = "checkpoints/paligemma2_reduced"
AISTUDIO_DATA_SUBDIR = "datasets/paligemma2_fixed_sample"
EXPECTED_DATA_FILES = {
    "grace_hopper.jpg": (61306, "a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130"),
    "paligemma2_grace_hopper.json": (788, "e1c1740228c042a0735ad090df0a42bc477bde4ea6b62435daf513e00dd25b09"),
    "paligemma2_grace_hopper.npz": (2443084, "06d22e26ee28655f4e6ca691e2916e45b4c8ae38ae516427fef91c972fed6c35"),
}
EXPECTED_MODEL_STATE_SHA256 = "9f69b06a227d631b5b49749e325da1a72f8f6248ae3510d44ea0abb3855b0931"
EXPECTED_MODEL_STATE_BYTES = 5503933384
EXPECTED_PARTS = {
    "model_state.part-00.bin": (3000000000, "335b1b421fbf8329543db10b2bd6ca3ff7902ac9c12bcaf2252411d08e5a9728"),
    "model_state.part-01.bin": (2503933384, "0d8e7f35b8f447dfe53e91e4e58a3f7c70603e55f059abaff1a88c9e664901a9"),
}
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "generation_config.json",
]
TEXT_LINEAR_SUFFIXES = {
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
}
VISION_LINEAR_SUFFIXES = {
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.out_proj.weight",
    "mlp.fc1.weight",
    "mlp.fc2.weight",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_state(checkpoint_dir):
    """Return None when the merged FP32 checkpoint matches the pinned digests, else a reason."""
    path = Path(checkpoint_dir) / "model_state.pdparams"
    if not path.is_file():
        return "model_state.pdparams is missing"
    size = path.stat().st_size
    if size != EXPECTED_MODEL_STATE_BYTES:
        return f"size {size} != {EXPECTED_MODEL_STATE_BYTES}"
    digest = sha256_file(path)
    if digest != EXPECTED_MODEL_STATE_SHA256:
        return f"sha256 {digest} != {EXPECTED_MODEL_STATE_SHA256}"
    manifest_path = Path(checkpoint_dir) / "checkpoint_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("model_state_sha256") != EXPECTED_MODEL_STATE_SHA256:
            return "checkpoint_manifest.json records another model_state_sha256"
    return None


def verify_data(data_dir):
    """Return None when all fixed-sample files match the pinned digests, else a reason."""
    data_dir = Path(data_dir)
    for name, (size, expected) in EXPECTED_DATA_FILES.items():
        path = data_dir / name
        if not path.is_file():
            return f"{name} is missing"
        if path.stat().st_size != size:
            return f"{name} size {path.stat().st_size} != {size}"
        digest = sha256_file(path)
        if digest != expected:
            return f"{name} sha256 {digest} != {expected}"
    return None


def parse_checksums(path):
    checks = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2:
            checks[fields[1].lstrip("*")] = fields[0]
    return checks


def run_command(command, cwd, extra_env=None):
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.update(extra_env or {})
    result = subprocess.run(command, cwd=str(cwd), env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"Command failed ({result.returncode}): {' '.join(command)}\n{result.stderr[-2000:]}")
    return result.stdout


def fetch_aistudio(
    checkpoint_dir,
    data_dir=None,
    workdir=None,
    repo_url=AISTUDIO_REPO_URL,
    commit=AISTUDIO_COMMIT,
    keep=True,
    want_checkpoint=True,
    want_data=True,
):
    """Fetch and verify the sharded FP32 checkpoint and/or the fixed sample from AIStudio."""
    checkpoint_dir = Path(checkpoint_dir).resolve() if checkpoint_dir is not None else None
    data_dir = Path(data_dir).resolve() if data_dir is not None else None
    ckpt_reason = verify_checkpoint_state(checkpoint_dir) if (want_checkpoint and checkpoint_dir) else None
    data_reason = verify_data(data_dir) if (want_data and data_dir) else None
    if ckpt_reason is None and data_reason is None:
        print("checkpoint and data already verified, skipping download")
        return
    if ckpt_reason is not None:
        print(f"checkpoint needs download: {ckpt_reason}")
    if data_reason is not None:
        print(f"data needs download: {data_reason}")
    if shutil.which("git") is None or shutil.which("git-lfs") is None:
        raise SystemExit("git and git-lfs are required for AIStudio download")
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    anchor_dir = checkpoint_dir if checkpoint_dir is not None else data_dir
    owned_tmp = workdir is None
    root = (
        Path(workdir).resolve()
        if workdir
        else Path(tempfile.mkdtemp(prefix="paligemma2_aistudio_", dir=str(anchor_dir.parent)))
    )
    repo = root / "repo"
    if repo.exists():
        raise SystemExit(f"Refusing to reuse existing workdir: {repo}")
    root.mkdir(parents=True, exist_ok=True)
    try:
        run_command(["git", "init", "-q", str(repo)], cwd=root)
        run_command(["git", "-C", str(repo), "remote", "add", "origin", repo_url], cwd=root)
        run_command(["git", "-C", str(repo), "config", "core.sparseCheckout", "true"], cwd=root)
        sparse = repo / ".git" / "info" / "sparse-checkout"
        sparse.parent.mkdir(parents=True, exist_ok=True)
        sparse_lines = []
        if ckpt_reason is not None:
            sparse_lines.append(AISTUDIO_SUBDIR + "/")
        if data_reason is not None:
            sparse_lines.append(AISTUDIO_DATA_SUBDIR + "/")
        sparse.write_text("\n".join(sparse_lines) + "\n")
        skip_smudge = {"GIT_LFS_SKIP_SMUDGE": "1"}
        run_command(
            ["git", "-C", str(repo), "fetch", "-q", "--depth", "1", "origin", commit],
            cwd=root,
            extra_env=skip_smudge,
        )
        run_command(["git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD"], cwd=root, extra_env=skip_smudge)

        if ckpt_reason is not None:
            # Only the checkpoint shards are LFS objects. The fixed sample is stored as
            # plain git objects, so a data-only fetch must not touch the LFS batch API.
            run_command(["git", "-C", str(repo), "lfs", "install", "--local"], cwd=root)
            run_command(["git", "-C", str(repo), "lfs", "pull"], cwd=root)
            source = repo / AISTUDIO_SUBDIR
            part_checks = parse_checksums(source / "parts.sha256")
            for name, (size, expected) in EXPECTED_PARTS.items():
                path = source / name
                if not path.is_file():
                    raise SystemExit(f"Missing shard: {path}")
                if path.stat().st_size != size:
                    raise SystemExit(f"Shard size mismatch: {name} {path.stat().st_size} != {size}")
                actual = sha256_file(path)
                if actual != expected:
                    raise SystemExit(f"Shard sha256 mismatch: {name} {actual} != {expected}")
                if part_checks.get(name) != expected:
                    raise SystemExit(f"parts.sha256 does not pin {name} to {expected}")

            merged = source / "model_state.pdparams"
            digest = hashlib.sha256()
            with merged.open("wb") as out:
                for name in sorted(EXPECTED_PARTS):
                    with (source / name).open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1 << 24), b""):
                            digest.update(chunk)
                            out.write(chunk)
            if merged.stat().st_size != EXPECTED_MODEL_STATE_BYTES:
                raise SystemExit(f"Merged size {merged.stat().st_size} != {EXPECTED_MODEL_STATE_BYTES}")
            if digest.hexdigest() != EXPECTED_MODEL_STATE_SHA256:
                raise SystemExit(f"Merged sha256 {digest.hexdigest()} != {EXPECTED_MODEL_STATE_SHA256}")
            merged_checks = parse_checksums(source / "model_state.sha256")
            if merged_checks.get("model_state.pdparams") != EXPECTED_MODEL_STATE_SHA256:
                raise SystemExit("model_state.sha256 does not pin the merged checkpoint")

            target = checkpoint_dir / "model_state.pdparams"
            if verify_checkpoint_state(checkpoint_dir) is None:
                print(f"checkpoint already verified, keeping it: {target}")
            else:
                os.replace(merged, target)
            for name in [
                "config.json",
                *TOKENIZER_FILES,
                "checkpoint_manifest.json",
                "parts.sha256",
                "model_state.sha256",
            ]:
                shutil.copy2(source / name, checkpoint_dir / name)
            reason = verify_checkpoint_state(checkpoint_dir)
            if reason is not None:
                raise SystemExit(f"Downloaded checkpoint failed verification: {reason}")
            print(f"verified checkpoint ready: {checkpoint_dir}")

        if data_reason is not None:
            source_data = repo / AISTUDIO_DATA_SUBDIR
            data_checks = parse_checksums(source_data / "SHA256SUMS")
            for name, (size, expected) in EXPECTED_DATA_FILES.items():
                path = source_data / name
                if not path.is_file():
                    raise SystemExit(f"Missing data file: {path}")
                if path.stat().st_size != size:
                    raise SystemExit(f"Data size mismatch: {name} {path.stat().st_size} != {size}")
                actual = sha256_file(path)
                if actual != expected:
                    raise SystemExit(f"Data sha256 mismatch: {name} {actual} != {expected}")
                if data_checks.get(name) != expected:
                    raise SystemExit(f"SHA256SUMS does not pin {name} to {expected}")
            data_dir.mkdir(parents=True, exist_ok=True)
            for name in EXPECTED_DATA_FILES:
                shutil.copy2(source_data / name, data_dir / name)
            shutil.copy2(source_data / "SHA256SUMS", data_dir / "SHA256SUMS")
            reason = verify_data(data_dir)
            if reason is not None:
                raise SystemExit(f"Downloaded data failed verification: {reason}")
            print(f"verified data ready: {data_dir}")
    finally:
        if owned_tmp or not keep:
            shutil.rmtree(root, ignore_errors=True)
        else:
            print(f"download workdir kept for inspection: {root}")


def build_name_map():
    """Map upstream HF checkpoint names to this repository's Paddle parameter names."""
    mapping = [
        ("language_model.model.embed_tokens.weight", "language_model.embed_tokens.weight", False),
        ("language_model.model.norm.weight", "language_model.norm.weight", False),
        (
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.embeddings.patch_embedding.weight",
            False,
        ),
        (
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.embeddings.patch_embedding.bias",
            False,
        ),
        (
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "vision_tower.embeddings.position_embedding.weight",
            False,
        ),
        ("vision_tower.vision_model.post_layernorm.weight", "vision_tower.post_layernorm.weight", False),
        ("vision_tower.vision_model.post_layernorm.bias", "vision_tower.post_layernorm.bias", False),
        ("multi_modal_projector.linear.weight", "multi_modal_projector.linear.weight", True),
        ("multi_modal_projector.linear.bias", "multi_modal_projector.linear.bias", False),
    ]
    for layer in range(REDUCED_TEXT_LAYERS):
        prefixes = {
            "input_layernorm.weight": False,
            "post_attention_layernorm.weight": False,
            "pre_feedforward_layernorm.weight": False,
            "post_feedforward_layernorm.weight": False,
        }
        prefixes.update({suffix: True for suffix in TEXT_LINEAR_SUFFIXES})
        for suffix, transpose in prefixes.items():
            mapping.append(
                (
                    f"language_model.model.layers.{layer}.{suffix}",
                    f"language_model.layers.{layer}.{suffix}",
                    transpose,
                )
            )
    for layer in range(REDUCED_VISION_LAYERS):
        suffixes = {
            "layer_norm1.weight": False,
            "layer_norm1.bias": False,
            "layer_norm2.weight": False,
            "layer_norm2.bias": False,
        }
        for suffix in VISION_LINEAR_SUFFIXES:
            suffixes[suffix] = True
            suffixes[suffix.replace(".weight", ".bias")] = False
        for suffix, transpose in suffixes.items():
            mapping.append(
                (
                    f"vision_tower.vision_model.encoder.layers.{layer}.{suffix}",
                    f"vision_tower.encoder.{layer}.{suffix}",
                    transpose,
                )
            )
    return mapping


def reduced_config(source_dir):
    raw = json.loads((Path(source_dir) / "config.json").read_text())
    raw["vision_config"]["num_hidden_layers"] = REDUCED_VISION_LAYERS
    raw["text_config"]["num_hidden_layers"] = REDUCED_TEXT_LAYERS
    raw["num_hidden_layers"] = REDUCED_TEXT_LAYERS
    raw["_reduced_from"] = "google/paligemma2-3b-pt-448"
    raw["_reduction"] = {
        "vision_layers": REDUCED_VISION_LAYERS,
        "text_layers": REDUCED_TEXT_LAYERS,
        "kept": "first layers of both towers",
        "changed": "num_hidden_layers only",
        "dtype": "float32",
    }
    return raw


def build_checkpoint(source_dir, checkpoint_dir):
    import paddle
    from checkpoint_utils import strict_set_state_dict
    from safetensors import safe_open

    source_dir = Path(source_dir).resolve()
    checkpoint_dir = Path(checkpoint_dir).resolve()
    if verify_checkpoint_state(checkpoint_dir) is None:
        print(f"checkpoint already verified, skipping rebuild: {checkpoint_dir}")
        return json.loads((checkpoint_dir / "checkpoint_manifest.json").read_text())
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty checkpoint directory: {checkpoint_dir}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    index = json.loads((source_dir / "model.safetensors.index.json").read_text())["weight_map"]
    raw = reduced_config(source_dir)
    (checkpoint_dir / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
    for name in TOKENIZER_FILES:
        shutil.copy2(source_dir / name, checkpoint_dir / name)

    from paddleformers.transformers.paligemma2 import (
        PaliGemma2Config,
        PaliGemma2ForConditionalGeneration,
    )

    config = PaliGemma2Config.from_pretrained(str(checkpoint_dir))
    model = PaliGemma2ForConditionalGeneration(config)
    expected = model.state_dict()

    state, tensor_sha256 = {}, {}
    with ExitStack() as stack:
        handles = {}
        for source_name, target_name, transpose in build_name_map():
            if source_name not in index:
                raise SystemExit(f"Missing upstream tensor: {source_name}")
            shard = index[source_name]
            if shard not in handles:
                handles[shard] = stack.enter_context(safe_open(str(source_dir / shard), framework="paddle"))
            tensor = handles[shard].get_tensor(source_name).astype("float32").numpy()
            value = np.ascontiguousarray(tensor.T) if transpose else np.ascontiguousarray(tensor)
            if target_name not in expected:
                raise SystemExit(f"Mapped tensor is absent from the Paddle model: {target_name}")
            if tuple(value.shape) != tuple(expected[target_name].shape):
                raise SystemExit(
                    f"Shape mismatch for {target_name}: upstream {tuple(value.shape)} vs model "
                    f"{tuple(expected[target_name].shape)}"
                )
            state[target_name] = value
            tensor_sha256[target_name] = hashlib.sha256(value.tobytes()).hexdigest()

    # Upstream ties lm_head to the embedding and does not store a separate tensor.
    embed_name = "language_model.embed_tokens.weight"
    state["lm_head.weight"] = state[embed_name].copy()
    tensor_sha256["lm_head.weight"] = hashlib.sha256(state["lm_head.weight"].tobytes()).hexdigest()

    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise SystemExit(f"Reduced state dict does not cover the model: missing={missing}, unexpected={unexpected}")

    # Strict loading validates names and shapes before the saved checkpoint is written.
    strict_set_state_dict(model, state)
    loaded = model.state_dict()
    for name, value in state.items():
        if not np.array_equal(loaded[name].numpy(), value):
            raise SystemExit(f"Loaded value differs from the upstream tensor: {name}")

    paddle.save(loaded, str(checkpoint_dir / "model_state.pdparams"))
    padding = sorted(name for name in expected if name not in state)
    if padding:
        raise SystemExit(f"Unexpected re-initialized parameters: {padding}")

    manifest = {
        "source_repo": "google/paligemma2-3b-pt-448",
        "source_files": {
            name: {"sha256": sha256_file(source_dir / name), "bytes": (source_dir / name).stat().st_size}
            for name in ["config.json", "model.safetensors.index.json", *sorted(set(index.values()))]
        },
        "reduced_config": {
            "vision_num_hidden_layers": REDUCED_VISION_LAYERS,
            "text_num_hidden_layers": REDUCED_TEXT_LAYERS,
            "text_hidden_size": raw["text_config"]["hidden_size"],
            "text_intermediate_size": raw["text_config"]["intermediate_size"],
            "text_heads": raw["text_config"]["num_attention_heads"],
            "text_kv_heads": raw["text_config"]["num_key_value_heads"],
            "text_head_dim": raw["text_config"]["hidden_size"] // raw["text_config"]["num_attention_heads"],
            "vocab_size": raw["text_config"]["vocab_size"],
            "vision_hidden_size": raw["vision_config"]["hidden_size"],
            "vision_intermediate_size": raw["vision_config"]["intermediate_size"],
            "vision_heads": raw["vision_config"]["num_attention_heads"],
            "image_size": raw["vision_config"]["image_size"],
            "patch_size": raw["vision_config"]["patch_size"],
            "image_tokens": (raw["vision_config"]["image_size"] // raw["vision_config"]["patch_size"]) ** 2,
            "image_token_index": raw["image_token_index"],
            "projection_dim": raw["projection_dim"],
        },
        "parameters": sum(int(v.numel()) for v in loaded.values()),
        "model_state_sha256": sha256_file(checkpoint_dir / "model_state.pdparams"),
        "checkpoint_files": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in sorted(checkpoint_dir.iterdir())
            if path.is_file()
        },
        "tensor_sha256": tensor_sha256,
        "lm_head": "tied to language_model.embed_tokens.weight (not stored upstream)",
        "initialization": "first two layers of both towers, all other tensors copied; no random values",
    }
    (checkpoint_dir / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "tensor_sha256"}, indent=2))
    return manifest


def build_data(checkpoint_dir, data_dir, image_path=None):
    from paddleformers.transformers import AutoProcessor

    checkpoint_dir = Path(checkpoint_dir).resolve()
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    if image_path is None:
        import matplotlib.cbook

        handle = matplotlib.cbook.get_sample_data("grace_hopper.jpg")
        image_bytes = handle.read()
        image_source = "matplotlib.cbook.get_sample_data('grace_hopper.jpg')"
    else:
        image_bytes = Path(image_path).read_bytes()
        image_source = str(Path(image_path).resolve())
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_file = data_dir / "grace_hopper.jpg"
    image_file.write_bytes(image_bytes)

    processor = AutoProcessor.from_pretrained(str(checkpoint_dir), local_files_only=True)
    tokenizer = processor.tokenizer
    # PaliGemmaProcessor expands <image> and inserts BOS; asking for the prompt only keeps the
    # canonical prefix (1024 image tokens + BOS + prompt + newline). The suffix is appended here
    # because this processor version ignores the `suffix` keyword before it can build the labels.
    prefix = processor(images=image, text=PROMPT, return_tensors="np")
    prefix_ids = np.asarray(prefix["input_ids"], dtype=np.int64)
    suffix_ids = np.asarray(
        [tokenizer.encode(CAPTION, add_special_tokens=False) + [tokenizer.eos_token_id]], dtype=np.int64
    )
    prompt_length = prefix_ids.shape[1]
    suffix_length = suffix_ids.shape[1]
    input_ids = np.concatenate([prefix_ids, suffix_ids], axis=1)
    token_type_ids = np.concatenate([np.zeros_like(prefix_ids), np.ones_like(suffix_ids)], axis=1).astype(np.int64)
    attention_mask = np.ones_like(input_ids)
    labels = np.full_like(input_ids, -100)
    labels[:, prompt_length : prompt_length + suffix_length] = suffix_ids
    labels = np.concatenate([labels[:, 1:], np.full((1, 1), -100, dtype=np.int64)], axis=1)
    arrays = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "pixel_values": np.asarray(prefix["pixel_values"], dtype=np.float32),
        "labels": labels,
    }
    required = {"input_ids", "attention_mask", "token_type_ids", "pixel_values", "labels"}
    if set(arrays) != required:
        raise SystemExit(f"Unexpected processor outputs: {sorted(arrays)}")

    image_tokens = int((arrays["input_ids"][0] == processor.image_token_id).sum())
    expected_tokens = processor.image_seq_length
    if image_tokens != expected_tokens:
        raise SystemExit(f"Expected {expected_tokens} image tokens, got {image_tokens}")
    if arrays["pixel_values"].shape != (1, 3, 448, 448) or arrays["pixel_values"].dtype != np.float32:
        raise SystemExit(f"Unexpected pixel values: {arrays['pixel_values'].shape} {arrays['pixel_values'].dtype}")
    if arrays["input_ids"].dtype != np.int64 or arrays["labels"].shape != arrays["input_ids"].shape:
        raise SystemExit("Unexpected token arrays")
    target_positions = np.flatnonzero(arrays["labels"][0] != -100)
    if not len(target_positions) or not np.array_equal(arrays["labels"][0, target_positions], suffix_ids[0]):
        raise SystemExit("Labels must cover exactly the text suffix")
    if not np.array_equal(arrays["input_ids"][0, target_positions + 1], suffix_ids[0]):
        raise SystemExit("Shifted labels must match the next input token")
    digest = hashlib.sha256()
    for key in sorted(arrays):
        digest.update(key.encode())
        digest.update(arrays[key].tobytes())
    meta = {
        "prompt": PROMPT,
        "caption": CAPTION,
        "image_source": image_source,
        "image_file": image_file.name,
        "image_sha256": sha256_file(image_file),
        "input_sha256": digest.hexdigest(),
        "sequence_length": int(arrays["input_ids"].shape[1]),
        "image_tokens": image_tokens,
        "target_positions": target_positions.tolist(),
        "target_ids": arrays["labels"][0, target_positions].tolist(),
        "batch_size": 1,
    }
    np.savez(data_dir / "paligemma2_grace_hopper.npz", **arrays)
    (data_dir / "paligemma2_grace_hopper.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["checkpoint", "download", "data", "rebuild-data", "all"],
        default="all",
    )
    parser.add_argument("--source-dir", type=Path, help="Upstream google/paligemma2-3b-pt-448 files")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--image", type=Path, help="Optional replacement image for --stage rebuild-data")
    parser.add_argument("--aistudio-repo", default=AISTUDIO_REPO_URL, help="AIStudio git repository URL")
    parser.add_argument("--aistudio-commit", default=AISTUDIO_COMMIT, help="Pinned AIStudio commit")
    parser.add_argument("--aistudio-workdir", type=Path, help="Download workdir (default: temporary directory)")
    args = parser.parse_args()

    def require_data_dir():
        if args.data_dir is None:
            parser.error("--data-dir is required to prepare the fixed sample")

    def prepare_checkpoint():
        if verify_checkpoint_state(args.checkpoint_dir) is None:
            print(f"checkpoint already verified, reusing: {args.checkpoint_dir}")
            return
        if args.source_dir is not None:
            build_checkpoint(args.source_dir, args.checkpoint_dir)
        elif args.stage == "all":
            fetch_aistudio(
                args.checkpoint_dir,
                workdir=args.aistudio_workdir,
                repo_url=args.aistudio_repo,
                commit=args.aistudio_commit,
            )
        else:
            parser.error("--source-dir is required to rebuild the reduced checkpoint from upstream weights")

    if args.stage == "checkpoint":
        if args.source_dir is None:
            parser.error("--source-dir is required for --stage checkpoint")
        build_checkpoint(args.source_dir, args.checkpoint_dir)
    elif args.stage == "download":
        fetch_aistudio(
            args.checkpoint_dir,
            data_dir=args.data_dir,
            workdir=args.aistudio_workdir,
            repo_url=args.aistudio_repo,
            commit=args.aistudio_commit,
        )
    elif args.stage == "all":
        prepare_checkpoint()
    elif args.stage == "data":
        require_data_dir()
        fetch_aistudio(
            args.checkpoint_dir,
            data_dir=args.data_dir,
            workdir=args.aistudio_workdir,
            repo_url=args.aistudio_repo,
            commit=args.aistudio_commit,
            want_checkpoint=False,
        )
    elif args.stage == "rebuild-data":
        require_data_dir()
        build_data(args.checkpoint_dir, args.data_dir, args.image)

    if args.stage == "all":
        require_data_dir()
        fetch_aistudio(
            args.checkpoint_dir,
            data_dir=args.data_dir,
            workdir=args.aistudio_workdir,
            repo_url=args.aistudio_repo,
            commit=args.aistudio_commit,
        )


if __name__ == "__main__":
    main()
