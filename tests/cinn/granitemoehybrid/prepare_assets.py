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

"""Prepare the shared Granite 4.0-350M-base checkpoint and the fixed GSM8K subset.

The script downloads the official bf16 Hugging Face-format weights from the
ModelScope mirror, converts them once to a full-precision Paddle checkpoint with
the PaddleFormers AOA mappings, and tokenizes a deterministic GSM8K subset.
Weights and datasets stay outside the Git repository under ``assets/``.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROJECT = REPO.parent
DEFAULT_ASSETS = PROJECT / "assets"

MODEL_REPO = "ibm-granite/granite-4.0-350m-base"
GSM8K_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_BASE = f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM8K_COMMIT}/grade_school_math/data"
TOKENIZER_FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def download(url, destination):
    destination = Path(destination)
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as stream:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            stream.write(chunk)
    print(f"DOWNLOADED {url} -> {destination}", flush=True)


def download_model(original_dir):
    if (original_dir / "model.safetensors").is_file():
        return
    from modelscope import snapshot_download

    original_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL_REPO, local_dir=str(original_dir))
    print(f"DOWNLOADED {MODEL_REPO} -> {original_dir}", flush=True)


def convert_checkpoint(original_dir, checkpoint_dir):
    import paddle

    sys.path.insert(0, str(REPO))
    from paddleformers.transformers import AutoModelForCausalLM

    paddle.set_device("cpu")
    paddle.set_default_dtype("float32")
    model = AutoModelForCausalLM.from_pretrained(str(original_dir), convert_from_hf=True)
    model.to(dtype="float32")
    state = {name: tensor.astype("float32") for name, tensor in model.state_dict().items()}
    del model
    if not all(bool(paddle.isfinite(tensor).all().item()) for tensor in state.values()):
        raise ValueError("Converted checkpoint contains non-finite values")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paddle.save(state, str(checkpoint_dir / "model_state.pdparams"))
    tensors = {
        name: {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "bytes": int(tensor.numel() * tensor.element_size()),
            "sha256": sha256_bytes(tensor.numpy().tobytes()),
        }
        for name, tensor in sorted(state.items())
    }
    tied = state["model.embed_tokens.weight"].data_ptr() == state["lm_head.weight"].data_ptr()
    unique_parameters = int(sum(int(tensor.numel()) for tensor in state.values()))
    if tied:
        unique_parameters -= int(state["lm_head.weight"].numel())
    write_json(
        checkpoint_dir / "manifest.json",
        {
            "format": "paddle model_state.pdparams, FP32",
            "source": f"ModelScope {MODEL_REPO} (Hugging Face-format bf16)",
            "conversion": "PaddleFormers AutoModelForCausalLM.from_pretrained(convert_from_hf=True), cast to float32",
            "num_tensors": len(tensors),
            "parameters": tensors,
            "tied_word_embeddings": bool(tied),
            "unique_parameters": unique_parameters,
        },
    )
    print(f"CHECKPOINT {checkpoint_dir} tensors={len(tensors)} tied={tied} params={unique_parameters}", flush=True)
    return {"num_tensors": len(tensors), "tied_word_embeddings": bool(tied), "unique_parameters": unique_parameters}


def format_example(example):
    return f"Question: {example['question']}\nAnswer: {example['answer']}\n\n"


def prepare_dataset(data_dir, tokenizer_dir):
    import numpy as np

    sys.path.insert(0, str(REPO))
    from paddleformers.transformers import AutoTokenizer

    data_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = data_dir / "raw"
    download(f"{GSM8K_BASE}/train.jsonl", raw_dir / "train.jsonl")
    download(f"{GSM8K_BASE}/test.jsonl", raw_dir / "test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The Granite tokenizer must define an EOS token")
    tokenizer_hash = sha256_file(tokenizer_dir / "tokenizer.json")
    probe = "Granite 4 CINN smoke probe: 1+2=3."
    probe_ids = tokenizer(probe, add_special_tokens=False)["input_ids"]

    train_examples = [json.loads(line) for line in (raw_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    test_examples = [json.loads(line) for line in (raw_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    if not train_examples or not test_examples:
        raise ValueError("GSM8K split is empty")

    train_ids = []
    for example in train_examples:
        train_ids.extend(tokenizer(format_example(example), add_special_tokens=False)["input_ids"])
        train_ids.append(eos)
    train_ids = np.asarray(train_ids, dtype="int64")
    np.save(data_dir / "train_ids.npy", train_ids)

    seq_len = 128
    infer_ids = []
    for example in test_examples[:2]:
        ids = tokenizer(format_example(example), add_special_tokens=False)["input_ids"] + [eos]
        ids = ids[:seq_len]
        ids += [tokenizer.pad_token_id] * (seq_len - len(ids))
        infer_ids.append(ids)
    infer_ids = np.asarray(infer_ids, dtype="int64")
    infer_labels = np.full_like(infer_ids, -100)
    infer_labels[:, :-1] = infer_ids[:, 1:]
    np.save(data_dir / "infer_ids.npy", infer_ids)
    np.save(data_dir / "infer_labels.npy", infer_labels)

    write_json(
        data_dir / "dataset_info.json",
        {
            "dataset": "GSM8K (main, non-socratic)",
            "source": f"https://github.com/openai/grade-school-math/tree/{GSM8K_COMMIT}",
            "source_files": {
                "raw/train.jsonl": {
                    "bytes": (raw_dir / "train.jsonl").stat().st_size,
                    "sha256": sha256_file(raw_dir / "train.jsonl"),
                },
                "raw/test.jsonl": {
                    "bytes": (raw_dir / "test.jsonl").stat().st_size,
                    "sha256": sha256_file(raw_dir / "test.jsonl"),
                },
            },
            "format": "Question: {question}\\nAnswer: {answer}\\n\\n, EOS appended after every training example",
            "tokenizer_sha256": tokenizer_hash,
            "tokenizer_probe": {
                "text": probe,
                "ids": probe_ids,
                "sha256": sha256_bytes(np.asarray(probe_ids).tobytes()),
            },
            "tokenizer_probe_sha256": sha256_bytes(np.asarray(probe_ids).tobytes()),
            "train_sequence_order": "original GSM8K train file order, shuffle=False, seed recorded but unused",
            "num_train_examples": len(train_examples),
            "num_train_tokens": int(train_ids.size),
            "train_ids_sha256": sha256_bytes(train_ids.tobytes()),
            "inference_examples": "first two GSM8K test examples, formatted identically, truncated/padded to 128 tokens",
            "inference_ids_shape": list(infer_ids.shape),
            "inference_ids_sha256": sha256_bytes(infer_ids.tobytes()),
            "label_policy": "next-token labels shifted by one position host-side; final position is -100 and ignored",
            "max_position_embeddings": int(read_json(tokenizer_dir / "config.json")["max_position_embeddings"]),
        },
    )
    print(
        f"DATASET tokens={train_ids.size} infer_shape={infer_ids.shape} tokenizer={tokenizer_hash[:16]}",
        flush=True,
    )
    return {"num_train_tokens": int(train_ids.size), "inference_ids_shape": list(infer_ids.shape)}


def verify_files(directory, files):
    for name, expected in files.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing asset: {path}")
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Asset size mismatch: {path}")
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"Asset SHA256 mismatch: {path}")
    print(f"VERIFIED {directory}: {len(files)} files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Use an existing verified Paddle checkpoint without downloading or converting model weights",
    )
    parser.add_argument(
        "--force-checkpoint",
        action="store_true",
        help="Reconvert even if the Paddle checkpoint exists",
    )
    args = parser.parse_args()

    manifest = read_json(HERE / "asset_manifest.json")
    data_dir = args.assets_dir / "datasets" / "gsm8k"

    if args.checkpoint_dir is not None:
        if args.force_checkpoint:
            parser.error("--checkpoint-dir and --force-checkpoint are mutually exclusive")
        checkpoint_dir = args.checkpoint_dir.resolve()
    else:
        original_dir = args.assets_dir / "weights" / "original"
        checkpoint_dir = args.assets_dir / "weights" / "initial"
        download_model(original_dir)
        if args.force_checkpoint or not (checkpoint_dir / "model_state.pdparams").is_file():
            convert_checkpoint(original_dir, checkpoint_dir)
        for name in TOKENIZER_FILES:
            source = original_dir / name
            target = checkpoint_dir / name
            if not target.is_file() or sha256_file(source) != sha256_file(target):
                target.write_bytes(source.read_bytes())

    verify_files(checkpoint_dir, manifest["model"]["files"])
    info = prepare_dataset(data_dir, checkpoint_dir)
    verify_files(data_dir, manifest["data"]["files"])
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
