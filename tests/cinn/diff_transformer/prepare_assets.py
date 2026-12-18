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

"""Prepare Tiny Shakespeare data and the shared CINN comparison checkpoint.

By default the verified checkpoint is downloaded from the public AIStudio model repo
at a fixed revision; --checkpoint-source train reproduces it locally on CPU. The
checkpoint is a small self-trained test weight, not an official pretrained checkpoint.
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROJECT = REPO.parent
ASSETS = PROJECT / "assets"
DATA_DIR = ASSETS / "datasets" / "tiny_shakespeare"
MODEL_DIR = ASSETS / "weights" / "reduced"
MANIFEST_PATH = HERE / "asset_manifest.json"

sys.path.insert(0, str(REPO))

CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"

SEED = 42
SEQ_LEN = 128
BATCH_SIZE = 4
CHECKPOINT_STEPS = 300
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01

CONFIG = {
    "vocab_size": 1024,
    "hidden_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "head_dim": 64,
    "intermediate_size": 1024,
    "hidden_act": "silu",
    "max_position_embeddings": 256,
    "initializer_range": 0.02,
    "rms_norm_eps": 1e-5,
    "use_cache": True,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "lambda_init": 0.8,
}

DATA_FILES = [
    "input.txt",
    "tokenizer.json",
    "train_ids.npy",
    "val_ids.npy",
    "inference_ids.npy",
    "dataset_info.json",
]
MODEL_FILES = ["config.json", "model_state.pdparams", "manifest.json", "train_info.json"]

AISTUDIO_REPO_ID = "PaddleCFD/Diff-Transformer-CINN"
AISTUDIO_GIT_URL = "https://git.aistudio.baidu.com/PaddleCFD/Diff-Transformer-CINN.git"
AISTUDIO_REVISION = "af78c4144f1f68c5456b93cdf2ecb89e305b4e48"
AISTUDIO_CHECKPOINT_DIR = "checkpoint"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(path):
    return {"bytes": Path(path).stat().st_size, "sha256": sha256_file(path)}


def assets_complete(manifest_path=None):
    manifest_path = MANIFEST_PATH if manifest_path is None else manifest_path
    if not Path(manifest_path).is_file():
        return False
    manifest = read_json(manifest_path)
    for group, base in (("model", MODEL_DIR), ("data", ASSETS / "datasets")):
        for name, expected in manifest.get(group, {}).items():
            resource = Path(base) / name
            if not resource.is_file():
                return False
            if resource.stat().st_size != expected["bytes"]:
                return False
            if sha256_file(resource) != expected["sha256"]:
                return False
    return True


def verify_group(group, base):
    manifest = read_json(MANIFEST_PATH)
    require(group in manifest, f"Missing {group} section in {MANIFEST_PATH}")
    for name, expected in manifest[group].items():
        resource = Path(base) / name
        require(resource.is_file(), f"Missing {group} resource: {resource}")
        require(resource.stat().st_size == expected["bytes"], f"{group} size mismatch: {name}")
        require(sha256_file(resource) == expected["sha256"], f"{group} SHA256 mismatch: {name}")


def http_json(url, payload=None, lfs=False):
    media = "application/vnd.git-lfs+json" if lfs else "application/json"
    headers = {"Accept": media}
    data = None
    if payload is not None:
        headers["Content-Type"] = media
        data = json.dumps(payload).encode("utf-8")
    token = os.environ.get("AISTUDIO_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def lfs_pointer(data):
    text = data.decode("utf-8")
    require(text.startswith("version https://git-lfs"), "Unexpected AIStudio file encoding")
    pointer = {}
    for line in text.splitlines():
        if line.startswith("oid sha256:"):
            pointer["oid"] = line[len("oid sha256:") :].strip()
        elif line.startswith("size "):
            pointer["size"] = int(line[len("size ") :].strip())
    require("oid" in pointer and "size" in pointer, "Malformed Git LFS pointer")
    return pointer


def download_checkpoint_from_aistudio(revision=AISTUDIO_REVISION):
    """Download the verified checkpoint from AIStudio Git LFS at a fixed revision.

    Uses the public AIStudio Gitea contents API plus the Git LFS batch API, then checks
    every file against asset_manifest.json. Any network, size or SHA256 mismatch stops.
    """
    manifest = read_json(MANIFEST_PATH)
    contents_api = f"https://git.aistudio.baidu.com/api/v1/repos/{AISTUDIO_REPO_ID}/contents"
    files = {}
    pointers = {}
    for name in MODEL_FILES:
        remote = f"{AISTUDIO_CHECKPOINT_DIR}/{name}"
        entry = http_json(f"{contents_api}/{remote}?ref={revision}")
        require(entry.get("type") == "file", f"AIStudio path is not a file: {remote}")
        data = base64.b64decode(entry["content"])
        if data.startswith(b"version https://git-lfs"):
            pointers[name] = lfs_pointer(data)
        else:
            files[name] = data
    if pointers:
        batch = http_json(
            f"{AISTUDIO_GIT_URL}/info/lfs/objects/batch",
            {
                "operation": "download",
                "transfers": ["basic"],
                "objects": [{"oid": item["oid"], "size": item["size"]} for item in pointers.values()],
            },
            lfs=True,
        )
        links = {
            item["oid"]: item["actions"]["download"]["href"] for item in batch.get("objects", []) if "actions" in item
        }
        for name, pointer in pointers.items():
            require(pointer["oid"] in links, f"AIStudio LFS object unavailable: {name}")
            with urllib.request.urlopen(links[pointer["oid"]], timeout=300) as response:
                files[name] = response.read()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    require(
        set(files) == set(MODEL_FILES),
        f"Incomplete AIStudio checkpoint files: {sorted(set(MODEL_FILES) - set(files))}",
    )
    for name, data in files.items():
        expected = manifest["model"][name]
        require(len(data) == expected["bytes"], f"Downloaded size mismatch: {name}")
        require(hashlib.sha256(data).hexdigest() == expected["sha256"], f"Downloaded SHA256 mismatch: {name}")
    for name, data in files.items():
        (MODEL_DIR / name).write_bytes(data)
    print(f"Downloaded verified checkpoint from AIStudio {AISTUDIO_REPO_ID} @ {revision[:12]}")


def download_corpus(path):
    if path.is_file() and sha256_file(path) == CORPUS_SHA256:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(CORPUS_URL, timeout=120) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    require(digest == CORPUS_SHA256, f"Corpus SHA256 mismatch: {digest}")
    path.write_bytes(data)


def train_tokenizer(text, path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=CONFIG["vocab_size"],
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator([text], trainer=trainer)
    require(tokenizer.get_vocab_size() == CONFIG["vocab_size"], "Unexpected tokenizer vocabulary size")
    tokenizer.save(str(path))


def prepare_dataset(force):
    import numpy as np

    download_corpus(DATA_DIR / "input.txt")
    text = (DATA_DIR / "input.txt").read_text(encoding="utf-8")
    split = text.rfind("\n", 0, int(len(text) * 0.9)) + 1
    require(split > 0, "Could not find a 90% split boundary")
    train_text, val_text = text[:split], text[split:]

    tokenizer_path = DATA_DIR / "tokenizer.json"
    if force or not tokenizer_path.is_file():
        train_tokenizer(train_text, tokenizer_path)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    require(tokenizer.get_vocab_size() == CONFIG["vocab_size"], "Tokenizer vocabulary does not match config")
    train_ids = np.asarray(tokenizer.encode(train_text, add_special_tokens=False).ids, dtype=np.int32)
    val_ids = np.asarray(tokenizer.encode(val_text, add_special_tokens=False).ids, dtype=np.int32)
    require(train_ids.size > CHECKPOINT_STEPS * BATCH_SIZE * SEQ_LEN + SEQ_LEN, "Training split is too small")
    require(val_ids.size >= BATCH_SIZE * SEQ_LEN, "Validation split is too small")

    np.save(DATA_DIR / "train_ids.npy", train_ids)
    np.save(DATA_DIR / "val_ids.npy", val_ids)
    np.save(DATA_DIR / "inference_ids.npy", val_ids[: BATCH_SIZE * SEQ_LEN].reshape(BATCH_SIZE, SEQ_LEN))

    import tokenizers

    write_json(
        DATA_DIR / "dataset_info.json",
        {
            "dataset": "Tiny Shakespeare",
            "source_url": CORPUS_URL,
            "corpus_sha256": CORPUS_SHA256,
            "split": "0.9 of characters, aligned to a newline",
            "split_char_index": split,
            "tokenizer": "byte-level BPE trained on the training split",
            "tokenizer_version": tokenizers.__version__,
            "vocab_size": tokenizer.get_vocab_size(),
            "train_tokens": int(train_ids.size),
            "val_tokens": int(val_ids.size),
            "inference_shape": [BATCH_SIZE, SEQ_LEN],
            "seed": SEED,
        },
    )
    return train_ids


def checkpoint_batch(np, ids, step):
    span = ids.size - SEQ_LEN - 1
    start = ((step - 1) * BATCH_SIZE * SEQ_LEN) % span
    return np.stack(
        [ids[start + index * SEQ_LEN : start + index * SEQ_LEN + SEQ_LEN] for index in range(BATCH_SIZE)]
    ).astype("int64")


def train_checkpoint(train_ids, device):
    import numpy as np
    import paddle

    from paddleformers.transformers.diff_transformer.configuration import (
        DiffTransformerConfig,
    )
    from paddleformers.transformers.diff_transformer.modeling import (
        DiffTransformerForCausalLM,
    )

    paddle.set_device(device)
    paddle.seed(SEED)

    config = DiffTransformerConfig(**CONFIG)
    model = DiffTransformerForCausalLM(config)
    optimizer = paddle.optimizer.AdamW(
        learning_rate=LEARNING_RATE, parameters=model.parameters(), weight_decay=WEIGHT_DECAY
    )
    model.train()

    losses = {}
    started = time.perf_counter()
    for step in range(1, CHECKPOINT_STEPS + 1):
        ids = paddle.to_tensor(checkpoint_batch(np, train_ids, step))
        loss, _ = model(ids, labels=ids, attention_mask=paddle.ones(ids.shape, dtype="int64"))
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        if step == 1 or step % 50 == 0 or step == CHECKPOINT_STEPS:
            losses[step] = float(loss.item())
            print(f"CHECKPOINT_STEP {step} loss={losses[step]:.6f}", flush=True)
    elapsed = time.perf_counter() - started
    if paddle.device.is_compiled_with_cuda() and str(paddle.get_device()).startswith("gpu"):
        paddle.device.synchronize()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paddle.save(model.state_dict(), str(MODEL_DIR / "model_state.pdparams"))
    write_json(MODEL_DIR / "config.json", CONFIG)
    write_json(
        MODEL_DIR / "train_info.json",
        {
            "note": (
                "Self-trained tiny checkpoint for CINN comparison; not an official pretrained weight "
                "or a reduced official checkpoint."
            ),
            "device": device,
            "seed": SEED,
            "steps": CHECKPOINT_STEPS,
            "batch_size": BATCH_SIZE,
            "seq_len": SEQ_LEN,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "AdamW",
            "dtype": "float32",
            "losses": {str(k): v for k, v in losses.items()},
            "elapsed_seconds": elapsed,
            "num_parameters": int(sum(int(p.numel()) for p in model.parameters())),
        },
    )
    return model


def parameter_manifest(model):
    import paddle

    state = paddle.load(str(MODEL_DIR / "model_state.pdparams"))
    parameters = {}
    for name, tensor in state.items():
        array = tensor.numpy()
        parameters[name] = {
            "shape": list(array.shape),
            "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    require(
        sorted(parameters) == sorted(model.state_dict().keys()),
        "Saved state_dict keys differ from a freshly constructed model",
    )
    return {
        "format": "paddle.state_dict",
        "parameters": parameters,
        "num_parameters": int(sum(int(tensor.numel()) for tensor in state.values())),
    }


def verify_checkpoint():
    import paddle

    from paddleformers.transformers.diff_transformer.configuration import (
        DiffTransformerConfig,
    )
    from paddleformers.transformers.diff_transformer.modeling import (
        DiffTransformerForCausalLM,
    )

    sys.path.insert(0, str(REPO / "tests" / "cinn"))
    from checkpoint_utils import strict_set_state_dict

    paddle.set_device("cpu")
    config = DiffTransformerConfig(**read_json(MODEL_DIR / "config.json"))
    model = DiffTransformerForCausalLM(config)
    strict_set_state_dict(model, paddle.load(str(MODEL_DIR / "model_state.pdparams")))
    require(all(str(p.dtype) == "paddle.float32" for p in model.parameters()), "Checkpoint must be FP32")
    input_ids = paddle.to_tensor([[1, 2, 3, 4]])
    with paddle.no_grad():
        logits = model(input_ids)
    require(tuple(logits.shape) == (1, 4, CONFIG["vocab_size"]), "Loaded model produced an unexpected logits shape")
    require(bool(paddle.isfinite(logits).all().item()), "Loaded model produced nonfinite logits")
    return model


def write_manifests(model):
    write_json(MODEL_DIR / "manifest.json", parameter_manifest(model))
    manifest = {
        "source": {
            "dataset": "Tiny Shakespeare",
            "dataset_url": CORPUS_URL,
            "dataset_sha256": CORPUS_SHA256,
            "checkpoint": "self-trained tiny checkpoint (Tiny Shakespeare, CPU, seed 42, 300 steps), hosted on AIStudio",
            "note": (
                "These assets are generated locally and are not official pretrained weights. "
                "The verified checkpoint is published at the AIStudio repo below."
            ),
            "aistudio": {
                "repo_id": AISTUDIO_REPO_ID,
                "git_url": AISTUDIO_GIT_URL,
                "revision": AISTUDIO_REVISION,
                "checkpoint_path": "checkpoint/model_state.pdparams",
                "config_path": "checkpoint/config.json",
                "tokenizer_path": "tokenizer/tokenizer.json",
                "comparison_path": "scripts/comparison/comparison.json",
            },
        },
        "config": {
            **CONFIG,
            "seed": SEED,
            "dtype": "float32",
            "batch_size": BATCH_SIZE,
            "seq_len": SEQ_LEN,
            "checkpoint_steps": CHECKPOINT_STEPS,
            "optimizer": "AdamW(learning_rate=1e-3, weight_decay=0.01)",
        },
        "model": {name: file_entry(MODEL_DIR / name) for name in MODEL_FILES},
        "data": {f"tiny_shakespeare/{name}": file_entry(DATA_DIR / name) for name in DATA_FILES},
    }
    write_json(MANIFEST_PATH, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Regenerate the dataset and checkpoint")
    parser.add_argument(
        "--device", default="cpu", help="Device used to train the checkpoint; CPU by default to avoid occupying a GPU"
    )
    parser.add_argument(
        "--checkpoint-source",
        choices=["aistudio", "train"],
        default="aistudio",
        help="Download the verified checkpoint from AIStudio, or reproduce it locally on CPU",
    )
    parser.add_argument(
        "--revision", default=AISTUDIO_REVISION, help="Fixed AIStudio revision used for the checkpoint"
    )
    args = parser.parse_args()

    if not args.force and assets_complete():
        print(f"Assets already complete: {MANIFEST_PATH}")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        verify_group("data", ASSETS / "datasets")
        data_ready = True
    except ValueError:
        data_ready = False
    if args.force or not data_ready:
        train_ids = prepare_dataset(True)
    else:
        import numpy as np

        train_ids = np.load(DATA_DIR / "train_ids.npy")
    verify_group("data", ASSETS / "datasets")

    try:
        verify_group("model", MODEL_DIR)
        model_ready = True
    except ValueError:
        model_ready = False
    state_path = MODEL_DIR / "model_state.pdparams"
    expected_sha256 = read_json(MANIFEST_PATH)["model"]["model_state.pdparams"]["sha256"]
    if args.force or not model_ready:
        if args.checkpoint_source == "aistudio":
            download_checkpoint_from_aistudio(args.revision)
        else:
            train_checkpoint(train_ids, args.device)
            require(
                sha256_file(state_path) == expected_sha256,
                "Local training did not reproduce the documented checkpoint; keep the pinned environment",
            )
    model = verify_checkpoint()

    write_manifests(model)
    require(assets_complete(), "Generated assets do not match the manifest")
    print(f"Asset manifest: {MANIFEST_PATH}")
    print(f"Checkpoint: {MODEL_DIR / 'model_state.pdparams'}")
    print(f"Dataset: {DATA_DIR}")


if __name__ == "__main__":
    main()
