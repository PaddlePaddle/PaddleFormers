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

"""Build the one-off depth-only TeleChat checkpoint and the fixed 64-token inputs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SEQUENCE_LENGTH = 64
TRAIN_SAMPLES = 20
OFFICIAL_LAYERS = 16
REDUCED_LAYERS = 1
SPECIAL_TOKEN_IDS = {"unk": 0, "bos": 1, "eos": 2, "pad": 3}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-config", type=Path, required=True, help="Official TeleChat-1B config.json")
    parser.add_argument("--tokenizer-dir", type=Path, required=True, help="Official TeleChat tokenizer directory")
    parser.add_argument(
        "--source-jsonl",
        type=Path,
        default=REPO / "tests/cinn/minimax/data/gsm8k_24.jsonl",
        help="Fixed text corpus reused from the MiniMax CINN subset",
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("asset_manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Reuse an existing checkpoint after proving it matches the fixed seed, then build inputs only",
    )
    args = parser.parse_args(argv)
    if args.samples <= 0 or args.samples > 24:
        parser.error("samples must be within the fixed corpus size")
    if args.sequence_length <= 1:
        parser.error("sequence-length must exceed one token")
    if not args.data_only and args.checkpoint_dir.exists() and any(args.checkpoint_dir.iterdir()):
        parser.error("checkpoint directory is not empty; initial weights are generated once")
    if args.data_only and not (args.checkpoint_dir / "initial.pdparams").is_file():
        parser.error("--data-only requires an existing initial.pdparams")
    if args.data_dir.exists() and any(args.data_dir.iterdir()):
        parser.error("data directory is not empty; fixed inputs are generated once")
    return args


def build_checkpoint(args):
    import paddle

    from paddleformers.transformers import TelechatForCausalLM
    from tests.cinn.checkpoint_utils import strict_set_state_dict

    config = reduced_config(args)
    paddle.set_device("cpu")
    paddle.set_default_dtype("float32")
    paddle.seed(args.seed)
    model = TelechatForCausalLM(config)
    parameters = sum(int(value.numel()) for value in model.parameters())
    reference = {name: value.clone() for name, value in model.state_dict().items()}
    strict_set_state_dict(model, reference)
    del reference

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paddle.save(model.state_dict(), str(args.checkpoint_dir / "initial.pdparams"))
    config.save_pretrained(str(args.checkpoint_dir))
    state = paddle.load(str(args.checkpoint_dir / "initial.pdparams"), return_numpy=True)
    if any(value.dtype != np.float32 or not np.isfinite(value).all() for value in state.values()):
        raise ValueError("Saved checkpoint is not finite FP32")
    return config, parameters, state


def verify_checkpoint(args):
    """Prove an existing checkpoint is exactly the fixed-seed depth-only initialization."""
    import paddle

    from paddleformers.transformers import TelechatForCausalLM
    from tests.cinn.checkpoint_utils import strict_set_state_dict

    config = reduced_config(args)
    paddle.set_device("cpu")
    paddle.set_default_dtype("float32")
    paddle.seed(args.seed)
    model = TelechatForCausalLM(config)
    parameters = sum(int(value.numel()) for value in model.parameters())
    state = paddle.load(str(args.checkpoint_dir / "initial.pdparams"), return_numpy=True)
    if any(value.dtype != np.float32 or not np.isfinite(value).all() for value in state.values()):
        raise ValueError("Existing checkpoint is not finite FP32")
    strict_set_state_dict(model, state)
    expected = model.state_dict()
    for name, value in expected.items():
        if not np.array_equal(value.numpy(), state[name]):
            raise ValueError(f"Existing checkpoint is not the fixed-seed initialization: {name}")
    return config, parameters, state


def reduced_config(args):
    from paddleformers.transformers import TelechatConfig

    raw = json.loads(args.official_config.read_text())
    if raw.get("n_layer") != OFFICIAL_LAYERS:
        raise ValueError(f"Expected the official {OFFICIAL_LAYERS}-layer config, got {raw.get('n_layer')}")
    raw["n_layer"] = REDUCED_LAYERS
    raw["use_cache"] = False
    config = TelechatConfig.from_dict(raw)
    if config.tie_word_embeddings:
        raise ValueError("The official checkpoint does not share input/output embeddings")
    for key in ("base_seqlen", "training_seqlen", "hidden_size", "ffn_hidden_size", "n_head", "vocab_size"):
        if getattr(config, key) != raw.get(key):
            raise ValueError(f"Official config field was not preserved: {key}")
    return config


def write_checkpoint_readme(args, config, parameters, state):
    weights = args.checkpoint_dir / "initial.pdparams"
    (args.checkpoint_dir / "README.md").write_text(
        "\n".join(
            [
                "# TeleChat depth-only FP32 CINN checkpoint",
                "",
                "Random-init framework-test weights, **not** official TeleChat-1B pretrained weights.",
                "",
                f"- Official config: Tele-AI/TeleChat-1B (`config.json`), decoder layers {OFFICIAL_LAYERS} -> {REDUCED_LAYERS}.",
                "- Width, FFN, heads, vocabulary, RoPE (`base_seqlen`/`training_seqlen`) and the",
                "  official untied embedding/lm_head setting are unchanged.",
                f"- Initialization: `paddle.seed({args.seed})`, CPU, FP32, eager attention.",
                f"- Parameters: {parameters:,}",
                f"- Tensors: {len(state)}",
                f"- `initial.pdparams`: {weights.stat().st_size} bytes, SHA256 `{sha256_file(weights)}`",
                f"- `config.json`: {(args.checkpoint_dir / 'config.json').stat().st_size} bytes, "
                f"SHA256 `{sha256_file(args.checkpoint_dir / 'config.json')}`",
                "",
                "Reproduce with `tests/cinn/telechat/prepare_checkpoint.py`; the checkpoint is generated once.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def build_inputs(args):
    from transformers import AutoTokenizer

    # The upstream tokenizer_config.json swaps eos/unk; the sibling
    # specail_tokens_map.json and the model config agree on the ids below.
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer_dir),
        trust_remote_code=True,
        unk_token="<_unk>",
        bos_token="<_start>",
        eos_token="<_end>",
        pad_token="<_pad>",
    )
    if tokenizer.vocab_size != 120000:
        raise ValueError(f"Unexpected tokenizer vocabulary: {tokenizer.vocab_size}")
    for name, expected in SPECIAL_TOKEN_IDS.items():
        actual = getattr(tokenizer, f"{name}_token_id")
        if actual != expected:
            raise ValueError(f"Special token mismatch: {name}={actual}, expected {expected}")
    rows = [json.loads(line) for line in args.source_jsonl.read_text().splitlines()][: args.samples]
    if len(rows) != args.samples:
        raise ValueError("Fixed corpus is shorter than the requested sample count")
    input_ids, attention_mask, labels = [], [], []
    for row in rows:
        text = row["question"] + "\n" + row["answer"]
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= args.sequence_length:
            raise ValueError("Fixed corpus sample is shorter than the 64-token window")
        window = ids[: args.sequence_length + 1]
        # CriterionLayer consumes labels aligned to each position; no extra shift.
        input_ids.append(window[:-1])
        labels.append(window[1:])
        attention_mask.append([1] * args.sequence_length)
    input_ids = np.asarray(input_ids, dtype="int64")
    labels = np.asarray(labels, dtype="int64")
    attention_mask = np.asarray(attention_mask, dtype="int64")
    if input_ids.min() < 0 or max(input_ids.max(), labels.max()) >= 120000:
        raise ValueError("Token id outside the TeleChat vocabulary")
    if labels.min() == -100:
        raise ValueError("Unexpected ignored label in a fully filled window")

    args.data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.data_dir / "train_inputs.npz",
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    np.savez(
        args.data_dir / "infer_inputs.npz",
        input_ids=input_ids[:1],
        attention_mask=attention_mask[:1],
    )
    tokenizer_files = {}
    for path in sorted(args.tokenizer_dir.iterdir()):
        if path.is_file() and path.name in {
            "tokenizer.model",
            "tokenizer_config.json",
            "tokenization_telechat3.py",
            "specail_tokens_map.json",
        }:
            tokenizer_files[path.name] = dict(bytes=path.stat().st_size, sha256=sha256_file(path))
    meta = dict(
        source=str(args.source_jsonl.relative_to(REPO)),
        source_sha256=sha256_file(args.source_jsonl),
        source_rows=list(range(args.samples)),
        sequence_length=args.sequence_length,
        samples=args.samples,
        tokenizer_class=type(tokenizer).__name__,
        tokenizer_files=tokenizer_files,
        special_token_ids=SPECIAL_TOKEN_IDS,
        special_token_source="specail_tokens_map.json (upstream tokenizer_config.json swaps eos/unk)",
        text_field="question + newline + answer",
        label_policy="labels[i] = token[i + 1]; model consumes aligned next-token labels without shifting",
        padding="none; every window is fully filled (attention_mask all ones)",
        preview_first_ids=input_ids[0, :8].tolist(),
        preview_last_ids=input_ids[-1, :8].tolist(),
    )
    (args.data_dir / "data_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def write_manifest(args, checkpoint_files, data_files):
    entries = []
    for name, path in checkpoint_files + data_files:
        entries.append(
            dict(
                kind="checkpoint" if path.parent == args.checkpoint_dir else "data",
                file=name,
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
            )
        )
    args.manifest.write_text(json.dumps(entries, indent=2) + "\n")
    return entries


def main():
    args = parse_args()
    config, parameters, state = verify_checkpoint(args) if args.data_only else build_checkpoint(args)
    write_checkpoint_readme(args, config, parameters, state)
    meta = build_inputs(args)
    checkpoint_files = [
        (name, args.checkpoint_dir / name) for name in ("initial.pdparams", "config.json", "README.md")
    ]
    data_files = [(name, args.data_dir / name) for name in ("train_inputs.npz", "infer_inputs.npz", "data_meta.json")]
    entries = write_manifest(args, checkpoint_files, data_files)
    print(
        json.dumps(
            {
                "parameters": parameters,
                "tensors": len(state),
                "n_layer": config.n_layer,
                "hidden_size": config.hidden_size,
                "ffn_hidden_size": config.ffn_hidden_size,
                "n_head": config.n_head,
                "num_key_value_heads": config.num_key_value_heads,
                "vocab_size": config.vocab_size,
                "base_seqlen": config.base_seqlen,
                "training_seqlen": config.training_seqlen,
                "tie_word_embeddings": str(config.tie_word_embeddings),
                "samples": meta["samples"],
                "sequence_length": meta["sequence_length"],
                "manifest": entries,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
