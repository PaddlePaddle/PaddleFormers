"""Strict original-weight loading and compilation boundary for T5Gemma CINN tests."""

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

from common import checked_file, decode_tensor, iter_checkpoint_tensors, sha256


def checkpoint_header(path):
    with Path(path).open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if not 2 <= length <= 16 * 1024 * 1024:
            raise ValueError("invalid safetensors header")
        return json.loads(stream.read(length)), 8 + length


def expand_statements(statements, layer_counts):
    expanded = []
    for statement in statements:
        if "$LAYER_ID" not in statement:
            expanded.append(statement)
            continue
        for marker, count in layer_counts:
            if marker in statement:
                for index in range(count):
                    expanded.append(statement.replace("$LAYER_ID", str(index)))
                break
        else:
            raise ValueError(f"unknown layered AOA statement: {statement}")
    return expanded


def mapping(config, model_class, layer_counts):
    statements = model_class._gen_aoa_config(config)["aoa_statements"]
    rules = []
    for statement in expand_statements(statements, layer_counts):
        match = re.fullmatch(r"([\w.]+)(\^T)? -> ([\w.]+)(?:,.*)?", statement)
        if match is None:
            raise ValueError(f"unsupported conversion statement: {statement}")
        rules.append({"source": match.group(1), "target": match.group(3),
                      "transpose": bool(match.group(2))})
    return rules


def load_model(checkpoint, training):
    import paddle
    from paddleformers.transformers import T5GemmaConfig, T5GemmaForConditionalGeneration

    checkpoint = Path(checkpoint).resolve()
    manifest = json.loads(checked_file(checkpoint / "checkpoint_manifest.json").read_text())
    original = json.loads((checkpoint / "config.json").read_text())
    config = T5GemmaConfig(**original)
    for subconfig in (config, config.encoder, config.decoder):
        subconfig._attn_implementation = "eager"
        subconfig.use_cache = False
        subconfig.dtype = "float32"
        subconfig.tensor_parallel_degree = 1
        subconfig.tensor_model_parallel_size = 1
        subconfig.sequence_parallel = False
        subconfig.use_fused_head_and_loss_fn = False
        subconfig.use_filtered_label_loss = False
        for name in ("attention_dropout", "dropout_rate", "classifier_dropout_rate"):
            if hasattr(subconfig, name):
                setattr(subconfig, name, 0.0)
    target_device = paddle.get_device()
    model = T5GemmaForConditionalGeneration(config)
    model.tie_weights()
    parameters = model.state_dict()
    rules = mapping(
        config,
        T5GemmaForConditionalGeneration,
        [
            ("model.encoder.layers", config.encoder.num_hidden_layers),
            ("model.decoder.layers", config.decoder.num_hidden_layers),
        ],
    )
    targets = {rule["target"] for rule in rules}
    if len(targets) != len(rules) or targets != set(parameters):
        raise ValueError(f"Paddle mapping incomplete: missing={sorted(set(parameters) - targets)} "
                         f"unexpected={sorted(targets - set(parameters))}")
    by_source = {}
    for rule in rules:
        by_source.setdefault(rule["source"], []).append(rule)
    loaded_targets = set()
    records = []
    needed = set(by_source)
    for source_name, entry, raw in iter_checkpoint_tensors(checkpoint, manifest, needed):
        digest = hashlib.sha256(raw).hexdigest()
        array = decode_tensor(raw, entry)
        for rule in by_source[source_name]:
            converted = np.ascontiguousarray(array.T if rule["transpose"] else array)
            parameter = parameters[rule["target"]]
            if list(converted.shape) != list(parameter.shape):
                raise ValueError(f"tensor shape mismatch: {source_name} -> {rule['target']}")
            parameters[rule["target"]].set_value(paddle.to_tensor(converted, dtype="float32"))
            loaded_targets.add(rule["target"])
            records.append({"source": source_name, "target": rule["target"],
                            "transpose": rule["transpose"], "source_dtype": entry["dtype"],
                            "source_sha256": digest,
                            "loaded_fp32_sha256": hashlib.sha256(converted).hexdigest()})
    if loaded_targets != set(parameters):
        raise ValueError(f"strict Paddle load failed: missing={sorted(set(parameters) - loaded_targets)} "
                         f"unexpected={sorted(loaded_targets - set(parameters))}")
    if config.tie_word_embeddings:
        model.tie_weights()
        if model.lm_head.weight is not model.model.decoder.embed_tokens.weight:
            raise ValueError("strict loading broke tied decoder embedding and lm_head")
    if {str(parameter.dtype) for parameter in model.parameters()} != {"paddle.float32"}:
        raise ValueError("all parameters must compute in FP32")
    paddle.set_device(target_device)
    if str(target_device) != "cpu":
        model.to(device=target_device)
    model.train() if training else model.eval()
    report = {
        "model": "t5gemma",
        "checkpoint_kind": manifest.get("kind", "reduced"),
        "strict_loading": True,
        "source_tensors": len(needed),
        "mapped_targets": len(records),
        "all_source_tensor_hashes_verified": True,
        "head_shared": bool(config.tie_word_embeddings),
        "checkpoint_sha256": manifest.get("reduced_weight_sha256") or sha256(checkpoint / manifest["weight_index"]),
        "checkpoint_manifest_sha256": sha256(checkpoint / "checkpoint_manifest.json"),
        "config_sha256": sha256(checkpoint / "config.json"),
        "source_repo": manifest["source_repo"],
        "source_revision": manifest["source_revision"],
        "tensor_mapping": records,
        "parameter_count": sum(int(np.prod(parameter.shape)) for parameter in model.parameters()),
    }
    return model, report

def graph_class():
    import paddle

    class Graph(paddle.nn.Layer):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, labels=None):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits
            if labels is None:
                return logits
            shifted_logits = logits[:, :-1, :]
            shifted_labels = labels[:, 1:]
            loss = paddle.nn.functional.cross_entropy(
                shifted_logits.reshape([-1, shifted_logits.shape[-1]]),
                shifted_labels.reshape([-1]),
                ignore_index=-100,
                reduction="sum",
            )
            count = paddle.sum((shifted_labels != -100).astype("float32"))
            return loss / count

    return Graph
