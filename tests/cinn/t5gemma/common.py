import hashlib
import json
from pathlib import Path


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError(f"refusing to overwrite result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checked_file(path, expected_hash=None, expected_bytes=None):
    path = Path(path).resolve()
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty asset: {path}")
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise ValueError(f"asset size mismatch: {path}")
    if expected_hash and sha256(path) != expected_hash:
        raise ValueError(f"asset hash mismatch: {path}")
    return path


def load_batches(directory, checkpoint, split):
    directory = Path(directory).resolve()
    manifest = json.loads(checked_file(directory / "manifest.json").read_text())
    if manifest.get("checkpoint_config_sha256") != sha256(Path(checkpoint) / "config.json"):
        raise ValueError("batch and checkpoint configs differ")
    import numpy as np

    batches = []
    entries = [entry for entry in manifest["batches"] if entry["split"] == split]
    if not entries:
        raise ValueError(f"no fixed batches for split: {split}")
    for entry in entries:
        path = checked_file(directory / entry["file"], entry["sha256"])
        with np.load(path, allow_pickle=False) as archive:
            batch = {name: archive[name] for name in archive.files}
        batches.append(batch)
    return batches, manifest, entries


def checkpoint_header(path):
    import struct

    with Path(path).open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if not 2 <= length <= 16 * 1024 * 1024:
            raise ValueError("invalid safetensors header")
        return json.loads(stream.read(length)), 8 + length


def decode_tensor(raw, entry):
    import numpy as np

    if entry["dtype"] == "BF16":
        array = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif entry["dtype"] in ("F16", "F32", "F64"):
        array = np.frombuffer(raw, dtype={"F16": "<f2", "F32": "<f4", "F64": "<f8"}[entry["dtype"]]).astype(np.float32)
    else:
        raise ValueError(f"unsupported tensor dtype: {entry['dtype']}")
    array = array.reshape(entry["shape"])
    if not np.isfinite(array).all():
        raise ValueError("nonfinite source tensor")
    return array


def iter_checkpoint_tensors(checkpoint, manifest, needed_sources):
    checkpoint = Path(checkpoint).resolve()
    needed_sources = set(needed_sources)
    if manifest.get("kind") == "full":
        if manifest.get("source_config_sha256") and sha256(checkpoint / "config.json") != manifest["source_config_sha256"]:
            raise ValueError("full checkpoint config hash mismatch")
        weight_files = manifest["weight_files"]
        for name, entry in weight_files.items():
            checked_file(checkpoint / name, entry["sha256"], entry["bytes"])
        index = json.loads(checked_file(checkpoint / manifest["weight_index"]).read_text())
        weight_map = index["weight_map"]
        sources = set(weight_map)
        missing = needed_sources - sources
        if missing:
            raise ValueError(f"checkpoint index missing sources: {sorted(missing)[:5]}")
        extras = sources - needed_sources
        prefixes = manifest.get("ignored_key_prefixes", [])
        unexplained = [key for key in extras if not any(key.startswith(prefix) for prefix in prefixes)]
        if unexplained:
            raise ValueError(f"unexpected checkpoint tensors: {sorted(unexplained)[:5]}")
        if manifest.get("retained_keys") is not None and set(manifest["retained_keys"]) != needed_sources:
            raise ValueError("checkpoint manifest retained keys do not match AOA sources")
        by_shard = {}
        for name in needed_sources:
            by_shard.setdefault(weight_map[name], []).append(name)
        for shard in sorted(by_shard):
            path = checkpoint / shard
            header, data_offset = checkpoint_header(path)
            with path.open("rb") as stream:
                for name in sorted(by_shard[shard]):
                    entry = header[name]
                    first, last = entry["data_offsets"]
                    stream.seek(data_offset + first)
                    raw = stream.read(last - first)
                    yield name, entry, raw
    else:
        weights = checked_file(checkpoint / manifest["reduced_weight_file"],
                               manifest["reduced_weight_sha256"], manifest["reduced_weight_bytes"])
        header, data_offset = checkpoint_header(weights)
        sources = set(header) - {"__metadata__"}
        if needed_sources != sources:
            raise ValueError(f"reduced checkpoint mapping mismatch: missing={sorted(needed_sources - sources)[:5]} "
                             f"unexpected={sorted(sources - needed_sources)[:5]}")
        if set(manifest["retained_keys"]) != sources:
            raise ValueError("checkpoint manifest retained keys do not match safetensors header")
        with weights.open("rb") as stream:
            for name in sorted(needed_sources):
                entry = header[name]
                first, last = entry["data_offsets"]
                stream.seek(data_offset + first)
                raw = stream.read(last - first)
                yield name, entry, raw
