import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def check(path, entry):
    if (not path.is_file() or ("bytes" in entry and path.stat().st_size != entry["bytes"])
            or digest(path) != entry["sha256"]):
        raise ValueError(f"asset mismatch: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("resource", type=Path)
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).parent / "asset_manifest.json").read_text())
    if manifest["model"] != args.model:
        raise ValueError(f"unexpected asset manifest model: {manifest['model']}")
    roots = {"checkpoint": args.checkpoint.resolve(), "resource": args.resource.resolve()}
    by_key = {}
    for entry in manifest["files"]:
        path = roots[entry["root"]] / entry["path"]
        check(path, entry)
        by_key[(entry["root"], entry["path"])] = entry
    for entry in manifest["files"]:
        if not entry.get("manifest"):
            continue
        path = roots[entry["root"]] / entry["path"]
        data = json.loads(path.read_text())
        # Validate only fixed checkpoint/data assets, not optional model-card or
        # metadata files that may change later.
        if "weight_files" in data:
            for name, nested in data["weight_files"].items():
                check(path.parent / name, nested)
        else:
            for name, nested in data.get("files", {}).items():
                if isinstance(nested, dict) and "bytes" in nested and "sha256" in nested:
                    check(path.parent / name, nested)
        for batch in data.get("batches", []):
            check(path.parent / batch["file"], batch)
        source = data.get("source")
        if isinstance(source, dict) and source.get("file") and source.get("bytes"):
            source_path = path.parent.parent / source["file"]
            if source_path.is_file():
                check(source_path, source)
        if "reduced_weight_sha256" in data:
            weight_entry = by_key[("checkpoint", data["reduced_weight_file"])]
            if (weight_entry["sha256"] != data["reduced_weight_sha256"]
                    or weight_entry["bytes"] != data["reduced_weight_bytes"]):
                raise ValueError("checkpoint manifest weight hash does not match asset manifest")
        if "retained_tensor_count" in data and "retained_keys" in data:
            if data["retained_tensor_count"] != len(data["retained_keys"]):
                raise ValueError("checkpoint manifest retained tensor count mismatch")
        if "source_config_sha256" in data and data.get("kind") == "full":
            config_entry = by_key[("checkpoint", "config.json")]
            if config_entry["sha256"] != data["source_config_sha256"]:
                raise ValueError("full checkpoint config hash mismatch")
        if "checkpoint_config_sha256" in data:
            config_entry = by_key[("checkpoint", "config.json")]
            if config_entry["sha256"] != data["checkpoint_config_sha256"]:
                raise ValueError("batch manifest checkpoint config hash mismatch")
    print(f"ASSETS_OK model={args.model} files={len(manifest['files'])}")


if __name__ == "__main__":
    main()
