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

"""Hash-pinned downloads; ImageNet pixels are never redistributed.

Public repositories need no credential. While the model repository is private, export
AISTUDIO_ACCESS_TOKEN; it is sent to git.aistudio.baidu.com only and never follows a redirect.
"""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

CHUNK = 8 * 1024 * 1024
TOKEN_HOST = "git.aistudio.baidu.com"


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def build_request(url, token=None):
    request = Request(url, headers={"User-Agent": "PaddleFormers-CINN-resource-verifier/1"})
    if token and urlsplit(url).scheme == "https" and urlsplit(url).hostname == TOKEN_HOST:
        # Large files redirect to signed object storage; an unredirected header is not forwarded there.
        request.add_unredirected_header("Authorization", f"token {token}")
    return request


def fetch(entry, destination, opener=urlopen):
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("Refusing symlink destination")
    if destination.exists():
        if destination.stat().st_size != entry["bytes"] or digest_file(destination) != entry["sha256"]:
            raise ValueError(f"Existing asset mismatch: {destination.name}")
        return "existing_verified"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".download-", dir=destination.parent)
    try:
        digest, count, last_report = hashlib.sha256(), 0, time.monotonic()
        request = build_request(entry["url"], os.environ.get("AISTUDIO_ACCESS_TOKEN"))
        with os.fdopen(fd, "wb") as output, opener(request, timeout=60) as response:
            if response.status != 200:
                raise ValueError("Expected a complete HTTP 200 response")
            for block in iter(lambda: response.read(CHUNK), b""):
                count += len(block)
                if count > entry["bytes"]:
                    raise ValueError("Remote file exceeds pinned size")
                digest.update(block)
                output.write(block)
                if time.monotonic() - last_report >= 20:
                    print(f"{destination.name}: {count:,}/{entry['bytes']:,} bytes", flush=True)
                    last_report = time.monotonic()
            if count != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                raise ValueError("Downloaded size or SHA256 mismatch")
            output.flush()
            os.fsync(output.fileno())
        os.link(temporary, destination)  # Atomic, and never overwrites another process's file.
        return "downloaded_verified"
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resource-dir", type=Path, required=True)
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--no-proxy", action="store_true", help="Bypass HTTP(S)_PROXY for this download")
    args = parser.parse_args()
    entries = json.loads(Path(__file__).with_name("asset_manifest.json").read_text())
    for entry in entries:
        if "url" not in entry or (args.weights_only and entry["kind"] != "weight"):
            continue
        root = args.checkpoint_dir if entry["kind"] == "weight" else args.resource_dir
        opener = build_opener(ProxyHandler({})).open if args.no_proxy else urlopen
        status = fetch(entry, root / entry["file"], opener)
        print(json.dumps({"file": entry["file"], "status": status, "sha256": entry["sha256"]}), flush=True)
    print("Downloads verified. Rebuild licensed ImageNet data with prepare_data.py.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Redirected object-storage URLs may be signed; do not expose exception URLs.
        print(f"Resource download failed: {type(error).__name__}", flush=True)
        raise SystemExit(1)
