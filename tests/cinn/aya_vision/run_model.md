# Aya Vision CINN entry

Checkpoint files, prepared batches and the listed source config/index metadata are required and hash-checked. Raw source references are optional provenance: a source file with a declared SHA256 is checked when present. Missing optional sources and references without a checksum print `SKIP`; `ASSETS_OK` reports verified and skipped counts.

This entry uses the verified v4 runner for the real text4/vision2 prefix checkpoint, FP32, fixed 1024-token multimodal batches and full image/text forward. Set `CHECKPOINT_DIR` to the external checkpoint and `CINN_RESOURCE_DIR` to the external root containing `data/fixed_1024_20261124T0727Z` and `metadata/`. The manifest fixes all small metadata and batch identities; weights and images stay outside the PR.

This branch contains the Aya Vision v4 modeling, processor and SigLIP fixes.
`run_model_cinn.sh` requires GPU0 and checks the real CINN compile marker. Set
`TIMEOUT_S` to bound a run. No KV-cache decode or full-model quality claim is
made.

```bash
export PYTHON_BIN=python3 CHECKPOINT_DIR=/path/to/aya-vision-8b-text4-vision2
export CINN_RESOURCE_DIR=/path/to/aya-vision-assets
RESULTS_DIR=/tmp/aya-vision-dynamic bash tests/cinn/aya_vision/run_model.sh
RESULTS_DIR=/tmp/aya-vision-cinn bash tests/cinn/aya_vision/run_model_cinn.sh
```

## Verified AI Studio checkpoint

This PR uses **`sainalu/aya_vision_originalwidth_fp16_4text_2vis`**, uploaded and verified on 2026-12-02. It retains **4 text layers and 2 vision layers** at the original model width, with **FP16 checkpoint storage**. The weight bytes are the same as the recorded validation checkpoint.

Download the complete checkpoint with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/aya_vision_originalwidth_fp16_4text_2vis', revision='master', local_dir='/path/to/aya_vision_originalwidth_fp16_4text_2vision')
```

Set `CHECKPOINT_DIR=/path/to/aya_vision_originalwidth_fp16_4text_2vision`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files. The preprocessed training/evaluation NPZ data remains a separate external input, specified below through the data/resource environment variables.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 4287676320 | `e1ea41b4dc38d3f4023d0ca1222db5e0dafd09de32c6a4842cf8b30475047b10` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/aya_vision_originalwidth_fp16_4text_2vis/media/upload_manifest.json).

Recorded dynamic and CINN training logs contain all 500 loss steps per mode. The corresponding inference directory contains the recorded inputs, outputs and performance logs. [Training logs](https://git.aistudio.baidu.com/sainalu/aya_vision_originalwidth_fp16_4text_2vis/src/branch/master/scripts/train_log) · [Inference data and logs](https://git.aistudio.baidu.com/sainalu/aya_vision_originalwidth_fp16_4text_2vis/src/branch/master/scripts/infer_log)

The recorded 500-step training timing uses steps 1–499 for both modes:
3.2585 samples/s dynamically and 3.3474 samples/s with CINN (+2.73%). The
first step is retained separately because CINN includes compilation there.

AI Studio rejects the `.log` suffix. `dy.txt` and `cinn.txt` preserve the original log bytes, and `logs.tgz` preserves the original `dy.log` and `cinn.log` filenames. Extract the archive in its downloaded directory with `tar -xzf logs.tgz`. Large NPZ files use `.lfs.npz` filenames under the existing repository LFS rules. `metadata.json` records their original filenames and SHA256 values.
