# ShieldGemma 2 CINN entry

This entry validates the real original text17/vision14 structural prefix in FP32. Set `CHECKPOINT_DIR` to the external checkpoint and `CINN_RESOURCE_DIR` to the external root containing `data/docling-structure-20261201-17x14/{train-batches,eval-batches}`. The asset manifest fixes all checkpoint and batch manifests; no safety accuracy claim is made and no weights/results are committed.

The source baseline is `1d7c2679f24d9d245422afa4d59014cdd9689fd6`, with the ShieldGemma2/Gemma3 CINN patch in this PR. GPU runs require physical GPU0; CPU is dynamic-only. Training uses the real image-policy classifier, binary loss, backward, AdamW and gradient clearing. Inference is fixed image-policy classification, not generation or KV-cache decode.

```bash
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
export CHECKPOINT_DIR=/path/to/shieldgemma2-17text-14vision-bf16
export CINN_RESOURCE_DIR=/path/to/shieldgemma2-assets
RESULTS_DIR=/tmp/shield-dynamic bash tests/cinn/shieldgemma2/run_model.sh
RESULTS_DIR=/tmp/shield-cinn bash tests/cinn/shieldgemma2/run_model_cinn.sh
```

Set `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, and `TIMEOUT_S` to bound a run. CPU is dynamic-only; GPU uses physical GPU0.

## Verified AI Studio checkpoint

This PR uses **`sainalu/shieldgemma2_originalwidth_bf16_17text_1`**, uploaded and verified on 2026-12-02. It retains **17 text layers and 14 vision layers** at the original model width, with **BF16 checkpoint storage**. The weight bytes are the same as the recorded validation checkpoint.

Download the complete checkpoint with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/shieldgemma2_originalwidth_bf16_17text_1', revision='master', local_dir='/path/to/shieldgemma2_originalwidth_bf16_17text_14vision')
```

Set `CHECKPOINT_DIR=/path/to/shieldgemma2_originalwidth_bf16_17text_14vision`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files. The preprocessed training/evaluation NPZ data remains a separate external input, specified below through the data/resource environment variables.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 4994987512 | `a42097879f26cbe270f3eaccf39bea36ababdf6df69847739d0d930199ecf546` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/shieldgemma2_originalwidth_bf16_17text_1/media/upload_manifest.json).

Recorded dynamic and CINN training logs contain all 500 loss steps per mode. The corresponding inference directory contains the recorded inputs, outputs and performance logs. [Training logs](https://git.aistudio.baidu.com/sainalu/shieldgemma2_originalwidth_bf16_17text_1/src/branch/master/scripts/train_log) · [Inference data and logs](https://git.aistudio.baidu.com/sainalu/shieldgemma2_originalwidth_bf16_17text_1/src/branch/master/scripts/infer_log)

AI Studio rejects the `.log` suffix. `dy.txt` and `cinn.txt` preserve the original log bytes, and `logs.tgz` preserves the original `dy.log` and `cinn.log` filenames. Extract the archive in its downloaded directory with `tar -xzf logs.tgz`. Large NPZ files use `.lfs.npz` filenames under the existing repository LFS rules. `metadata.json` records their original filenames and SHA256 values.
