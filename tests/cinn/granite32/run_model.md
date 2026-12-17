# Granite 3.2 CINN entry

The comparison requires the dynamic result first and the CINN result second. Legacy JSON without `logits_file` uses the adjacent `.logits.npz` archive, falling back to the earlier `.npz` filename. The comparison and asset verifier support both script execution and package imports.

This directory validates the original-width two-layer checkpoint with BF16 storage and FP32 computation used by the CINN acceptance run. It does not include weights, NPZ batches, logs, or benchmark results.

Set `CHECKPOINT_DIR` to the downloaded `granite32_originalwidth_bf16_2text`
directory and `CINN_RESOURCE_DIR` to the external CINN asset root containing
`data/causal-128/{train,eval}`. Both checkpoint and batch manifests are
checked before execution. The PR contains the Granite source change in
`paddleformers/transformers/granite/modeling.py` and its regression test.

```bash
export CHECKPOINT_DIR=/path/to/granite32_originalwidth_bf16_2text
export CINN_RESOURCE_DIR=/path/to/granite-assets
RESULTS_DIR=/tmp/granite-dynamic bash tests/cinn/granite32/run_model.sh
RESULTS_DIR=/tmp/granite-cinn bash tests/cinn/granite32/run_model_cinn.sh
```

Use `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, `TIMEOUT_S`, `DEVICE=cpu`, and `PYTHON_BIN` for bounded smoke runs. CPU supports dynamic mode only; GPU mode requires physical GPU0. Training includes forward, loss, backward, AdamW, and gradient clearing. Inference is fixed-sequence full-logit prefill and does not claim autoregressive decode performance.

## Verified AI Studio checkpoint

This PR uses **`sainalu/granite32_originalwidth_bf16_2text`**, uploaded and verified on 2026-12-02. It retains **2 text layers and 0 vision layers** at the original model width, with **BF16 checkpoint storage**. The weight bytes are the same as the recorded validation checkpoint.

Download the complete checkpoint with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/granite32_originalwidth_bf16_2text', revision='master', local_dir='/path/to/granite32_originalwidth_bf16_2text')
```

Set `CHECKPOINT_DIR=/path/to/granite32_originalwidth_bf16_2text`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

The preprocessed training and evaluation batches are available in the same AI
Studio repository under `data/causal-128/train/` and
`data/causal-128/eval/`. Download them with the checkpoint or separately:

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(
    repo_id="sainalu/granite32_originalwidth_bf16_2text",
    revision="master",
    allow_patterns=["data/causal-128/**"],
    local_dir="/path/to/granite-assets",
)
```

Set `CINN_RESOURCE_DIR=/path/to/granite-assets` (or the checkpoint repository
root when both are downloaded together). The manifest pins the four training
and four evaluation batches, and `verify_assets.py` checks them before
execution.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 444631256 | `7a32710fc919f80abcbf25eb93c797b8a87292eadfc1787edddfdbc8b3984cc8` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/granite32_originalwidth_bf16_2text/media/upload_manifest.json).

Recorded dynamic and CINN training logs contain all 500 loss steps per mode. The corresponding inference directory contains the recorded inputs, outputs and performance logs. [Training logs](https://git.aistudio.baidu.com/sainalu/granite32_originalwidth_bf16_2text/src/branch/master/scripts/train_log) · [Inference data and logs](https://git.aistudio.baidu.com/sainalu/granite32_originalwidth_bf16_2text/src/branch/master/scripts/infer_log)

The recorded 500-step training timing uses steps 1–499 for both modes:
81.9811 samples/s dynamically and 97.7343 samples/s with CINN (+19.22%). The
first step is retained separately because CINN includes compilation there.

AI Studio rejects the `.log` suffix. `dy.txt` and `cinn.txt` preserve the original log bytes, and `logs.tgz` preserves the original `dy.log` and `cinn.log` filenames. Extract the archive in its downloaded directory with `tar -xzf logs.tgz`. Large NPZ files use `.lfs.npz` filenames under the existing repository LFS rules. `metadata.json` records their original filenames and SHA256 values.

After both modes complete, compare their result files with the model's comparison entry. The comparison requires matching checkpoint, input and run metadata. Training uses a final-10%-window mean absolute loss tolerance of `0.001` and also reports the full-run maximum difference. Inference compares all saved logits with absolute tolerance `0.0001`.

```bash
python tests/cinn/granite32/compare_results.py /tmp/granite-dynamic-train.json /tmp/granite-cinn-train.json
python tests/cinn/granite32/compare_results.py /tmp/granite-dynamic-eval.json /tmp/granite-cinn-eval.json
```

Inference writes the associated `.logits.npz` file and its checksum in the result JSON. Each record marks warmup steps, and `steady_mean_step_s` and `steady_samples_per_second` exclude them.
