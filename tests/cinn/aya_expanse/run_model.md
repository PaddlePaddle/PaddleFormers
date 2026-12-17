# Aya Expanse CINN entry

The comparison requires the dynamic result first and the CINN result second. Legacy JSON without `logits_file` uses the adjacent `.logits.npz` archive, falling back to the earlier `.npz` filename. The comparison and asset verifier support both script execution and package imports.

This entry runs the verified original-width two-layer Aya Expanse checkpoint with FP16 storage and FP32 computation. Set `CHECKPOINT_DIR` to the external downloaded `aya_expanse_originalwidth_fp16_2text` directory and `CINN_RESOURCE_DIR` to the external asset root containing `data/causal-128-20261124-a/{train,eval}` and the pinned metadata directory. The manifest and original source config/index hashes are checked before model loading.

The PR contains the Cohere static-head fix. Training uses the v1 code policy,
while production inference used the v2 policy with parallel-matmul fusion
disabled. This entry is a fixed-sequence prefill/optimizer regression and
makes no decode or full-model claim.

```bash
export CHECKPOINT_DIR=/path/to/aya_expanse_originalwidth_fp16_2text
export CINN_RESOURCE_DIR=/path/to/aya-expanse-assets
RESULTS_DIR=/tmp/aya-expanse-dynamic bash tests/cinn/aya_expanse/run_model.sh
RESULTS_DIR=/tmp/aya-expanse-cinn bash tests/cinn/aya_expanse/run_model_cinn.sh
```

Use `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, `TIMEOUT_S`, and `DEVICE=cpu` for bounded runs. GPU runs require physical GPU0; CPU supports dynamic mode only. External weights and data are intentionally excluded from the PR.

## Verified AI Studio checkpoint

This PR uses **`sainalu/aya_expanse_originalwidth_fp16_2text`**, uploaded and verified on 2026-12-02. It retains **2 text layers and 0 vision layers** at the original model width, with **FP16 checkpoint storage**. The weight bytes are the same as the recorded validation checkpoint.

Download the complete checkpoint with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/aya_expanse_originalwidth_fp16_2text', revision='master', local_dir='/path/to/aya_expanse_originalwidth_fp16_2text')
```

Set `CHECKPOINT_DIR=/path/to/aya_expanse_originalwidth_fp16_2text`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

The preprocessed batches and their pinned source metadata are available in the
same AI Studio repository under `data/causal-128-20261124-a/` and
`metadata/8ecc5547085e9fe2fab9a7afcf4f68bd23af006b/`. Download them with the
checkpoint or separately:

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(
    repo_id="sainalu/aya_expanse_originalwidth_fp16_2text",
    revision="master",
    allow_patterns=[
        "data/causal-128-20261124-a/**",
        "metadata/8ecc5547085e9fe2fab9a7afcf4f68bd23af006b/**",
    ],
    local_dir="/path/to/aya-expanse-assets",
)
```

Set `CINN_RESOURCE_DIR=/path/to/aya-expanse-assets` (or the checkpoint
repository root when both are downloaded together). The verifier checks the
four training and four evaluation batches together with the pinned original
config and index metadata.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 2969593864 | `dce8fa5177ce38c108866043b994c12fb119db7d7a4190f1624181b445f9d0d2` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/aya_expanse_originalwidth_fp16_2text/media/upload_manifest.json).

Recorded dynamic and CINN training logs contain all 500 loss steps per mode. The corresponding inference directory contains the recorded inputs, outputs and performance logs. [Training logs](https://git.aistudio.baidu.com/sainalu/aya_expanse_originalwidth_fp16_2text/src/branch/master/scripts/train_log) · [Inference data and logs](https://git.aistudio.baidu.com/sainalu/aya_expanse_originalwidth_fp16_2text/src/branch/master/scripts/infer_log)

The recorded 500-step training timing uses steps 1–499 for both modes:
16.8000 samples/s dynamically and 17.0828 samples/s with CINN (+1.68%). The
first step is retained separately because CINN includes compilation there.

AI Studio rejects the `.log` suffix. `dy.txt` and `cinn.txt` preserve the original log bytes, and `logs.tgz` preserves the original `dy.log` and `cinn.log` filenames. Extract the archive in its downloaded directory with `tar -xzf logs.tgz`. Large NPZ files use `.lfs.npz` filenames under the existing repository LFS rules. `metadata.json` records their original filenames and SHA256 values.

After both modes complete, compare their result files with the model's comparison entry. The comparison requires matching checkpoint, input and run metadata. Training uses a final-10%-window mean absolute loss tolerance of `0.001` and also reports the full-run maximum difference. Inference compares all saved logits with absolute tolerance `0.0001`.

```bash
python tests/cinn/aya_expanse/compare_results.py /tmp/aya-expanse-dynamic-train.json /tmp/aya-expanse-cinn-train.json
python tests/cinn/aya_expanse/compare_results.py /tmp/aya-expanse-dynamic-eval.json /tmp/aya-expanse-cinn-eval.json
```

Inference writes the associated `.logits.npz` file and its checksum in the result JSON. Each record marks warmup steps, and `steady_mean_step_s` and `steady_samples_per_second` exclude them.

The checkpoint, prepared batches and source config/index files listed in `asset_manifest.json` are required. Raw text sources referenced by batch manifests are included under `data/causal-128-20261124-a/source/` and are checked against their recorded SHA256 values when present.
