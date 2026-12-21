# Seed-OSS CINN entry

Each result record marks warmup steps. `steady_elapsed_s`, `steady_mean_step_s` and `steady_samples_per_second` exclude them; `elapsed_s` records the complete run wall time.

Checkpoint files and prepared batches are required and hash-checked. Raw source references are optional provenance: a source file with a declared SHA256 is checked when present. Missing optional sources and references without a checksum print `SKIP`; `ASSETS_OK` reports verified and skipped counts.

This entry runs the verified original-width two-layer checkpoint with BF16 storage and FP32 computation. Set `CHECKPOINT_DIR` to the downloaded `seed_oss_originalwidth_bf16_2text` directory and `CINN_RESOURCE_DIR` to the external root containing `data/causal-128/{train,eval}`. Assets are checked against `asset_manifest.json`; no weights, NPZ files, logs, or results are committed.

The entry applies the Seed-OSS static-head/padding fix included in this PR.
Training and inference use the verified `run_v3` policy: FP32, eager
attention, no backward blacklist, and task-specific parallel-matmul policy.

```bash
export CHECKPOINT_DIR=/path/to/seed_oss_originalwidth_bf16_2text
export CINN_RESOURCE_DIR=/path/to/seed-assets
RESULTS_DIR=/tmp/seed-dynamic bash tests/cinn/seed_oss/run_model.sh
RESULTS_DIR=/tmp/seed-cinn bash tests/cinn/seed_oss/run_model_cinn.sh
```

Set `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, `TIMEOUT_S`, and `DEVICE=cpu` for bounded checks. CPU is dynamic-only; GPU requires physical GPU0. The benchmark covers fixed-sequence prefill and training updates, not autoregressive decode or full-model quality.

## Verified AI Studio checkpoint

This PR uses **`sainalu/seed_oss_originalwidth_bf16_2text`**, uploaded and verified on 2026-12-02. It retains **2 text layers and 0 vision layers** at the original model width, with **BF16 checkpoint storage**. The weight bytes are the same as the recorded validation checkpoint.

Download the complete checkpoint with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/seed_oss_originalwidth_bf16_2text', revision='master', local_dir='/path/to/seed_oss_originalwidth_bf16_2text')
```

Set `CHECKPOINT_DIR=/path/to/seed_oss_originalwidth_bf16_2text`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

The preprocessed training and evaluation batches are available in the same AI
Studio repository under `data/causal-128/train/` and
`data/causal-128/eval/`. Download them with the checkpoint or separately:

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(
    repo_id="sainalu/seed_oss_originalwidth_bf16_2text",
    revision="master",
    allow_patterns=["data/causal-128/**"],
    local_dir="/path/to/seed-oss-assets",
)
```

Set `CINN_RESOURCE_DIR=/path/to/seed-oss-assets` (or the checkpoint repository
root when both are downloaded together). The manifest pins the four training
and four evaluation batches, and `verify_assets.py` checks them before
execution.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 5337355272 | `9b527fed8904c521e5afeac1d2a45ae16b216d175e62056f6c26ad570e804916` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/seed_oss_originalwidth_bf16_2text/media/upload_manifest.json).

Recorded dynamic and CINN training logs contain all 500 loss steps per mode. The corresponding inference directory contains the recorded inputs, outputs and performance logs. [Training logs](https://git.aistudio.baidu.com/sainalu/seed_oss_originalwidth_bf16_2text/src/branch/master/scripts/train_log) · [Inference data and logs](https://git.aistudio.baidu.com/sainalu/seed_oss_originalwidth_bf16_2text/src/branch/master/scripts/infer_log)

The recorded 500-step training timing uses steps 1–499 for both modes:
12.0974 pairs/s dynamically and 12.1355 pairs/s with CINN (+0.31%). The first
step is retained separately because CINN includes compilation there.

AI Studio rejects the `.log` suffix. `dy.txt` and `cinn.txt` preserve the original log bytes, and `logs.tgz` preserves the original `dy.log` and `cinn.log` filenames. Extract the archive in its downloaded directory with `tar -xzf logs.tgz`. Large NPZ files use `.lfs.npz` filenames under the existing repository LFS rules. `metadata.json` records their original filenames and SHA256 values.
