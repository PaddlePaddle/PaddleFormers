# ShieldGemma 2 CINN entry

This entry validates the real original text17/vision14 structural prefix in FP32. Set `CHECKPOINT_DIR` to the external checkpoint and `CINN_RESOURCE_DIR` to the external root containing `data/docling-structure-20261201-17x14/{train-batches,eval-batches}`. The asset manifest fixes all checkpoint and batch manifests; no safety accuracy claim is made and no weights/results are committed.

The entry applies the ShieldGemma2/Gemma3 CINN compatibility patch included
in this PR. It fixes the checkpoint and input assets needed for the recorded
run, while allowing ordinary PaddleFormers source updates. GPU runs require
physical GPU0; CPU is dynamic-only. Training uses the real image-policy
classifier, binary loss, backward, AdamW and gradient clearing. Inference is
fixed image-policy classification, not generation or KV-cache decode.

```bash
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
export CHECKPOINT_DIR=/path/to/shieldgemma2-17text-14vision-bf16
export CINN_RESOURCE_DIR=/path/to/shieldgemma2-assets
WARMUP=1 RESULTS_DIR=/tmp/shield-dynamic bash tests/cinn/shieldgemma2/run_model.sh
WARMUP=1 RESULTS_DIR=/tmp/shield-cinn bash tests/cinn/shieldgemma2/run_model_cinn.sh
```

Set `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, and `TIMEOUT_S` to
bound a run. For a paired throughput measurement, use `WARMUP=1`: the first
CINN step includes graph compilation, so the reported steady-state mean uses
steps 1 through 499. The same window is used for the dynamic result so both
backends use the same 500-step record. CPU is dynamic-only; GPU uses physical
GPU0.

The runner checks the Paddle core CUBLAS/CUDNN switch APIs before calling them.
Paddle versions that do not expose either API skip that optional precision
switch; the model path and validation remain unchanged.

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

Set `CHECKPOINT_DIR=/path/to/shieldgemma2_originalwidth_bf16_17text_14vision`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

The preprocessed training/evaluation NPZ data is available in the same AI
Studio repository under `data/docling-structure-20261201-17x14/`. Download it
with the checkpoint, or download the directory separately:

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(
    repo_id="sainalu/shieldgemma2_originalwidth_bf16_17text_1",
    revision="master",
    allow_patterns=["data/docling-structure-20261201-17x14/**"],
    local_dir="/path/to/shieldgemma2-assets",
)
```

The four training batches are `batch-00000.npz` through `batch-00003.npz`;
the corresponding manifest is
`data/docling-structure-20261201-17x14/train-batches/manifest.json`.
The four evaluation batches and manifest are in the sibling `eval-batches`
directory. Large NPZ files are uploaded with the repository's `.lfs.npz`
suffix; rename each downloaded `.lfs.npz` to `.npz` before running the
verifier. The manifests contain the expected byte counts and SHA256 values.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 4994987512 | `a42097879f26cbe270f3eaccf39bea36ababdf6df69847739d0d930199ecf546` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/shieldgemma2_originalwidth_bf16_17text_1/media/upload_manifest.json).

Recorded dynamic and CINN training logs contain all 500 loss steps per mode. The corresponding inference directory contains the recorded inputs, outputs and performance logs. [Training logs](https://git.aistudio.baidu.com/sainalu/shieldgemma2_originalwidth_bf16_17text_1/src/branch/master/scripts/train_log) · [Inference data and logs](https://git.aistudio.baidu.com/sainalu/shieldgemma2_originalwidth_bf16_17text_1/src/branch/master/scripts/infer_log)

The recorded 500-step FP32 run on physical GPU7 reached 1.5312 samples/s
dynamically and 2.1633 samples/s with CINN after the first step, a 1.4128x
throughput ratio (+41.28%). The first CINN step, including compilation, took
619.16 s and is reported separately. The paired inference run measured
159.98 ms dynamic and 140.85 ms CINN over 100 measured calls after 10 warmup
calls, a 1.1358x speedup (+13.58% throughput). Predictions matched and the
maximum logits difference was 2.861e-6. These are recorded throughput and
latency measurements for the documented reduced checkpoint and input set, not
a safety accuracy claim.

AI Studio rejects the `.log` suffix. `dy.txt` and `cinn.txt` preserve the original log bytes, and `logs.tgz` preserves the original `dy.log` and `cinn.log` filenames. Extract the archive in its downloaded directory with `tar -xzf logs.tgz`. Large NPZ files use `.lfs.npz` filenames under the existing repository LFS rules. `metadata.json` records their original filenames and SHA256 values.
