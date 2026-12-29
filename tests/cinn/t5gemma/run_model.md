# t5gemma CINN entry (full checkpoint)

This entry runs the verified real full FP32 t5gemma checkpoint (encoder 26 层 + decoder 26 层). Set `CHECKPOINT_DIR` to the external `t5gemma-2b-2b-prefixlm-full` directory and `CINN_RESOURCE_DIR` to the external asset root containing `data/fixed_enc128_dec192_full/train` and `data/fixed_enc128_dec192_full/eval`. Assets are checked against `asset_manifest.json`; no weights, NPZ files, logs, or results are committed.

The source checkpoint is `google/t5gemma-2b-2b-prefixlm`. All source shards are verified against `checkpoint_manifest.json`, BF16 tensors are converted to FP32, transposed according to the model AOA mapping, and loaded strictly into the Paddle model. The reduced two-layer checkpoints remain available in the workspace for reference, but the default entry now targets the full model.

```bash
export CHECKPOINT_DIR=/root/paddlejob/workspace/luhao/t5gemma/checkpoints/t5gemma-2b-2b-prefixlm-full
export CINN_RESOURCE_DIR=/root/paddlejob/workspace/luhao/t5gemma
RESULTS_DIR=/tmp/t5gemma-full-dynamic bash tests/cinn/t5gemma/run_model.sh
RESULTS_DIR=/tmp/t5gemma-full-cinn bash tests/cinn/t5gemma/run_model_cinn.sh
```

Set `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, `TIMEOUT_S`, and `DEVICE=cpu` for bounded checks. CPU is dynamic-only; GPU requires physical GPU0. The benchmark covers fixed-shape prefill/training and inference, not full-model quality or autoregressive decode.

## Verified AI Studio checkpoint

This PR uses **`sainalu/t5gemma_2b_2b_prefixlm_full_bf16`**, uploaded and verified on 2026-12-29. It is the complete original **26 encoder layers and 26 decoder layers** checkpoint at original model width with **BF16 checkpoint storage**. The fixed CINN batches are included under `data/fixed_enc128_dec192_full/`.

Download the complete checkpoint and batches with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/t5gemma_2b_2b_prefixlm_full_bf16', revision='master', local_dir='/path/to/t5gemma-full')
```

Set `CHECKPOINT_DIR=/path/to/t5gemma-full` and `CINN_RESOURCE_DIR=/path/to/t5gemma-full`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json`, `upload_manifest.json` and fixed NPZ batches. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

CINN validation on this full checkpoint (FP32, GPU0, fixed shape, `STEPS=4`, `WARMUP=1`):

| Mode | Steady step | Speedup | First call / compile |
|---|---:|---:|---:|
| dynamic | 0.0883s | 1.00x | - |
| CINN | 0.0599s | 1.47x | 833.3s |

- Parity: predictions identical; max_abs_logit identical.
- Runtime validation binds only fixed checkpoint weights/config and fixed data manifests/batches; optional model-card, license or metadata files and PaddleFormers source revisions are not checked.
- Full FP32 AdamW training needs about 90-135 GB for these models and does not fit a single 80 GB GPU; the reduced checkpoints remain available for bounded training validation.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model-00001-of-00003.safetensors` | 4988042296 | `f2781eba6fecd088a371b55f964a90657ce07fdbbb732b72abed4aa07837d8c9` |
| `model-00002-of-00003.safetensors` | 4988162344 | `43cdee9ac484edb1e9b6d638874de7da799228763b3f6792d4c3ae2c39e12468` |
| `model-00003-of-00003.safetensors` | 1217595120 | `98619ce0832e945775822e3c7f577a1e68313c8fe0081c2269759ff708e6599c` |
