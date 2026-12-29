# idefics3 CINN entry (full checkpoint)

This entry runs the verified real full FP32 idefics3 checkpoint (text 32 层 + vision 27 层). Set `CHECKPOINT_DIR` to the external `idefics3-8b-full` directory and `CINN_RESOURCE_DIR` to the external asset root containing `data/fixed_256_full/train` and `data/fixed_256_full/eval`. Assets are checked against `asset_manifest.json`; no weights, NPZ files, logs, or results are committed.

The source checkpoint is `HuggingFaceM4/Idefics3-8B-Llama3`. All source shards are verified against `checkpoint_manifest.json`, BF16 tensors are converted to FP32, transposed according to the model AOA mapping, and loaded strictly into the Paddle model. The reduced two-layer checkpoints remain available in the workspace for reference, but the default entry now targets the full model.

```bash
export CHECKPOINT_DIR=/root/paddlejob/workspace/luhao/idefics3/checkpoints/idefics3-8b-full
export CINN_RESOURCE_DIR=/root/paddlejob/workspace/luhao/idefics3
RESULTS_DIR=/tmp/idefics3-full-dynamic bash tests/cinn/idefics3/run_model.sh
RESULTS_DIR=/tmp/idefics3-full-cinn bash tests/cinn/idefics3/run_model_cinn.sh
```

Set `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, `TIMEOUT_S`, and `DEVICE=cpu` for bounded checks. CPU is dynamic-only; GPU requires physical GPU0. The benchmark covers fixed-shape prefill/training and inference, not full-model quality or autoregressive decode.

## Verified AI Studio checkpoint

This PR uses **`sainalu/idefics3_8b_llama3_full_bf16`**, uploaded and verified on 2026-12-29. It is the complete original **32 text layers and 27 vision layers** checkpoint at original model width with **BF16 checkpoint storage**. The fixed CINN batches are included under `data/fixed_256_full/`.

Download the complete checkpoint and batches with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/idefics3_8b_llama3_full_bf16', revision='master', local_dir='/path/to/idefics3-full')
```

Set `CHECKPOINT_DIR=/path/to/idefics3-full` and `CINN_RESOURCE_DIR=/path/to/idefics3-full`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json`, `upload_manifest.json` and fixed NPZ batches. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

CINN validation on this full checkpoint (FP32, GPU0, fixed shape, `STEPS=4`, `WARMUP=1`):

| Mode | Steady step | Speedup | First call / compile |
|---|---:|---:|---:|
| dynamic | 0.1384s | 1.00x | - |
| CINN | 0.1200s | 1.15x | 616.7s |

- Parity: predictions identical; max_abs_logit diff 1.6e-4.
- Runtime validation binds only fixed checkpoint weights/config and fixed data manifests/batches; optional model-card, license or metadata files and PaddleFormers source revisions are not checked.
- Full FP32 AdamW training needs about 90-135 GB for these models and does not fit a single 80 GB GPU; the reduced checkpoints remain available for bounded training validation.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model-00001-of-00004.safetensors` | 4967932424 | `ef19d72d25d0040a591043b47be6f46cc05d208eb3f9317581577e3723f5b1fc` |
| `model-00002-of-00004.safetensors` | 4999803840 | `8068f285e43b7278553738613a378718de214c2a43d019be1ba81586c0cd62b4` |
| `model-00003-of-00004.safetensors` | 4915917280 | `532b89a16785817830280bd198d93200fd1af082dedaa2b650c3c364716cb250` |
| `model-00004-of-00004.safetensors` | 2040613728 | `cda6d4ab485b2cbce9dfac23bc028757af9cd75fc715d1396085393ae9768204` |
