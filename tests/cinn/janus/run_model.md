# janus CINN entry (full checkpoint)

This entry runs the verified real full FP32 janus checkpoint (language 30 层 + vision 24 层). Set `CHECKPOINT_DIR` to the external `janus-pro-7b-full` directory and `CINN_RESOURCE_DIR` to the external asset root containing `data/fixed_768_full/train` and `data/fixed_768_full/eval`. Assets are checked against `asset_manifest.json`; no weights, NPZ files, logs, or results are committed.

The source checkpoint is `deepseek-community/Janus-Pro-7B`. All source shards are verified against `checkpoint_manifest.json`, BF16 tensors are converted to FP32, transposed according to the model AOA mapping, and loaded strictly into the Paddle model. The reduced two-layer checkpoints remain available in the workspace for reference, but the default entry now targets the full model.

```bash
export CHECKPOINT_DIR=/root/paddlejob/workspace/luhao/janus/checkpoints/janus-pro-7b-full
export CINN_RESOURCE_DIR=/root/paddlejob/workspace/luhao/janus
RESULTS_DIR=/tmp/janus-full-dynamic bash tests/cinn/janus/run_model.sh
RESULTS_DIR=/tmp/janus-full-cinn bash tests/cinn/janus/run_model_cinn.sh
```

Set `TASK=train|infer`, `STEPS`, `WARMUP`, `LEARNING_RATE`, `TIMEOUT_S`, and `DEVICE=cpu` for bounded checks. CPU is dynamic-only; GPU requires physical GPU0. The benchmark covers fixed-shape prefill/training and inference, not full-model quality or autoregressive decode.

## Verified AI Studio checkpoint

This PR uses **`sainalu/janus_pro_7b_full_bf16`**, uploaded and verified on 2026-12-29. It is the complete original **30 language layers and 24 vision layers** checkpoint at original model width with **BF16 checkpoint storage**. The fixed CINN batches are included under `data/fixed_768_full/`.

Download the complete checkpoint and batches with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/janus_pro_7b_full_bf16', revision='master', local_dir='/path/to/janus-full')
```

Set `CHECKPOINT_DIR=/path/to/janus-full` and `CINN_RESOURCE_DIR=/path/to/janus-full`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json`, `upload_manifest.json` and fixed NPZ batches. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

CINN validation on this full checkpoint (FP32, GPU0, fixed shape, `STEPS=4`, `WARMUP=1`):

| Mode | Steady step | Speedup | First call / compile |
|---|---:|---:|---:|
| dynamic | 0.3028s | 1.00x | - |
| CINN | 0.2512s | 1.21x | 565.8s |

- Parity: max_abs_logit identical; logits_sum relative diff ~1e-6; batch0 prediction hash differs (near-tie argmax).
- Runtime validation binds only fixed checkpoint weights/config and fixed data manifests/batches; optional model-card, license or metadata files and PaddleFormers source revisions are not checked.
- Full FP32 AdamW training needs about 90-135 GB for these models and does not fit a single 80 GB GPU; the reduced checkpoints remain available for bounded training validation.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model-00001-of-00003.safetensors` | 4981719342 | `c75c3abf946ba6f523fa8ea3b30fb0e15cd11438677c291b277cf93eb1ca9d00` |
| `model-00002-of-00003.safetensors` | 4980963712 | `5bccb41fbf819986c359905b5227b4476d9bfe838862499a3f987030b72eeca5` |
| `model-00003-of-00003.safetensors` | 4852993720 | `7480680b7def008b29bca684c7c36bba3d3f47d2b585ed1a35faf15156f7c8ed` |
