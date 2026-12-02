# Granite 3.2 CINN entry

This directory validates the real two-layer FP32 prefix checkpoint used by the CINN acceptance run. It does not include weights, NPZ batches, logs, or benchmark results.

Set `CHECKPOINT_DIR` to the external `granite-3.2-2b-instruct-2layer-bf16` directory and `CINN_RESOURCE_DIR` to the external CINN asset root containing `data/causal-128/{train,eval}`. Both checkpoint and batch manifests are checked before execution. The pinned PaddleFormers base is `1d7c2679f24d9d245422afa4d59014cdd9689fd6`; the PR contains the Granite source change in `paddleformers/transformers/granite/modeling.py` and its regression test.

```bash
export CHECKPOINT_DIR=/path/to/granite-3.2-2b-instruct-2layer-bf16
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

Set `CHECKPOINT_DIR=/path/to/granite32_originalwidth_bf16_2text`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files. The preprocessed training/evaluation NPZ data remains a separate external input, specified below through the data/resource environment variables.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 444631256 | `7a32710fc919f80abcbf25eb93c797b8a87292eadfc1787edddfdbc8b3984cc8` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/granite32_originalwidth_bf16_2text/media/upload_manifest.json).
