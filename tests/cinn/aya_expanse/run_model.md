# Aya Expanse CINN entry

This entry runs the verified real two-layer Aya Expanse prefix in FP32. Set `CHECKPOINT_DIR` to the external `aya-expanse-8b-prefix2` directory and `CINN_RESOURCE_DIR` to the external asset root containing `data/causal-128-20261124-a/{train,eval}` and the pinned metadata directory. The manifest and original source config/index hashes are checked before model loading.

The source baseline is `1d7c2679f24d9d245422afa4d59014cdd9689fd6`; the PR contains only the Cohere static-head fix. Training uses the v1 code policy, while production inference used the v2 lock with parallel-matmul fusion disabled. This entry is a fixed-sequence prefill/optimizer regression and makes no decode or full-model claim.

```bash
export CHECKPOINT_DIR=/path/to/aya-expanse-8b-prefix2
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

Set `CHECKPOINT_DIR=/path/to/aya_expanse_originalwidth_fp16_2text`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files. The preprocessed training/evaluation NPZ data remains a separate external input, specified below through the data/resource environment variables.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 2969593864 | `dce8fa5177ce38c108866043b994c12fb119db7d7a4190f1624181b445f9d0d2` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/aya_expanse_originalwidth_fp16_2text/media/upload_manifest.json).
