# Gemma3 多模态动态图/CINN 复现

本目录提供 Gemma3 缩层 checkpoint 的标准 CINN 训推入口。模型保持原始宽度配置，文本部分为 4 层、视觉部分为 2 层，使用 BF16 checkpoint；该目录只提交脚本、资源 manifest 和测试，不提交 checkpoint 或预处理后的大体积 NPZ 数据。

## 测试范围

训练和推理都使用完整的多模态 wrapper 作为 CINN 边界。视觉塔、多模态融合、attention、RoPE、RMSNorm、文本层、最终归一化、`lm_head` 以及训练 loss 在 `paddle.jit.to_static(full_graph=True)` 中执行；Python 数据循环和 AdamW 参数更新在 wrapper 外执行。动态图和 CINN 复用同一份 checkpoint、同一组固定输入和同一随机种子。

训练使用 BF16 模型计算，logits 在交叉熵前转为 FP32，AdamW 使用 `multi_precision=True`；没有启用 AMP autocast 或分布式并行。推理是固定 batch、固定长度的多模态 teacher-forced forward logits 测试，不是自回归生成，也不包含图像预处理和 host-to-device 拷贝。

## 外部资源

`CHECKPOINT_DIR` 必须指向包含以下文件的 Gemma3 Paddle checkpoint 目录：

- `model_state.pdparams`
- `config.json`
- `preprocessor_config.json`
- `processor_config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- 以及 manifest 中列出的其他 tokenizer/配置文件

本次验证使用 `gemma3-4b-text4-vision2-bf16`：文本 4 层、视觉 2 层、BF16，`hidden_size=2560`、词表大小 `262208`、图像尺寸 `896`。可从模型库或项目交付资源下载匹配 checkpoint；下载后先执行 manifest 校验，不要用其他层数、宽度或精度的权重替代。

`BATCHES_DIR` 指向包含 `fixed-train/`、`fixed-eval/` 及其 `manifest.json` 的预处理数据根目录。正式对照协议是 batch size 1、序列长度 512、每个 batch 一张图；动态图和 CINN 必须使用相同的 NPZ 文件。`mini/` 是序列长度 2048 的短文本/多图 smoke 数据，不用于本入口的固定 shape 对照。长跑可以使用 `long-train-100/`，并将 `VERIFY_DATA_SETS` 改为 `long-train-100 fixed-eval`。

Checkpoint 文件和数据清单按固定的文件大小及 SHA256 校验。Batch NPZ 按数据清单中的 SHA256 校验；条目记录 `bytes` 时也校验该大小，不用当前文件大小作为期望值。

```bash
cd /path/to/PaddleFormers
export CHECKPOINT_DIR=/path/to/gemma3-4b-text4-vision2-bf16
export BATCHES_DIR=/path/to/gemma3/data/processed
export PYTHON_BIN=/path/to/python
python tests/cinn/gemma3/verify_assets.py "$CHECKPOINT_DIR" "$BATCHES_DIR"
```

资源文件大小和 SHA256 固定在 `asset_manifest.json`。验证器在缺少文件、大小不匹配、hash 不匹配、序列长度不符或包含多图 batch 时直接失败。

## 入口

所有入口都拒绝覆盖已有结果目录。默认 smoke 为 20 步训练（2 步 warmup）和 100 次推理（20 步 warmup），GPU 默认使用逻辑卡 0；可通过 `GPU_ID`、`DEVICE`、`RESULTS_DIR` 和 `PYTHON_BIN` 覆盖。

```bash
# 动态图训练和推理
bash tests/cinn/gemma3/run_model.sh

# CINN 训练和推理；日志必须出现 CINN compile marker
bash tests/cinn/gemma3/run_model_cinn.sh
```

单独运行任务或进行长跑：

```bash
MODE=dynamic TASK=train STEPS=1000 WARMUP_STEPS=20 \
  RESULTS_DIR=results/dynamic-train \
  bash tests/cinn/gemma3/train.sh
MODE=cinn TASK=train STEPS=1000 WARMUP_STEPS=20 \
  RESULTS_DIR=results/cinn-train \
  bash tests/cinn/gemma3/train.sh

MODE=dynamic TASK=infer INFER_STEPS=100 INFER_WARMUP_STEPS=20 \
  RESULTS_DIR=results/dynamic-infer \
  bash tests/cinn/gemma3/infer.sh
MODE=cinn TASK=infer INFER_STEPS=100 INFER_WARMUP_STEPS=20 \
  RESULTS_DIR=results/cinn-infer \
  bash tests/cinn/gemma3/infer.sh
```

训练默认使用 `fixed-train`，推理默认使用 `fixed-eval`。指定长跑数据时，训练输入和校验集合必须同时切换：

```bash
VERIFY_DATA_SETS="long-train-100 fixed-eval" \
TRAIN_BATCHES="$BATCHES_DIR/long-train-100" \
MODE=cinn STEPS=1000 WARMUP_STEPS=20 \
RESULTS_DIR=results/cinn-long-train \
bash tests/cinn/gemma3/train.sh
```

## 结果口径

训练结果写入 `train.json` 和 `loss.jsonl`；推理结果写入 `inference.json`。每个结果记录运行模式、checkpoint/data 绝对路径、参数、环境版本、首步耗时、逐步 loss 或 logits checksum。稳态训练耗时取 warmup 之后的 `forward + FP32 loss + backward + AdamW + clear_grad`，稳态推理延迟取 warmup 之后的固定输入 forward，并在计时前后同步 GPU。

CINN 的首步懒 trace 和编译会计入首步耗时，但不计入稳态 headline；CINN 入口日志必须出现 `Compiling subgraph with CINN backend`。首次编译的成本需要单独报告，不能与稳态加速混合。

已有完整 wrapper 1000 步验证结果如下，结果文件保存在交付实验目录而不随 PR 提交：

| 指标 | 动态图 | CINN |
| --- | ---: | ---: |
| 训练稳态 step time | 78.525 ms | 57.744 ms |
| 训练加速比 | 1.000x | 1.360x |
| 推理稳态延迟 | 25.681 ms | 9.695 ms |
| 推理加速比 | 1.000x | 2.649x |
| CINN 训练首步（含编译） | — | 118.159 s |

同一 checkpoint、同一数据、同一 AdamW 配置下，1000 步最大逐步 loss 绝对差为 `0.167667`，最后 10% 的平均绝对差为 `9.98e-6`。已有结果使用 Paddle `3.4.0.post20260907+4d8f64b7049`、CUDA 13.0、单卡 `gpu:0`；正式复测应记录实际 Paddle/CUDA/cuDNN 版本。

推理 checksum 用于确认动态/CINN 使用同一输入和模型状态，不能代替完整 logits 或任务质量评测。安全能力、图像问答质量及生成质量需要另行使用任务数据验证。

## PR 组成

本目录对应的 PR 内容包括：

- `run_model.py`：共享动态/CINN 训练与推理 runner；导入和 `--help` 不会触发 Paddle/GPU 初始化。
- `run_model_common.sh`、`run_model.sh`、`run_model_cinn.sh`、`train.sh`、`infer.sh`：标准 shell 入口。
- `verify_assets.py`、`asset_manifest.json`：外部 checkpoint 和固定数据校验。
- `test_gemma3_runner.py`：不依赖 GPU 的参数、入口导入和 backend 开关单测。

checkpoint、NPZ 数据、日志、loss 曲线和性能 JSON 通过外部资源包或交付目录提供，不应加入 PaddleFormers PR。

## Verified AI Studio checkpoint

This PR uses **`sainalu/gemma3_originalwidth_bf16_4text_2vision`**, uploaded and verified on 2026-12-02. It retains **4 text layers and 2 vision layers** at the original model width, with **BF16 checkpoint storage**. The weight bytes are the same as the recorded validation checkpoint.

Download the complete checkpoint with the official AI Studio SDK:

```bash
python -m pip install aistudio-sdk
```

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(repo_id='sainalu/gemma3_originalwidth_bf16_4text_2vision', revision='master', local_dir='/path/to/gemma3_originalwidth_bf16_4text_2vision')
```

Set `CHECKPOINT_DIR=/path/to/gemma3_originalwidth_bf16_4text_2vision`. The repository includes the matching configuration, tokenizer/processor, `checkpoint_manifest.json` and `upload_manifest.json`. The PR's `asset_manifest.json` pins the uploaded manifest and weight hashes; its verifier rejects missing or changed files.

The preprocessed multimodal batches are available in the same AI Studio
repository under `data/processed/`. Download them with the checkpoint or
separately:

```python
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(
    repo_id="sainalu/gemma3_originalwidth_bf16_4text_2vision",
    revision="master",
    allow_patterns=["data/processed/**"],
    local_dir="/path/to/gemma3-assets",
)
```

Set `BATCHES_DIR=/path/to/gemma3-assets/data/processed` (or the checkpoint
repository's `data/processed` directory when both are downloaded together).
`fixed-train` and `fixed-eval` are required for the default verification;
`mini` and `long-train-100` back the optional smoke and long-run commands
above. `verify_assets.py` checks the manifests and batch hashes before
execution.

| Weight file | Bytes | SHA256 |
|---|---:|---|
| `model_state.pdparams` | 3517742411 | `33029a880dc17d16abdac2327e7891bbb1fb7483bfaaf4d962916c5fa8f4f75c` |

The uploaded file list and SHA256 values can be read from the [AI Studio checkpoint manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/gemma3_originalwidth_bf16_4text_2vision/media/upload_manifest.json).

Recorded dynamic and CINN training logs contain all 1000 loss steps per mode. The corresponding inference directory contains the recorded inputs, outputs and performance logs. [Training logs](https://git.aistudio.baidu.com/sainalu/gemma3_originalwidth_bf16_4text_2vision/src/branch/master/scripts/train_log) · [Inference data and logs](https://git.aistudio.baidu.com/sainalu/gemma3_originalwidth_bf16_4text_2vision/src/branch/master/scripts/infer_log)

AI Studio rejects the `.log` suffix. `dy.txt` and `cinn.txt` preserve the original log bytes, and `logs.tgz` preserves the original `dy.log` and `cinn.log` filenames. Extract the archive in its downloaded directory with `tar -xzf logs.tgz`. Large NPZ files use `.lfs.npz` filenames under the existing repository LFS rules. `metadata.json` records their original filenames and SHA256 values.
