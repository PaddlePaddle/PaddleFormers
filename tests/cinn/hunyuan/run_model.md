# Hunyuan Dense V1 0.5B 动态图 / CINN 训练与推理测试

使用当前 PaddleFormers 仓库的 Hunyuan Dense V1 实现，完整 24 层、隐藏维度 1024，不做缩层、不缩宽。
权重直接加载模型仓库里的 **bf16** safetensors，不做 FP32 转换；动态图与 CINN 使用相同的初始权重、输入、
随机种子和训练配置。训练为 bf16 LoRA 微调，推理为独立的模型前向。

## 固定配置

| 项目 | 设置 |
| --- | --- |
| 模型 | Hunyuan-Dense-V1-0.5B-Instruct，24 个 decoder block，hidden=1024，heads=16/8，vocab=120818 |
| 权重格式 | HF safetensors，`convert_from_hf=True` 直接加载；精度 `bfloat16`，不做 FP32 转换 |
| 训练 | bf16 LoRA + AdamW，单卡，batch size 为 1，无梯度累积 |
| LoRA | rank=8、alpha=16，作用于 `qkv_proj`、`o_proj`、`up_gate_proj`、`down_proj`（24 层 × 4 = 96 个模块） |
| 优化器 | 固定学习率 1e-4，betas=0.9/0.999，epsilon=1e-8，weight_decay=0，无梯度裁剪 |
| 数据 | `data/gsm8k_train.jsonl`，GSM8K 官方训练集全量 7473 条，固定窗口切分为 seq len 128，不打乱 |
| 随机性 | seed=23；LoRA A 均匀初始化、LoRA B 置零；两侧完全一致 |
| 推理 | 同一份基础权重，bf16、eval、关闭 KV cache，固定输入 `[1, 128]` |
| CINN 编译范围 | 全部 decoder block 的 `forward`，`paddle.jit.to_static(full_graph=True, backend="CINN")` |
| 动态执行范围 | embedding、RoPE、LM head、loss、优化器、外层模型 |
| 精度策略 | 纯 bf16，不启用 AMP、不启用 TF32；`FLAGS_enable_fuse_parallel_matmul_pass=false` |

> Hunyuan 使用 tied embedding，模型没有独立的 `lm_head.weight`，脚本直接取 `model(input_ids=...).loss` / logits，不依赖 `lm_head`。

### 数据集

`data/gsm8k_train.jsonl` 来自 OpenAI 官方仓库 [grade-school-math](https://github.com/openai/grade-school-math)
的 `grade_school_math/data/train.jsonl`，未做任何改写：

| 项 | 值 |
| --- | --- |
| 条数 | 7473 |
| 字段 | `question`、`answer` |
| 拼接口径 | `Question: {question}\nAnswer: {answer}`，按 seq len 128 定长切窗 |
| sha256 | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` |

`data/train.jsonl` 是 10 条固定中英文样本，用于 `MICRO=1` 的极小测试集（10–20 step 快速冒烟）。

## 准备环境

实测环境：单张 **NVIDIA A40 48GB**，驱动 580.196.07，Paddle 3.3.0（CUDA 12.6 / cuDNN 9.5.1），Python 3.10。
`run.json` 会记录实际 `paddle.__version__`，换卡或换版本后需重新测量。

```bash
git clone https://github.com/PaddlePaddle/PaddleFormers.git
cd PaddleFormers
pip install -e ".[paddlefleet]"
```

## 获取模型

模型来自 AI Studio：

```bash
git lfs install
export MODEL_PATH="$PWD/models/Hunyuan-Dense-V1-0.5B-Instruct"
git clone https://git.aistudio.baidu.com/KissrainKlein/Hunyuan-Dense-V1-0.5B-Instruct.git "$MODEL_PATH"
```

首次使用建议核对 `asset_manifest.json`：

```bash
python tests/cinn/hunyuan/make_asset_manifest.py --model-path "$MODEL_PATH" --output /tmp/manifest.json
diff <(python -c "import json;print(json.dumps(json.load(open('/tmp/manifest.json'))['model'],sort_keys=True,indent=2))") \
     <(python -c "import json;print(json.dumps(json.load(open('tests/cinn/hunyuan/asset_manifest.json'))['model'],sort_keys=True,indent=2))")
```

## 运行

在 PaddleFormers 仓库根目录执行：

```bash
export MODEL_PATH=/path/to/Hunyuan-Dense-V1-0.5B-Instruct
export PYTHON_BIN=python
export GPU_ID=0
export STEPS=300
export RESULTS_DIR="$PWD/tests/cinn/hunyuan/results/gsm8k-300"

# 动态图：训练 + 推理
bash tests/cinn/hunyuan/run_model.sh

# CINN：训练 + 推理
bash tests/cinn/hunyuan/run_model_cinn.sh

# 只跑训练 / 只跑推理（两种模式都支持）
TASK=train bash tests/cinn/hunyuan/run_model.sh
TASK=infer bash tests/cinn/hunyuan/run_model_cinn.sh

# 极小测试集冒烟（10–20 step），把 MICRO=1 加到上面的命令前
MICRO=1 STEPS=10 bash tests/cinn/hunyuan/run_model.sh

# 对比 + 出图
python tests/cinn/hunyuan/compare_results.py --results "$RESULTS_DIR" --plot
```

可选环境变量：`STEPS`（默认 300）、`MICRO`（1 表示用 `data/train.jsonl` 的 10 条样本）、
`WARMUP`（训练计时预热步数，默认 20）、`INFER_WARMUP`（默认 5）、`ITERATIONS`（推理计时次数，默认 30）、
`DEVICE`（默认 `gpu:0`）。脚本拒绝覆盖已有日志，重跑前先 `rm -rf "$RESULTS_DIR"`。

## 输出

```
results/gsm8k-300/
├── scripts/train_log/dy.log        # 每 step：CINN_BENCH_LOSS <step> <loss>
├── scripts/train_log/cinn.log
├── scripts/infer_log/dy.log        # 每次：CINN_BENCH_INFER <iter> <latency_ms>
├── scripts/infer_log/cinn.log
├── dynamic-train/run.json
├── cinn-train/run.json
├── dynamic-infer/run.json
├── cinn-infer/run.json
├── summary.json
└── loss_compare.png                # --plot 时生成
```

CINN 模式会在日志里输出 `CINN_COMPILE_EVIDENCE {"layers": 24, "backend": "CINN"}`；
`run_model_common.sh` 会校验该标记，缺失则直接失败，避免"以为开了 CINN 实际没编译"。

## A40 实测结果（bf16 权重 + GSM8K，300 步）

| 指标 | 动态图 | CINN | 加速比 |
| --- | --- | --- | --- |
| 训练单步耗时（mean，20 步预热后 280 步） | 207.20 ms | 82.76 ms | 2.50x |
| 推理时延（mean，30 次） | 51.49 ms | 22.43 ms | 2.30x |
| 平均提升 | — | — | 2.40x（+140%） |

精度：首步 loss 8.3286 / 8.3251，末步 7.13e-4 / 7.12e-4；
前 20 步最大绝对差 0.0462（最大相对差 4.07%），300 步平均绝对差 5.32e-4，
尾部 30 步平均绝对差 7.07e-6（相对 0.95%）。`summary.json` 中 `overall_pass: true`。

## 判定标准

见 `acceptance.json`：

| 项 | 阈值 |
| --- | --- |
| 前 20 步 loss | 最大相对差 ≤ 3%，或最大绝对差 ≤ 0.05（bf16 早期 loss 量级 5–8，绝对差即 <1%） |
| 尾部 10% 步的相对平均差 | ≤ 5%，或平均绝对差 ≤ 1e-3 |
| 训练/推理各自加速比 | ≥ 1.10 |
| 训练 + 推理平均提升 | 中期 ≥ 10%，结项 ≥ 20% |

`compare_results.py` 的退出码：0 表示全部通过，1 表示有项不达标。

## 上传到 AI Studio

训练/推理跑完后，把以下内容提交到模型仓库 `KissrainKlein/Hunyuan-Dense-V1-0.5B-Instruct`：

```
scripts/
├── readme.md                  # 环境、权重版本、两条命令、指标结论
├── train_log/dy.log
├── train_log/cinn.log
└── infer_log/dy.log
    infer_log/cinn.log
```

另外把缩层 checkpoint（如 4 层、几十 MB）传到模型空间，供国产芯片快速打通。

## 注意事项

- 权重必须是 bf16 直载；如果改成 FP32 再跑，数值和耗时都会变，两侧必须同时改。
- 0.5B 单步耗时短，性能数字对形状敏感；建议同时报 `batch=1/seq=128` 和 `batch=8/seq=512` 两组，别只报单条 latency。
- CINN 只编译 decoder block，embedding / LM head / loss 保持动态；若某层编译失败，日志会中断，需要按 `if` 分支边界继续拆分。
- 两侧必须使用同一张卡、同一份权重、同一 seed；`FLAGS_cudnn_deterministic=1`、`NVIDIA_TF32_OVERRIDE=0` 已在脚本里固定。
- 首次运行包含 CINN 编译时间，计时从 `WARMUP` 步之后开始，编译时间不计入吞吐。
