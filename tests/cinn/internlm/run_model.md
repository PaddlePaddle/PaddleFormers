# InternLM-7B 动态图 / CINN 训练与推理测试

使用当前 PaddleFormers 仓库的 InternLM-7B 实现，保留完整的 32 层、隐藏维度和词表。
动态图与 CINN 使用相同初始权重、输入和配置；训练调用官方 SFT 入口进行 FP32 LoRA 微调，推理测量独立的模型前向。

## 固定配置

| 项目 | 设置 |
| --- | --- |
| 模型 | InternLM-7B，32 个 decoder block，不缩层、不缩宽 |
| 训练 | FP32 LoRA + AdamW，单卡，batch size 为 1，无梯度累积 |
| LoRA | rank=8、alpha=16、dropout=0；作用于注意力 q/k/v/o 和 MLP gate/up/down 投影 |
| 优化器 | 固定学习率 1e-4，betas=0.9/0.999，epsilon=1e-8，weight_decay=0，无梯度裁剪 |
| 数据 | `data/train.jsonl`，固定为 `tests/fixtures/dummy/sft/train.jsonl` 的前 10 条样本；由 Trainer 重复训练至 500 步，固定序列长度 128，不打乱顺序 |
| 随机性 | seed=23；LoRA A 使用确定性初始化，B 为 0；比较逐步输入和初始 adapter 的摘要 |
| 推理 | 相同初始基础权重，FP32、eval 模式，关闭 KV cache；固定输入形状 `[1, 31]` |
| CINN 编译范围 | 32 个 decoder block 的 forward，使用 `paddle.jit.to_static(full_graph=True, backend="CINN")` |
| 动态执行范围 | 外层模型、embedding、RoPE 准备、LM head、loss、Trainer 和优化器 |
| 融合策略 | 两端均设置 `FLAGS_enable_fuse_parallel_matmul_pass=false` |
| 精度策略 | 两端均关闭 AMP 和 TF32 |

配置中的 `to_static: false` 用于避免 Trainer 再次编译整模型。
CINN 入口在官方 LoRA 模型创建后编译 decoder block，并开启 `FLAGS_use_cinn`、`FLAGS_prim_all` 和 `FLAGS_prim_enable_dynamic`；动态图入口关闭这三个开关。

训练仅更新 LoRA 参数；推理测量固定输入的前向耗时。固定小样本用于检查流程复现与 loss 变化，实际任务效果需使用对应数据集评估。

## 准备环境

参考环境为单张 NVIDIA A100-SXM4-80GB、Python 3.12.16、Paddle `3.4.0.post20260728`，
Paddle commit 为 `8a1040b3d08ef64fcf7aa8a41dadd18cc861b7eb9`，CUDA 12.9、cuDNN 9.9。
按仓库安装说明准备匹配的 GPU 版 Paddle、PaddleFleet 和 SFT 依赖；结果比较需要 NumPy，绘图需要 Matplotlib。

以下命令在 PaddleFormers 仓库根目录、已安装上述依赖的环境中执行：

```bash
export PYTHON_BIN=python
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GPU_ID=0
export RESULTS_DIR="$PWD/tests/cinn/internlm/results/full-500"
```

实际软件版本、GPU、模型代码摘要和资源清单摘要写入每次运行的 `run.json`。更换 Paddle 版本或硬件后，需重新测量性能与精度。

## 获取模型和数据

权重来自 [internlm/internlm-7b](https://huggingface.co/internlm/internlm-7b)，已发布到
[AIStudio 模型仓库](https://git.aistudio.baidu.com/MiniCPM/InternLM.git)，固定权重版本为 `9fdb60c6c3ba0df120ce208f17f90b17c67e0be3`。
模型目录包含 8 个 safetensors 分片、索引、配置和分词器，共 14 个必要文件，合计 14,645,652,384 字节。
权重保留 Hugging Face 的参数名与布局，训练和推理均设置 `convert_from_hf=True`，无需另行转换 `.bin`。

安装 Git LFS 后，在新目录下载：

```bash
git lfs install
export MODEL_PATH="$PWD/models/InternLM-7B"
GIT_LFS_SKIP_SMUDGE=1 git clone https://git.aistudio.baidu.com/MiniCPM/InternLM.git "$MODEL_PATH"
GIT_LFS_SKIP_SMUDGE=1 git -C "$MODEL_PATH" checkout --detach 9fdb60c6c3ba0df120ce208f17f90b17c67e0be3
git -C "$MODEL_PATH" lfs pull
```

模型支持公开下载，无需 Access Token。已有同版本权重时，将 `MODEL_PATH` 设为模型目录的绝对路径。
模型空间保留原始模型说明和授权信息。

训练样本 `data/train.jsonl` 和推理输入 `data/inference.json` 已随脚本提供。
`asset_manifest.json` 固定模型及这两份数据的字节数和 SHA-256；每个任务在加载 Paddle、分配显存前校验资源。
复现参考结果时使用上述固定权重版本与原始数据，保留 `.gitattributes` 中的数据字节设置。

## 运行

统一入口分别运行训练和独立推理，各任务使用单独进程：

```bash
bash tests/cinn/internlm/run_model.sh
bash tests/cinn/internlm/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/internlm/compare_results.py "$RESULTS_DIR"
```

也可以单独运行训练或推理：

```bash
MODE=dynamic bash tests/cinn/internlm/train.sh
MODE=cinn bash tests/cinn/internlm/train.sh
MODE=dynamic bash tests/cinn/internlm/infer.sh
MODE=cinn bash tests/cinn/internlm/infer.sh
"$PYTHON_BIN" tests/cinn/internlm/compare_results.py "$RESULTS_DIR"
```

同一结果目录使用其中一套入口；已有结果和日志不会被覆盖，重复运行时设置新的 `RESULTS_DIR`。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `MODEL_PATH` | 必填 | 同版本 safetensors 模型目录 |
| `PYTHON_BIN` | `python` | 已安装依赖的 Python |
| `GPU_ID` | 可选 | 设置后用于选择可见 GPU；本例使用 0 |
| `RESULTS_DIR` | `tests/cinn/internlm/results` | 结果根目录；上例单独指定 `full-500` |
| `STEPS` | `500` | 每种模式的训练总步数，包含预热步 |
| `WARMUP` | `20` | 不计入训练性能的前若干步 |
| `INFER_WARMUP` | `5` | 推理预热次数，包含首次编译 |
| `ITERATIONS` | `30` | 正式测量的推理次数 |
| `DEVICE` | `gpu:0` | Paddle 使用的设备 |

短测可设置 `STEPS=20`，两端使用同一个新结果目录。
默认预热步数也是 20，因此该短测仅检查早期 loss、logits 和编译路径，训练 FPS 为 `null`，不产生第 400–500 步统计。
修改步数或预热窗口时，两端参数应保持一致。

## 输出和统计口径

```text
$RESULTS_DIR/
├── scripts/
│   ├── train_log/
│   │   ├── dy.log               # 动态图逐步 loss 和训练输出
│   │   └── cinn.log             # CINN 逐步 loss 和训练输出
│   └── infer_log/
│       ├── dy.log
│       └── cinn.log
├── dynamic-train/               # 运行信息、逐步 loss、耗时、初始 adapter、完成标记
├── cinn-train/
├── dynamic-infer/               # 运行信息、logits、逐次耗时和统计结果
├── cinn-infer/
├── comparison.json
├── loss-comparison.csv
├── loss-comparison.png          # 安装 Matplotlib 后生成
└── loss-diff.png                # 安装 Matplotlib 后生成
```

训练目录包含 `run.json`、`losses.jsonl`、`timing.jsonl`、`initial_lora.json` 和 `completed.json`；
推理目录包含 `run.json`、`logits.npy`、`timing.jsonl` 和 `result.json`。
训练日志额外输出 `CINN_BENCH_LOSS <step> <loss>`，保留每次优化器更新的完整精度 loss，不做平滑。
CINN 任务完成时必须输出 `CINN_COMPILE_EVIDENCE`，且全部 32 个 decoder block 均有程序缓存，否则判定失败。

训练 FPS 为第 21–500 步的样本数除以总耗时，单位为 samples/s；计时前后同步 GPU，覆盖 forward、loss、backward、优化器更新和步内输入/loss 观测开销。
模型加载、编译预热和步回调前的数据读取不计入该性能统计。
推理耗时为 30 次同步前向的算术平均值，同时输出中位数；排除模型加载、预热、输入准备、日志写入和 logits 拷贝。
计时区间不启用 profiler。

- 推理耗时降低比例：`(动态图耗时 - CINN 耗时) / 动态图耗时 × 100%`。
- 推理吞吐提升比例：`(动态图耗时 / CINN 耗时 - 1) × 100%`。
- 训练吞吐提升比例：`(CINN FPS / 动态图 FPS - 1) × 100%`。
- 稳定阶段平均 loss：第 400–500 步，含首尾共 101 步；loss diff 按相同步数配对计算。

比较脚本先校验模型与数据、代码版本、软件环境、设备、运行开关、初始 adapter 和逐步输入是否一致，再计算精度与性能。
固定数值检查为：FP32 logits 最大绝对差不超过 `1e-2`，前 20 步 loss 最大绝对差不超过 `1e-3`，第 400–500 步 loss MAE 不超过 `1e-5`；同时拒绝缺失步骤和非有限数值。
这些阈值用于本入口的固定任务；性能提升比例如实输出，包括负值。

CPU 入口和结果比较检查：

```bash
"$PYTHON_BIN" -m unittest discover -s tests/cinn/internlm -p "test_*.py"
"$PYTHON_BIN" tests/cinn/internlm/run_model.py --help
"$PYTHON_BIN" tests/cinn/internlm/compare_results.py --help
```

## 参考结果

2026-12-08 在上述 A100 环境使用统一入口完成两端各 500 步训练和独立推理，数值、输入、初始 adapter 和运行开关检查通过，两个 CINN 任务均编译了全部 32 个 decoder block。
该次测试的 InternLM 模型代码基于 `a7c34058128cc1786a77f2e89c0fe236aa6aa45d`，入口文件在交付提交前完成测试；每次运行的完整版本信息保存在 `run.json`。

| 指标 | 动态图 | CINN | 对比 |
| --- | ---: | ---: | ---: |
| 前向耗时（ms） | 45.5333 | 36.4931 | 耗时降低 19.85%，吞吐提升 24.77% |
| 训练 FPS（samples/s） | 3.6973 | 3.9730 | 提升 7.46% |
| 第 400–500 步平均 loss | 9.79801082367e-05 | 9.79653559265e-05 | 配对 loss MAE 为 7.83327e-08 |

全部 500 步的 loss MAE 为 `1.00066e-05`，最大绝对差为 `0.000480182`。
FP32 前向 logits MAE 为 `0.000219005`，最大绝对差为 `0.003753662109`，argmax 一致率为 100%。
模型与数据清单的 SHA-256 为 `ba066b24f43c73b656ba559d68e04b3f292f3419fb5523d1b43a950223b77221c`。
逐步原始数值、同步耗时、运行开关和对比图均由入口写入上述输出目录。

## AIStudio 交付目录

使用说明放在 AIStudio 对应模型的 `script/readme.md`；模型空间提供上述固定权重版本。
训练日志分别放在 `scripts/train_log/dy.log` 和 `scripts/train_log/cinn.log`，保留每步 loss。
推理日志、`comparison.json` 和相应推理运行信息放在 `scripts/infer_log/`；完整结构化结果目录和 loss 对比图随日志保留。
GitHub 的本目录保存复现脚本、配置、固定样本和资源清单，权重与运行日志放在模型空间和交付目录。
