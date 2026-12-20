# Diff-Transformer CINN 训练与推理对比

对 `DiffTransformerForCausalLM` 执行动态图与 CINN 的配对训练、独立推理、精度验收和性能统计。
模型源码、公共接口、Auto 注册与 Tokenizer 均未修改。

## 环境

```bash
# 激活包含 Paddle 与 PaddleFormers 依赖的 Python 环境
# 在 PaddleFormers 仓库根目录的上一级准备 assets/（脚本默认位置）
```

已验证环境：Python 3.12.16、Paddle 3.3.0、CUDA 12.9、RTX 5090。
CINN 模式固定使用以下配置：`FLAGS_use_cinn`、`FLAGS_prim_all`、
`FLAGS_prim_enable_dynamic` 打开，`FLAGS_enable_fuse_parallel_matmul_pass` 关闭，
`FLAGS_print_ir=true` 采集编译证据；`NVIDIA_TF32_OVERRIDE=0`、
`FLAGS_allow_tf32_cublas=0`、`FLAGS_allow_tf32_cudnn=0` 关闭 TF32。

## 资源与权重来源

PR #4210 没有可直接复用的官方预训练权重，因此使用 Tiny Shakespeare 真实语料
生成小型验证 checkpoint，全部位于 PaddleFormers 仓库外的 `assets/` 目录：

- 语料：<https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>，
  SHA256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`。
- 词表：在训练集上训练的 byte-level BPE，`vocab_size=1024`。
- checkpoint：`assets/weights/reduced/model_state.pdparams`，在 CPU 上以 seed 42 训练 300 步。
  **这是自行训练的小型验证权重，不是官方预训练权重，也不是官方 checkpoint 的缩层版本。**

已验证的 checkpoint 发布在 AIStudio（公开，无需访问令牌）：

- 模型空间：<https://aistudio.baidu.com/modelsdetail/56800/space>
- Repo ID：`PaddleCFD/Diff-Transformer-CINN`
- Git 地址：<https://git.aistudio.baidu.com/PaddleCFD/Diff-Transformer-CINN.git>
- 固定版本：`af78c4144f1f68c5456b93cdf2ecb89e305b4e48`
- 权重路径：`checkpoint/model_state.pdparams`（9,449,213 字节）
- 权重 SHA256：`a36a5baac239bc785b68b9c9426ef4625e785e2655523cf5ea06fba67b33598c`
- 配套文件：`checkpoint/config.json`、`checkpoint/manifest.json`、`checkpoint/train_info.json`、
  `tokenizer/tokenizer.json`、`asset_manifest.json`、`scripts/comparison/comparison.json`。

其中 `checkpoint/*` 由 `prepare_assets.py` 从 AIStudio 固定版本下载并逐项校验；
`tokenizer/tokenizer.json`、`tiny_shakespeare/train_ids.npy`、`val_ids.npy`、
`inference_ids.npy` 由脚本按固定 seed 从语料确定性重建，`scripts/comparison/comparison.json`
是正式实验输出而非输入。上述 AIStudio 仓库当前为公开仓库，默认无需访问令牌；
若后续改为私有或遇到访问限流，可设置环境变量 `AISTUDIO_TOKEN`，脚本仅通过
`Authorization: Bearer` 在请求中使用，不会把令牌写入仓库或日志。

生成或校验资源（CPU，不占用 GPU）。默认行为是：按 `asset_manifest.json` 校验数据，
从 AIStudio 固定版本下载 checkpoint，并校验字节数与 SHA256，任何下载失败或不一致
都会立即报错停止：

```bash
python PaddleFormers/tests/cinn/diff_transformer/prepare_assets.py
```

如需在本地完整复现 checkpoint（CPU，确定性 seed），显式指定训练模式；训练结果必须与
`asset_manifest.json` 记录的 SHA256 完全一致，否则脚本失败：

```bash
python PaddleFormers/tests/cinn/diff_transformer/prepare_assets.py \
  --checkpoint-source train
```

`--force` 会重新生成数据与 checkpoint；`--revision` 可覆盖 AIStudio 版本（默认固定为
上述已验证版本）。语料由脚本下载，tokenizer、`train_ids.npy`、`val_ids.npy`、
`inference_ids.npy` 均可按本文档重新生成，并已实测与正式实验使用的 SHA256 完全一致。

小型测试配置：`hidden_size=256`、`num_hidden_layers=2`、`num_attention_heads=4`、
`head_dim=64`、`intermediate_size=1024`、`max_position_embeddings=256`、`seq_len=128`、
`batch_size=4`、`float32`、`seed=42`。数据与 checkpoint 的路径、字节数、SHA256
记录在 `asset_manifest.json`。

## 冒烟实验

```bash
RUN_ID=20261210_smoke GPU_ID=0 STAGE=smoke TASK=all \
  bash PaddleFormers/tests/cinn/diff_transformer/run_model.sh
RUN_ID=20261210_smoke GPU_ID=0 STAGE=smoke TASK=all \
  bash PaddleFormers/tests/cinn/diff_transformer/run_model_cinn.sh
python PaddleFormers/tests/cinn/diff_transformer/compare_results.py \
  --dynamic-train experiments/smoke/20261210_smoke/dynamic-train \
  --dynamic-infer experiments/smoke/20261210_smoke/dynamic-infer \
  --cinn-train experiments/smoke/20261210_smoke/cinn-train \
  --cinn-infer experiments/smoke/20261210_smoke/cinn-infer \
  --output experiments/smoke/20261210_smoke/comparison.json
```

冒烟参数：训练 20 步（前 5 步预热）、推理 10 次（预热 5 次）。

## 正式实验

冒烟通过后执行完整流水线；任一步失败立即停止：

```bash
mkdir -p logs/pipeline
RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_ID=$RUN_ID GPU_ID=0 nohup bash PaddleFormers/tests/cinn/diff_transformer/run_all.sh \
  >/dev/null 2>&1 &
echo $! > logs/pipeline/$RUN_ID.launcher.pid
```

`run_all.sh` 会依次执行：

1. 冒烟：动态图 / CINN 各 20 步训练与 10 次推理，并自动比较。
2. 正式：动态图 / CINN 各 1000 步训练（前 50 步预热，计入总步数）与 150 次推理
   （预热 50 次），并自动比较。
3. 交付：正式比较通过后自动整理 `delivery/cinn/$RUN_ID/`。

冒烟与正式共用 `RUN_ID` 但输出路径按阶段隔离（冒烟写 `experiments/smoke/$RUN_ID/`
与 `logs/$task/$RUN_ID/smoke-*.log`，正式写 `experiments/$MODE/$RUN_ID/` 与
`logs/$task/$RUN_ID/formal-*.log`），互不冲突；防覆盖检查仍然生效。

冒烟已通过且记录完整时，可跳过冒烟直接启动正式实验。入口会先核验冒烟记录
（`comparison.json` 通过、容限未变）及当前模型源码、权重、数据、配置与冒烟
运行一致（SHA256 与 git HEAD），任何不一致立即失败，不会无条件跳过：

```bash
RUN_ID=<new-run-id> SMOKE_RUN_ID=<passed-smoke-run-id> FORMAL_ONLY=1 GPU_ID=0 \
  nohup bash PaddleFormers/tests/cinn/diff_transformer/run_all.sh >/dev/null 2>&1 &
```

运行前使用 `nvidia-smi` 选择空闲 GPU；脚本默认在空闲显存低于 4096 MiB 或
利用率高于 90% 时拒绝启动，可用 `ALLOW_BUSY_GPU=1` 覆盖。实验固定同一 GPU、
checkpoint、输入数据、batch 顺序、seed、优化器、学习率和 dtype。

进度与结果查看：

```bash
tail -f logs/pipeline/$RUN_ID/pipeline.log
cat logs/pipeline/$RUN_ID/status
cat experiments/comparison/$RUN_ID/comparison.json
```

## 输出路径

- `experiments/smoke/$RUN_ID/`
- `experiments/dynamic/$RUN_ID/{train,infer}/`
- `experiments/cinn/$RUN_ID/{train,infer}/`
- `experiments/comparison/$RUN_ID/{comparison.json,loss-comparison.csv,loss-comparison.png,loss-diff.png}`
- `logs/train/$RUN_ID/{smoke,formal}-{dy,cinn}.log`
- `logs/infer/$RUN_ID/{smoke,formal}-{dy,cinn}.log`
- `logs/pipeline/$RUN_ID/{pipeline.log,pipeline.pid,status,command.txt,gpu.txt}`
- `delivery/cinn/$RUN_ID/`：comparison 产物、各任务 `run.json`/`completed.json`/
  `evidence.json`/`result.json`/`cinn_jit_kernel_evidence.json`、流水线与训练/推理
  日志、`summary.json` 与带 SHA256 的 `delivery_manifest.json`

每个任务目录包含 `run.json`、`losses.jsonl`、`timing.jsonl`、`completed.json`；
训练额外包含 `evidence.json`、`final_state.pdparams`，推理额外包含 `logits.npy`、`result.json`。
CINN 任务目录还包含 `cinn_jit_kernel_evidence.json`，其计数直接来自运行日志中的
`cinn_runtime.jit_kernel`，同时 `run.json` 记录每个 decoder block 的 `program_cache` 数量。
动态图与 CINN 的独立推理都重新加载同一个固定 checkpoint，`eval()` + `no_grad()`，
不使用各自训练后的权重。

## 验收容限

容限在实验前固定，参考 PaddleFormers #4591 的 CINN 对比实验：

| 指标 | 容限 |
| --- | --- |
| 前 20 步 loss 最大绝对误差 | <= 1e-2 |
| 最后 100 步 loss 平均绝对误差 | <= 1e-2 |
| 全部步 loss 平均绝对误差 | <= 1e-2 |
| 推理 logits 最大绝对误差 | <= 1e-2 |
| 推理 logits 平均绝对误差 | <= 1e-3 |
| 推理 argmax 一致率 | >= 0.99 |

同一套容限与固定配置已同步到本目录的 `acceptance.json`，与 `compare_results.py`
中的 `TOLERANCES` 保持一致；修改阈值必须同时更新两处并重新运行
`test_compare_results.py` 中的一致性测试。

`compare_results.py` 同时检查训练/推理步数、数值有限性、非零梯度与参数更新、
资源 SHA256、逐步输入哈希一致性、CINN 编译证据与 `cinn_runtime.jit_kernel` 日志证据。
缺少任何必要结果都会失败。性能统计排除预热步、插桩步和编译冷启动，
冷启动耗时单独记录在 `completed.json` / `result.json`。

CINN 模式固定设置 `FLAGS_print_ir=true`：编译期打印 IR 以产生真实 JIT Kernel 日志，
训练与推理两个任务都强制采集 `cinn_runtime.jit_kernel` 证据并写入
`cinn_jit_kernel_evidence.json`；IR 打印只发生在编译（预热）阶段，
不影响稳定运行计时。该标志同时记录在 `run.json` 的 `flags` 与编译证据
`print_ir` 字段中，验收时强制为真。

正式训练学习率取 1e-4：千步点对点轨迹比较对算子级 ~1e-7 浮点舍入差的混沌
放大敏感（lr=1e-3 时末 100 步 loss 平均差实测 1.135e-2，超出 1e-2 容限；
两条曲线宏观一致但逐点分离），降低学习率可将放大约束在固定容限内。
训练步数 1000、预热 50、全部容限与验收逻辑保持不变。
注意：`asset_manifest.json` 中 `optimizer` 的 `lr=1e-3` 指 300 步验证 checkpoint
的训练配置，与此处 1000 步正式对比使用的 `1e-4` 用途不同，并非前后矛盾。

## 已验证结果

RTX 5090、Paddle 3.3.0、CUDA 12.9、FP32、TF32 关闭；动态图与 CINN 各 1000 步训练、
各 150 次独立推理（同一 checkpoint）：

| 指标 | 数值 |
| --- | --- |
| 最终 loss | 4.080563545227051（两侧相同） |
| loss 最大绝对误差 | 9.536743e-7 |
| loss 平均绝对误差 | 7.605553e-8 |
| logits 最大绝对误差 | 2.622604e-6 |
| logits 平均绝对误差 | 1.992286e-7 |
| argmax 一致率 | 100% |
| 训练稳定阶段 | 6.021083 → 3.353840 ms/step（约 1.80 倍） |
| 推理稳定阶段 | 1.339630 → 1.173337 ms（约 1.14 倍） |

性能统计剔除首次编译冷启动、预热步与插桩步。完整结果见 AIStudio 模型空间的
`scripts/comparison/comparison.json` 与 `scripts/comparison/loss-comparison.csv`。
这是小型配置的短程数值回归与单卡性能测量，不代表完整模型质量、多卡扩展或长程收敛，
也未在国产芯片上验证。

## 许可与范围

- PaddleFormers 代码与本目录脚本：Apache License 2.0。
- 数据：Tiny Shakespeare 来自 karpathy/char-rnn，该仓库 README 声明 MIT
  （<https://github.com/karpathy/char-rnn#license>）。
- 原论文官方实现：Microsoft UniLM 仓库根目录 LICENSE 为 MIT
  （<https://github.com/microsoft/unilm/blob/master/LICENSE>）。
- checkpoint：由上述实现在 Tiny Shakespeare 上自行训练的小型验证权重，
  不是官方预训练权重，也不是官方 checkpoint 的缩层版本。
- 以上仅陈述各仓库/文件自身的许可事实，不构成对第三方数据或衍生权重的额外授权；
  PaddleFormers 的 Apache-2.0 不自动扩展到数据、上游实现或 checkpoint，再分发时请自行核对条款。
