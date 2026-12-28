# PaliGemma2 图文 CINN 测试（缩层 checkpoint）

模型实现来自 [PR #4770](https://github.com/PaddlePaddle/PaddleFormers/pull/4770) 合入的
`paddleformers/transformers/paligemma2/`；CINN 复现入口遵循
[PR #4591](https://github.com/PaddlePaddle/PaddleFormers/pull/4591) 系列入口的结构与验收方式
（同 `tests/cinn/internvl3`、`tests/cinn/internvl3_5`）。
动态图与 CINN 加载同一份缩层 checkpoint、同一批固定图文输入、同一精度与随机种子，
分别在独立进程中执行，仅编译方式不同。

## 资源链接

CINN 补充 PR：https://github.com/PaddlePaddle/PaddleFormers/pull/5064

| 资源 | 地址 |
|---|---|
| AIStudio 模型空间 | https://aistudio.baidu.com/modelsdetail/56798/space |
| AIStudio 模型介绍 | https://aistudio.baidu.com/modelsdetail/56798/intro |
| 模型仓库 Repo ID | `PaddleCFD/PaliGemma2-3B-PT-448-CINN` |
| Git 仓库（LFS） | https://git.aistudio.baidu.com/PaddleCFD/PaliGemma2-3B-PT-448-CINN.git |
| 权重/数据固定 commit | `5962e67ff6f325529920788cde592bcdefbaf8f1` |
| 模型迁移 PR | https://github.com/PaddlePaddle/PaddleFormers/pull/4770 |
| CINN 参考 PR | https://github.com/PaddlePaddle/PaddleFormers/pull/4591 |
| 上游模型卡 | https://ai.google.dev/gemma/docs/paligemma |

仓库公开可读（`git ls-remote` 免 Token 已验证）；若后续改为私有，需先在 AIStudio 页面申请访问权限，
再按平台文档配置 Git 凭据，脚本本身不保存任何 Token。

## 固定配置

| 项目 | 本次设置 |
|---|---|
| 参考模型 | google/paligemma2-3b-pt-448（SigLIP-So400m 视觉编码器 + Gemma2-2.6B 文本解码器） |
| 缩层方式 | 仅深度缩层：视觉塔取前 2 层（原 27 层）、文本塔取前 2 层（原 26 层） |
| 保留 | hidden size、attention heads、head dim、词表、多模态投影维度、448×448 输入及 1024 个图像 token 均不变 |
| 文本 | 层数 2 / hidden 2304 / FFN 9216 / Q heads 8 / KV heads 4 / head dim 288 / vocab 257216 |
| 视觉 | 层数 2 / hidden 1152 / FFN 4304 / heads 16 / patch 14，输入 448×448，1024 个图像 token |
| 参数量 | 783,355,936（去重后，`lm_head` 与词嵌入绑定）；state dict 张量总数 1,375,981,600（绑定权重计两次）；FP32 checkpoint 5,503,933,384 字节 |
| 权重 | 上游 BF16 safetensors 取每塔前 2 层转 FP32；除 `num_hidden_layers` 外零修改、零随机初始化；`lm_head` 与词嵌入绑定 |
| 输入 | batch=1，单张 448×448 图片 + `caption en` prompt + 1024 个图像 token，序列长 1042，监督目标为图注后缀的 14 个 token（shifted next-token CE） |
| 训练 | 全参数 AdamW，lr=2e-5，weight_decay=0.01，seed=23；正式 300 步，前 50 步为性能预热 |
| 精度 | FP32、TF32 关闭；无 AMP、无分布式 |
| CINN | 顶层显式 Tensor 参数 wrapper，`to_static(full_graph=False, backend="CINN")`，SOT 自动分图 |
| 编译策略 | 默认关闭 `FLAGS_enable_fuse_parallel_matmul_pass`（`--fuse-parallel-matmul off`）；可显式设为 `on` 或 `default`（框架默认，本环境为 True） |
| 推理 | 相同初始权重上的固定图文前向（150 次，前 50 次预热）；非 KV cache / decode / 自由生成 |

Dynamic 不调用 `to_static`。CINN 不手选层、不设算子黑名单、不冻结任何模块；配置对象的纯 Python `get`
访问使用实例级 `not_to_static`（与 InternVL3 入口相同，避免 AST 转换递归溢出），不改变模型张量运算。
SOT 自动分图不等于所有算子进入一个静态大图：图像特征写回 `inputs_embeds[batch_idx, positions] = ...`
这一 in-place scatter 不被 PIR 静态图支持，实测日志会打印
`eager_utils.cc: Paddle static graph(PIR) not support input out tensor` 并回到 eager 执行；
其余主体仍编译出 CINN 子图（日志 1 处 `Compiling subgraph with CINN backend`）。
本入口不隐藏该回退，也不把它计作“全部算子已 CINN 化”。dynamic 基线不得出现 CINN 编译标记。
本入口不保存最终权重或优化器断点，不支持 RESUME，不覆盖已有结果。

## 环境

单张 RTX 5090（32 GB），Python 3.12.16，Paddle 3.3.0（CUDA 12.9，cuDNN 9.9.0），
Transformers 5.3.0、NumPy 1.26.4、safetensors 0.7.0、Pillow 12.1.0；默认数据与权重均从 AIStudio 仓库下载校验，不依赖 matplotlib，仅 `--stage rebuild-data` 本地重建时需要 matplotlib 示例图（可用 `--image` 指定自有图片）。
从当前 PaddleFormers checkout 导入模型；实际依赖版本、GPU、代码和资源哈希写入每次运行的 `run.json`。

## 获取权重（AIStudio 分片）

权重以两片无损分片存储，由 Git LFS 管理：

| 文件 | 字节数 | SHA256 |
|---|---|---|
| `model_state.part-00.bin` | 3,000,000,000 | `335b1b421fbf8329543db10b2bd6ca3ff7902ac9c12bcaf2252411d08e5a9728` |
| `model_state.part-01.bin` | 2,503,933,384 | `0d8e7f35b8f447dfe53e91e4e58a3f7c70603e55f059abaff1a88c9e664901a9` |
| 合并后 `model_state.pdparams` | 5,503,933,384 | `9f69b06a227d631b5b49749e325da1a72f8f6248ae3510d44ea0abb3855b0931` |

脚本入口（推荐，自动完成下载、分片校验、合并与整文件校验）：

```bash
export PYTHON_BIN=python
export CHECKPOINT_DIR=/path/to/paligemma2_reduced
export DATA_DIR=/path/to/fixed-sample

# 从固定 AIStudio commit 下载并校验权重与固定数据；已校验通过的资源会直接复用
"$PYTHON_BIN" tests/cinn/paligemma2/prepare_assets.py --stage download \
  --checkpoint-dir "$CHECKPOINT_DIR" --data-dir "$DATA_DIR"
```

手动等价流程（需要 `git` 与 `git-lfs`）：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://git.aistudio.baidu.com/PaddleCFD/PaliGemma2-3B-PT-448-CINN.git
cd PaliGemma2-3B-PT-448-CINN
git checkout 200f0e683d584fb87f42e794fe3e7aa678d86db4
git lfs install --local && git lfs pull
cd checkpoints/paligemma2_reduced
sha256sum -c parts.sha256
cat model_state.part-00.bin model_state.part-01.bin > model_state.pdparams
sha256sum -c model_state.sha256
```

也可从上游原始权重本地重建（需约 6 GB 上游文件；除层数外零修改）：

```bash
"$PYTHON_BIN" tests/cinn/paligemma2/prepare_assets.py --stage checkpoint \
  --source-dir /path/to/paligemma2-3b-pt-448 --checkpoint-dir "$CHECKPOINT_DIR"
```

`--stage checkpoint` 逐张量映射并校验形状后写 FP32 `model_state.pdparams`，生成
`checkpoint_manifest.json`（上游文件 SHA256、缩层配置、逐张量 SHA256、参数量）；加载时用
`tests/cinn/checkpoint_utils.py` 的严格加载校验缺失/多余/形状不匹配，禁止静默随机补齐。
任何一步校验失败立即退出，不会覆盖已通过校验的完整权重。

## 获取测试数据

固定图文样本已随 AIStudio 仓库发布在 `datasets/paligemma2_fixed_sample/`，默认直接下载并逐文件
SHA256 校验，不依赖现场重建：

| 文件 | 字节数 | SHA256 |
|---|---|---|
| `grace_hopper.jpg` | 61,306 | `a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130` |
| `paligemma2_grace_hopper.json` | 788 | `e1c1740228c042a0735ad090df0a42bc477bde4ea6b62435daf513e00dd25b09` |
| `paligemma2_grace_hopper.npz` | 2,443,084 | `06d22e26ee28655f4e6ca691e2916e45b4c8ae38ae516427fef91c972fed6c35` |

脚本入口（推荐，自动下载并校验，已存在且校验通过的数据直接复用，幂等）：

```bash
export DATA_COMMIT=5962e67ff6f325529920788cde592bcdefbaf8f1
"$PYTHON_BIN" tests/cinn/paligemma2/prepare_assets.py --stage data \
  --checkpoint-dir "$CHECKPOINT_DIR" --data-dir "$DATA_DIR" \
  --aistudio-commit "$DATA_COMMIT"
```

`--stage download` / `--stage all` 会同时下载并校验权重与数据，`--stage data` 只处理数据。
固定单样本（batch=1）：matplotlib 自带示例图 `grace_hopper.jpg`（美国海军公开领域照片），
prompt `caption en`，图注 "A portrait of a woman wearing a navy uniform and a headset."。
经 PaliGemmaProcessor 展开 1024 个图像 token + BOS，监督 14 个图注 token（shifted next-token CE，
图像与 prompt 位置 label=-100），序列长 1042。`paligemma2_grace_hopper.npz` 内含输入数组，
`paligemma2_grace_hopper.json` 记录图像 SHA256、输入数组 SHA256、监督位置，每次运行前校验。

若不便使用仓库内数据，可选本地重建（需 matplotlib 自带示例图，或用 `--image` 指定自有图片）：

```bash
"$PYTHON_BIN" tests/cinn/paligemma2/prepare_assets.py --stage rebuild-data \
  --checkpoint-dir "$CHECKPOINT_DIR" --data-dir "$DATA_DIR"
```

## 执行

```bash
export CHECKPOINT_DIR=/path/to/paligemma2_reduced
export DATA_DIR=/path/to/fixed-sample
export RESULTS_DIR=/path/to/results

# 快速流程：两端各 10 步训练与 10 次推理（前 5 步/次预热）
export RESULTS_DIR=/path/to/results/quick
STEPS=10 WARMUP=5 INFER_STEPS=10 bash tests/cinn/paligemma2/run_model.sh
STEPS=10 WARMUP=5 INFER_STEPS=10 bash tests/cinn/paligemma2/run_model_cinn.sh

# 正式流程：两端各 300 步训练与 150 次推理（前 50 步/次预热）
export RESULTS_DIR=/path/to/results/formal
bash tests/cinn/paligemma2/run_model.sh          # dynamic train+infer
bash tests/cinn/paligemma2/run_model_cinn.sh     # cinn train+infer

# 精度与性能对比（先写 comparison.json，绘图依赖缺失只告警）
"$PYTHON_BIN" tests/cinn/paligemma2/compare_results.py "$RESULTS_DIR"
```

单项入口：`TASK=train STEPS=300 WARMUP=50 bash tests/cinn/paligemma2/train.sh`、
`TASK=infer INFER_STEPS=150 WARMUP=50 bash tests/cinn/paligemma2/infer.sh`；
CINN 侧用 `run_model_cinn.sh` 并设同名环境变量。
默认 GPU_ID=0（可覆盖；已用显存 >10000 MiB 时拒绝启动，`FORCE_GPU=1` 可跳过）。
训练与推理均在预热后取耗时中位数，前后 GPU 同步，排除首步梯度诊断与首次编译；
计时窗口由实际 `warmup` 决定，不硬编码步号区间。
训练包含 forward、loss、backward、AdamW；两端均释放梯度缓冲。
吞吐提升 = `(动态图耗时 / CINN 耗时 - 1) × 100%`，负值如实保留。

## 编译策略与性能定位（2026-12-14）

### 默认策略

本入口默认 `--fuse-parallel-matmul off`，即关闭 `FLAGS_enable_fuse_parallel_matmul_pass`，
其余 CINN 编译保持开启；`on` 与 `default`（保留框架默认，本环境 Paddle 3.3.0 为 True）均可通过
`CINN_FUSE_PARALLEL_MATMUL` 或 Python 参数复现。实际值经 `paddle.get_flags` 校验后写入
`run.json`/`result.json` 的 `compiler_policy`，`compare_results.py` 将其列为配对一致性字段，
不同编译策略的结果不会被相互比较。

Profiler 结果表明该 pass 减少了部分并行 matmul 调用，同时产生额外 concat
与权重搬运。Profiler（推理，按每步 5 次同步事件确认捕获 5 步；仅用于定位，不作为性能结果）显示：

| 指标（每步） | Dynamic | CINN fusion on（旧默认） | CINN fusion off（新默认） |
|---|---:|---:|---:|
| GPU kernel 数 | 582 | 456 | 461 |
| GPU busy 时间 | 34.4 ms | 33.8 ms | 33.9 ms |
| matmul kernel 数 / 耗时 | 73 / 30.9 ms | 61 / 30.6 ms | 73 / 31.1 ms |
| concat kernel 数 / 耗时 | 12 / 0.066 ms | **18 / 0.191 ms** | 12 / 0.070 ms |
| softmax kernel 数 | 8 | 4 | 4 |
| nonzero kernel 数 / 耗时 | 1 / 0.042 ms | 1 / 0.068 ms | 1 / 0.072 ms |

fusion on 每步减少 12 次 matmul 启动，但多出 6 次 concat（合并 MLP/注意力并行权重），净效果是推理变慢；
off 后 concat 回落到 dynamic 同等水平，配对短测中推理差距由 -0.75% 收窄至 -0.31%。
CINN 的 kernel 数明显少于 dynamic，但 GPU busy 33.8 ms 低于端到端 34.6 ms，存在约 0.8 ms/步的
GPU 空转（fusion off 后约 0.5 ms）；dynamic 的 GPU busy 与端到端基本相等，说明剩余差距来自
CINN 运行期调度/同步间隙，而不是 kernel 数量。

训练阶段拆解（dynamic，CUDA event 插桩，5 步）：forward 36.74 ms、backward 56.36 ms、
optimizer 15.05 ms。forward 内 lm_head 22.32 ms（约 61%）、视觉塔 3.23 ms（约 9%）、
多模态投影 0.10 ms，文本塔其余约 11 ms（约 30%）。CINN 静态图内子模块 hook 不触发，
无法用同一方法拆分，故不给出 CINN 模块占比。

### 3 轮配对短测（50 步预热 + 100 步计时，交替运行顺序，同卡依次执行）

| 策略 | 训练配对增益（3 轮） | 推理配对增益（3 轮） |
|---|---|---|
| fusion on（原默认） | +0.73% / -0.44% / -0.09%，均值 **+0.07%** | -0.73% / -0.65% / -0.87%，均值 **-0.75%** |
| fusion off（新默认） | +0.36% / +0.33% / -0.08%，均值 **+0.20%** | -0.20% / -0.32% / -0.40%，均值 **-0.31%** |

增益 = `(dynamic / cinn - 1) × 100%`。原始实验报告的推理 -2.77%、训练 -0.10% 未在本次
3 轮配对中按原幅度复现；当前环境可稳定复现的是 fusion on 下约 -0.75% 的推理差距。

### 剩余瓶颈与未做模型修改的原因

Profiler 显示每步最大的单个 kernel 是 LM Head 的 FP32 cutlass SIMT SGEMM（约 22.4 ms，
占 forward 的 61%），其后是文本塔/视觉塔的 GEMM；FP32 下无法使用张量核，CINN 对该部分
无可观收益。CINN 的 kernel 数比 dynamic 少约 22%，但端到端仍略慢，差异主要来自运行期调度与
阻塞式同步：trace 中 CINN 的 `cudaMemcpy`（阻塞 D2H）单次约 1.2–1.7 ms，dynamic 约 0.5–0.8 ms；
`forward()` 中 L512 的 `int(...sum().item())` token 数量校验、L517 的 `nonzero` 与 L519 的原地
索引赋值都会触发数据相关同步/图断裂（编译日志见
`eager_utils.cc: Paddle static graph(PIR) not support input out tensor`）。
由于仅通过脚本级编译策略已缩小多轮短测中的推理性能差距，按要求未修改模型源码；图文融合写回逻辑保持不变，
避免为 CINN 单独引入不同的计算路径。

## 验收与输出

`acceptance.json` 固定本地门槛；阈值按初始 checkpoint 实测幅值（loss ≈ 1.37e2、logits ≈ 2.7e2）
预先确定并记录，不根据最终结果倒推：

- 两端身份项（checkpoint、输入、代码、环境 SHA256）必须完全一致；dynamic 日志不得出现 CINN 编译标记，
  CINN 日志必须出现该标记；空计时窗口、NaN/Inf、缺失结果均判定失败。
- 初始 logits（每 32 个位置采样、末位置、14 个监督位置）最大绝对差 ≤ 0.5、平均绝对差 ≤ 0.05；
  全位置 argmax 一致率 ≥ 0.99。
- 前 10 步训练 loss 最大绝对差 ≤ 0.05；首步逐参数梯度采样（每参数 ≤1024 个元素）
  最大绝对差 ≤ max(0.05, 梯度幅值 × 2%)。
- 300 步训练末 100 步 loss MAE ≤ max(0.5, 末 100 步均值 × 5%)。
- 输出含逐步 loss 与耗时（`steps.jsonl`）、首步梯度审计（`gradient_audit.json`）、
  初始 logits/argmax（`first_*.npy`）、`run.json`、`result.json`；汇总写 `comparison.json`。

## 实测结果

### 当前默认策略（fusion off，2026-12-14 正式 300 步 + 150 次，RTX 5090 单卡 FP32）

| 指标 | 门槛 | 实测 |
|---|---|---|
| 初始 logits 最大 / 平均绝对差（幅值 265.56） | 0.5 / 0.05 | 9.92e-5 / 4.75e-6 |
| 全位置 argmax 一致率 | ≥0.99 | 1.0（14 个监督位置一致） |
| 前 10 步 loss 最大差 | 0.05 | 2.29e-5 |
| 首步梯度采样最大差 | 0.05 | 1.14e-5 |
| 末 100 步 loss MAE | 0.5 | 2.55e-10 |
| 末 100 步平均 loss | — | 1.11040e-5 / 1.11040e-5 |
| 训练稳态耗时中位数 | — | dynamic 107.92 ms/步 / CINN 107.73 ms/步（**+0.18%**） |
| 推理稳态耗时中位数 | — | dynamic 34.48 ms/次 / CINN 34.39 ms/次（**+0.28%**） |
| 峰值显存（训练 / 推理） | — | 14.17 GiB / 8.04 GiB |

### 历史结果（fusion on，2026-12-14 早期正式实验，保留不改）

| 指标 | 实测 |
|---|---|
| 训练稳态耗时中位数 | dynamic 108.10 ms/步 / CINN 108.21 ms/步（-0.10%） |
| 推理稳态耗时中位数 | dynamic 34.48 ms/次 / CINN 35.47 ms/次（-2.77%） |
| 末 100 步平均 loss | 1.11038e-5 / 1.11040e-5 |
| 初始 logits 最大差 / argmax | 1.14e-4 / 1.0 |

历史结果在 fusion on 下测得，对应 AIStudio 历史版本日志；新结果在 fusion off 下重新配对测得，
两者不混用。CINN 编译证据：两组 CINN 训练与推理日志各含 1 处
`Compiling subgraph with CINN backend`，dynamic 日志为 0 处。
**当前缩层配置的收益很小（+0.18% / +0.28%），接近噪声，不宣称统计显著加速**。

## AIStudio 实验日志

- 模型空间：https://aistudio.baidu.com/modelsdetail/56798/space
- 训练日志：`scripts/train_log/dy.txt`、`scripts/train_log/cinn.txt`（TXT 后缀因平台文件类型限制，
  内容与原始 `.log` 逐字节一致）
- 推理日志：`scripts/infer_log/dy.txt`、`scripts/infer_log/cinn.txt`
- 对比结果：`scripts/infer_log/comparison.json`
- 当前 AIStudio 日志对应 **fusion off** 的300步训练及150次推理复测。
- fusion on 历史日志保留于 AIStudio 固定历史版本 `200f0e683d584fb87f42e794fe3e7aa678d86db4`。
- 缩层 checkpoint 未发生变化，继续使用原固定权重版本。

## 使用许可与已知限制

- 缩层权重衍生自 Google PaliGemma 2，受 [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
  与 [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) 约束，
  **不是** Apache 2.0 / MIT；脚本与日志为 Apache 2.0。测试图片为美国海军公开领域照片。
- 训练为**固定单图文样本**上的收敛与精度对齐测试，不构成完整数据集上的训练收敛或任务泛化结论。
- 推理验证范围为**固定图文前向的 logits / argmax 对齐**，不是完整自回归生成对齐；
  本入口未提供 KV cache / decode / 自由生成测试。
- 性能结论仅适用于本缩层配置与单卡 RTX 5090，未在 V100、A100 或国产芯片上验证。
