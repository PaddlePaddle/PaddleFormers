# PaliGemma2 图文 CINN 测试（缩层 checkpoint）

模型实现来自 [PR #4770](https://github.com/PaddlePaddle/PaddleFormers/pull/4770) 合入的
`paddleformers/transformers/paligemma2/`；CINN 复现入口遵循
[PR #4591](https://github.com/PaddlePaddle/PaddleFormers/pull/4591) 系列入口的结构与验收方式
（同 `tests/cinn/internvl3`、`tests/cinn/internvl3_5`）。
动态图与 CINN 加载同一份缩层 checkpoint、同一批固定图文输入、同一精度与随机种子，
分别在独立进程中执行，仅编译方式不同。

## 资源链接

| 资源 | 地址 |
|---|---|
| AIStudio 模型空间 | https://aistudio.baidu.com/modelsdetail/56798/space |
| AIStudio 模型介绍 | https://aistudio.baidu.com/modelsdetail/56798/intro |
| 模型仓库 Repo ID | `PaddleCFD/PaliGemma2-3B-PT-448-CINN` |
| Git 仓库（LFS） | https://git.aistudio.baidu.com/PaddleCFD/PaliGemma2-3B-PT-448-CINN.git |
| 固定 commit | `200f0e683d584fb87f42e794fe3e7aa678d86db4` |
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
Transformers 5.3.0、NumPy 1.26.4、safetensors 0.7.0、Pillow 12.1.0；绘图依赖 matplotlib（可选）。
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

# 从固定 AIStudio commit 下载并校验；已存在且校验通过的权重会直接复用，不重复下载
"$PYTHON_BIN" tests/cinn/paligemma2/prepare_assets.py --stage download \
  --checkpoint-dir "$CHECKPOINT_DIR"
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

```bash
"$PYTHON_BIN" tests/cinn/paligemma2/prepare_assets.py --stage data \
  --checkpoint-dir "$CHECKPOINT_DIR" --data-dir "$DATA_DIR"
```

固定单样本（batch=1）：matplotlib 自带示例图 `grace_hopper.jpg`（美国海军公开领域照片），
prompt `caption en`，图注 "A portrait of a woman wearing a navy uniform and a headset."。
经 PaliGemmaProcessor 展开 1024 个图像 token + BOS，监督 14 个图注 token（shifted next-token CE，
图像与 prompt 位置 label=-100），序列长 1042。生成 `paligemma2_grace_hopper.npz` 与记录
图像 SHA256、输入数组 SHA256、监督位置的 JSON，每次运行前校验。若不便使用 matplotlib 示例图，
可用 `--image` 指定自有图片，脚本会重新生成同结构的固定样本。

## 执行

```bash
export CHECKPOINT_DIR=/path/to/paligemma2_reduced
export DATA_DIR=/path/to/fixed-sample
export RESULTS_DIR=/path/to/results

# 快速流程：两端各 10 步训练与 10 次推理（前 5 步/次预热）
STEPS=10 WARMUP=5 INFER_STEPS=10 bash tests/cinn/paligemma2/run_model.sh
STEPS=10 WARMUP=5 INFER_STEPS=10 bash tests/cinn/paligemma2/run_model_cinn.sh

# 正式流程：两端各 300 步训练与 150 次推理（前 50 步/次预热）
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

## 实测结果（RTX 5090 单卡 FP32，2026-12-14，来源 `comparison.json` 与原始日志）

| 指标 | 门槛 | 实测 |
|---|---|---|
| 初始 logits 最大 / 平均绝对差（幅值 265.56） | 0.5 / 0.05 | 1.14e-4 / 1.03e-5 |
| 全位置 argmax 一致率 | ≥0.99 | 1.0（14 个监督位置一致） |
| 前 10 步 loss 最大差 | 0.05 | 5.44e-5 |
| 首步梯度采样最大差 | 0.05 | 3.62e-5 |
| 末 100 步 loss MAE | 0.5 | 5.11e-10 |
| 末 100 步平均 loss | — | 1.11038e-5 / 1.11040e-5 |
| 训练稳态耗时中位数 | — | dynamic 108.10 ms/步 / CINN 108.21 ms/步（-0.10%） |
| 推理稳态耗时中位数 | — | dynamic 34.48 ms/次 / CINN 35.47 ms/次（-2.77%） |
| 峰值显存（训练 / 推理） | — | 14.17 GiB / 8.04 GiB |

CINN 编译证据：CINN 训练与推理日志各含 1 处 `Compiling subgraph with CINN backend`，
dynamic 日志为 0 处。**当前缩层配置（2+2 层）未获得性能提升**，以上数值如实保留。

## AIStudio 实验日志

- 模型空间：https://aistudio.baidu.com/modelsdetail/56798/space
- 训练日志：`scripts/train_log/dy.txt`、`scripts/train_log/cinn.txt`（TXT 后缀因平台文件类型限制，
  内容与原始 `.log` 逐字节一致）
- 推理日志：`scripts/infer_log/dy.txt`、`scripts/infer_log/cinn.txt`
- 对比结果：`scripts/infer_log/comparison.json`

## 使用许可与已知限制

- 缩层权重衍生自 Google PaliGemma 2，受 [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
  与 [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) 约束，
  **不是** Apache 2.0 / MIT；脚本与日志为 Apache 2.0。测试图片为美国海军公开领域照片。
- 训练为**固定单图文样本**上的收敛与精度对齐测试，不构成完整数据集上的训练收敛或任务泛化结论。
- 推理验证范围为**固定图文前向的 logits / argmax 对齐**，不是完整自回归生成对齐；
  本入口未提供 KV cache / decode / 自由生成测试。
- 性能结论仅适用于本缩层配置与单卡 RTX 5090，未在 V100、A100 或国产芯片上验证。
