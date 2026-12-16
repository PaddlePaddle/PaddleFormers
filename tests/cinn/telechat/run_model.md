# TeleChat 文本 CINN 训推测试

模型实现与测试入口同属 [PR #4768](https://github.com/PaddlePaddle/PaddleFormers/pull/4768)，
人工验收基线为 `ec6cae4`，CINN 复现入口自 `10c50cf` 起提供。本目录只做 TeleChat 纯文本 CausalLM 的固定子集训推对比，
不引入视觉、多模态或生成依赖。

## 固定配置

| 项目 | 本次设置 |
|---|---|
| 官方模型 | Tele-AI/TeleChat-1B（ModelScope 镜像） |
| 层数 | 16 → 1（只缩深度） |
| hidden / FFN / vocab | 2048 / 5460 / 120000，均未缩减 |
| Query / KV heads / head_dim | 32 / 32 / 64 |
| RoPE | 官方 `base_seqlen=8192`、`training_seqlen=8192` |
| 词嵌入共享 | 保留官方 `tie_word_embeddings=false` |
| 参数量 | 541,853,696（13 个张量） |
| 初始权重 | `paddle.seed(42)`、CPU、FP32 随机初始化，**不是**官方预训练权重 |
| 输入 | batch=1，64 tokens；固定 20 条训练样本，第 1 条用于推理 |
| 训练 | 全参数 AdamW，lr=2e-5，weight_decay=0.01 |
| 精度 | FP32、eager attention、TF32 关闭；无 AMP、无 TP/SP/PP |
| CINN | 顶层显式参数 wrapper，`to_static(full_graph=True, backend="CINN")`，整图静态编译 |
| 推理 | 同一初始权重上的固定 64-token 前向；不是 KV Cache decode 或自由生成 |

动态图不调用 `to_static`，也不设置 CINN 相关 FLAGS。CINN 不手选 decoder 层、
不设算子黑名单、不冻结参数、不替换模型 forward。日志必须出现真实编译标记
`Compiling subgraph with CINN backend`，仅凭 FLAGS 或 `to_static` 调用成功不算通过。

CINN 起初与参考入口一样使用 `full_graph=False`（SOT 自动分图）。2026-12-14 的
性能专项排查表明该配置在 1 层模型上被每调用 2.2 ms 的 SOT 派发开销主导，
推理 3.56 ms 中真正的 GPU 工作只有约 1.4-1.5 ms；改为整图静态编译后推理降到
1.52 ms、100 步训练中位 14.35 ms。排查与复测数据见文末“性能专项排查”一节。

`CriterionLayer` 直接消费与每个位置对齐的下一 token 标签，内部不再移位
（见 `paddleformers/datasets/SFTDataset.py` 的 `res_labels = tokens[1:]` 约定）；
本入口显式构造 `labels[i] = token[i + 1]`，最后一个位置不参与 Loss。

## 环境（2026-12-14 实测）

单张 RTX 5090 32GB（GPU 0），Python 3.12.16，Paddle 3.3.0
（commit `cbf3469113cd76b7d5f4cba7b8d7d5f55d9e9911`，编译 CUDA 12.9、cuDNN 9.9.0），
NumPy 1.26.4，Transformers 5.3.0。从当前 checkout 导入 PaddleFormers，
每次运行的实际依赖、代码与资源哈希写入 `run.json`。

`paddleformers` 的 `parallel_matmul` 会读取 `fleet.get_hybrid_communicate_group()`。
本 Paddle 版本中该模块级别名是 `Fleet` 单例的绑定方法，SOT 把模块当作 `self`，
导致读取不到实例属性 `_hcg`。入口在 `fleet.init(is_collective=True)` 之后把同一个
group 对象发布到模块上，只避免这一处 Python 元数据访问进入 SOT；不改变任何张量计算。
`run.json` 中 `fleet_hcg_module_shim` 记录该兼容处理已生效。

## 资源准备

### 已发布权重与数据（AIStudio，推荐）

权重与固定输入已发布到 AIStudio 模型库，直接用 Git LFS 获取即可复现，无需重新初始化：

- 模型页面：https://aistudio.baidu.com/modelsdetail/56812/intro
- 仓库：`PaddleCFD/TeleChat-1B-CINN`（https://git.aistudio.baidu.com/PaddleCFD/TeleChat-1B-CINN.git）

```bash
git lfs install
export TELECHAT_CINN_REPO=/path/to/TeleChat-1B-CINN     # 任选可写目录
git clone https://git.aistudio.baidu.com/PaddleCFD/TeleChat-1B-CINN.git "$TELECHAT_CINN_REPO"
cd "$TELECHAT_CINN_REPO" && git lfs pull

export CHECKPOINT_DIR="$TELECHAT_CINN_REPO/cinn/telechat/depth_only_fp32"   # initial.pdparams + config.json
export DATA_DIR="$TELECHAT_CINN_REPO/scripts/data"                          # train_inputs.npz + infer_inputs.npz
sha256sum "$CHECKPOINT_DIR/initial.pdparams"   # 11cf8c474a87bc54e1e69b1456b44b564621301b095952e5893aa4fb51ed330b
sha256sum "$DATA_DIR/train_inputs.npz"         # 4ee7e7c654d285bf872e867b467df9108461eb6ae08074ef0814c4127ff98299
sha256sum "$DATA_DIR/infer_inputs.npz"         # cbea6af8c258b6e308e338b0a8df7edb4ef72b5b8bea84b630f1cce49035a651
```

`asset_manifest.json` 记录每个文件的仓库路径、字节数与 SHA256；`run_model.py`
启动时按该清单校验 `CHECKPOINT_DIR` 与 `DATA_DIR`，不匹配即退出。

AIStudio 只允许 `.txt` 后缀，仓库中的日志为 `scripts/train_log/dy.txt`、
`scripts/train_log/cinn.txt`、`scripts/infer_log/dynamic.txt`、`scripts/infer_log/cinn.txt`；
本地脚本运行仍写同名 `.log`，两者内容一致，均为逐步 loss/耗时。

### 本地重新生成（可选）

配置与 tokenizer 来自上游固定仓库（ModelScope `TeleAI/TeleChat-1B`）：
`config.json`、`tokenizer.model`、`tokenizer_config.json`、`specail_tokens_map.json`、
`tokenization_telechat3.py`。上游 `tokenizer_config.json` 把 eos/unk 写反，
加载时按 `specail_tokens_map.json` 与模型配置固定为 unk=0、bos=1、eos=2、pad=3。

缩层权重只生成一次，随机初始化，不下载 1B 预训练权重：

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" tests/cinn/telechat/prepare_checkpoint.py \
  --official-config /path/to/telechat-1b/config.json \
  --tokenizer-dir /path/to/telechat-1b/tokenizer \
  --checkpoint-dir /path/to/telechat-checkpoint \
  --data-dir /path/to/telechat-data
```

脚本写出 `initial.pdparams`、`config.json`、`README.md`、固定 `train_inputs.npz` /
`infer_inputs.npz` / `data_meta.json`，并生成仓库内的 `asset_manifest.json`
（字节数与 SHA256）。已存在权重时可用 `--data-only`：先重建同 seed 模型并逐张量
比对，确认权重确为该固定初始化后再补数据，避免重复生成权重。

训练文本复用 `tests/cinn/minimax/data/gsm8k_24.jsonl` 的前 20 条（
[grade-school-math](https://github.com/openai/grade-school-math)，MIT），
每条 `question + 换行 + answer` 截断为 64 个输入 token 和 64 个下一 token 标签，
所有有效 token 均小于 120000，窗口填满、无 padding，因此 attention_mask 全为 1。

## 执行

四种运行均由 `run_model.py` 同一个实现完成，只切换 `--mode`：

```bash
# 资源来自上一节：AIStudio clone（或本地生成）的目录
export TELECHAT_CINN_REPO=/path/to/TeleChat-1B-CINN
export CHECKPOINT_DIR="$TELECHAT_CINN_REPO/cinn/telechat/depth_only_fp32"
export DATA_DIR="$TELECHAT_CINN_REPO/scripts/data"
export PYTHON_BIN=/path/to/python

# 冒烟：两端各 5 步训练与 5 次推理，warmup=1
export RESULTS_DIR=/path/to/new-smoke-results
STEPS=5 INFER_STEPS=5 WARMUP=1 bash tests/cinn/telechat/run_model.sh
STEPS=5 INFER_STEPS=5 WARMUP=1 bash tests/cinn/telechat/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/telechat/compare_results.py "$RESULTS_DIR"

# 正式：两端各 1000 步训练、150 次推理，warmup=50
export RESULTS_DIR=/path/to/new-full-results
bash tests/cinn/telechat/run_model.sh
bash tests/cinn/telechat/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/telechat/compare_results.py "$RESULTS_DIR" --convergence

# 单项入口
MODE=dynamic STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/telechat/train.sh
MODE=cinn STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/telechat/train.sh
MODE=dynamic RESULTS_DIR=/path/to/new-infer bash tests/cinn/telechat/infer.sh
MODE=cinn RESULTS_DIR=/path/to/new-infer bash tests/cinn/telechat/infer.sh
```

`GPU_ID` 默认 0，`PYTHON_BIN` 默认 `python`；`RESULTS_DIR` 已存在时拒绝覆盖。
四项任务各自独立进程，全部严格加载同一个 `initial.pdparams`，同一张 GPU 顺序执行。
计时前后 GPU synchronize；训练取预热后前 100 个有效步（首步梯度诊断不计时），
推理取预热后前 100 次。编译冷启动单独记录在 `result.json` 的 `compile_cold_start_ms`。

## 验收

`acceptance.json` 预先固定本地门槛，不冒充官方通用标准：

- 相同 checkpoint、数据、源码、超参数与实际 step 数；动态图日志不得出现 CINN 标记。
- 初始推理 logits、前 20 步 loss、首步采样梯度最大绝对差分别 ≤1e-4；
  所有参数梯度存在、有限，Embedding/Decoder/LMHead 均有非零梯度且参数真实更新。
- 两端各 ≥1000 步，末 100 步平均 loss ≤0.02、相对首 100 步降低 ≥99%，
  末 100 步 loss MAE ≤ max(0.001, 动态图末段均值的 5%)。
- 这些条件只说明固定 20 条子集拟合，不代表任务泛化能力。

`compare_results.py` 逐项失败即报错；输出 `comparison.json`、`status.json` 与
`loss_raw.png`。`test_compare_results.py` 用合成数据覆盖正常通过、超阈值、
缺步、哈希不一致、NaN/Inf、空计时窗口与梯度不一致：

```bash
"$PYTHON_BIN" -m pytest tests/cinn/telechat/test_compare_results.py -q -o addopts=''
```

## 历史结果：原始 SOT 配置（2026-12-14 白天）

冒烟（5 步/5 次，warmup=1）两端 loss 完全相同，首步采样梯度最大差 1.12e-7，
推理 logits 最大差 1.34e-5，argmax 全一致。

正式运行两端各 1000 步训练、150 次推理，均通过 `--convergence` 比较：

| 项目 | 动态图 | CINN | 提升率 |
|---|---:|---:|---:|
| 训练 ms/step（step 50–149 中位数） | 14.635 | 15.173 | -3.55% |
| 训练 step/s（batch=1） | 68.33 | 65.91 | -3.55% |
| 推理 ms/次（50–149 中位数） | 1.904 | 3.559 | -46.49% |
| 训练编译冷启动 ms | 3,673 | 16,409 | — |
| 推理编译冷启动 ms | 780 | 8,812 | — |
| 训练峰值显存 GiB | 8.07 | 8.10 | — |
| 推理峰值显存 GiB | 2.28 | 2.30 | — |

本轮 CINN 没有实现加速，负提升率如实保留；CINN 能正确运行与是否加速是两件事。
推理 CINN 窗口内 min 2.42 ms、中位 3.56 ms，单次测量波动较大，未做多轮统计。
这些数字对应旧 `full_graph=False` 配置，保留为原始验收记录；原因与修复见下节。

精度与收敛：

- 前 20 步 loss 最大绝对差 9.54e-7；首步采样梯度（逐张量最多 1024 点）最大绝对差 1.12e-7。
- 初始权重推理 logits 全量最大绝对差 1.34e-5，64 个位置 argmax 全部一致。
- 首 100 步平均 loss：5.178730046 / 5.178730043；末 100 步：0.005221536 / 0.005221532。
- 末 100 步 loss MAE 1.44e-8 ≤ 0.001；相对首 100 步降低 99.899%，末段均值 ≤0.02，
  达到参考 PR 的固定子集收敛门槛。
- 首步梯度均存在且有限；Embedding 73,728 个非零梯度元素、Decoder 全参数非零、
  LMHead 245,760,000 个非零元素；首步参数实际更新量 2.0e-5。

动态图与 CINN 日志均逐步记录 loss（`steps.jsonl`），本目录不提交权重、日志或运行产物。

## 性能专项排查（2026-12-14 晚）

原始 CINN 推理 3.559 ms 的耗时不在 GPU：同进程五条执行路径各 warmup 50、计时 100 次
（同 checkpoint、同输入、FP32、同一 wrapper），P50 如下：

| 路径 | wall P50 ms | wall P95 ms | CUDA event P50 ms | 首调用 ms |
|---|---:|---:|---:|---:|
| A 动态图 | 2.199 | 4.220 | 2.190 | 3,523 |
| B SOT（无 CINN） | 5.261 | 9.575 | 5.247 | 14,139 |
| C SOT + CINN（旧配置） | 3.642 | 5.904 | 1.372 | 14,949 |
| D 整图静态（无 CINN） | 1.681 | 2.225 | 1.673 | 12,845 |
| E 整图静态 + CINN | 1.525 | 1.746 | 1.539 | 28,535 |

五条路径 logits 与 A 的最大绝对差：B/D 为 0，C 为 1.34e-5，E 为 1.36e-5，64 个位置
argmax 全部一致。CINN 编译标记只在 C/E 出现。单独拆分 CPU 派发与 GPU 等待（各 100 次）：
A 1.85/0.99 ms、B 3.53/0.87 ms、C 1.56/0.91 ms、D 0.63/1.08 ms、E 0.60/1.09 ms；
C 的 wall 比 event 稳定多出 2.24 ms，说明 CINN 子图在独立流上，默认流事件只看到 1.37 ms。

Profiler（同进程 5 步）显示 CINN 把每步 GPU kernel 数从 67 降到 33，并出现
`StaticKernelLaunch`；主导 kernel 是 LMHead 的 FP32 cutlass sgemm（约 0.96 ms/步），
GEMM 占两端 GPU kernel 时间的 93% 以上，cast 从每步 19 个降到 10 个；attention、
RMSNorm、RoPE、elementwise 合计不足 0.05 ms/步，没有 memcpy 为主的拷贝阶段。
没有出现以 `cinn` 命名的 kernel 名称，融合证据以 kernel 数与静态派发为准。

结论：`full_graph=False` 的 SOT 每调用额外花费约 2.2 ms，把 1.37-1.5 ms 的 GPU 工作
掩盖成 3.6 ms；B（5.26 ms）证明这部分开销来自 SOT 派发而不是 CINN。训练侧旧配置
前 100 步 15.17 ms、第 407 步后升到 29.9 ms；450 步对照未复现该漂移（CPU 4.8 GHz、
GPU 2400 MHz/52 °C、无二次编译），说明 SOT 路径对宿主 CPU 争用敏感，而非 CINN 内核退化。

因此只改一处编译配置：`run_model.py` 的 `to_static(full_graph=True, backend="CINN")`
（原为 `full_graph=False`），不使用算子黑名单、不改模型前向、不改精度门槛。
复测（各 100 步训练 + 150 次推理，warmup 50，四项任务独立进程、同一 GPU 顺序执行）：

| 顺序 | 训练 动态/CINN | 推理 动态/CINN |
|---|---|---|
| 动态先跑 | 16.79 / 14.35 ms（+17.1%） | 2.297 / 1.518 ms（+51.3%） |
| CINN 先跑 | 17.12 / 14.43 ms（+18.7%） | 2.270 / 1.538 ms（+47.6%） |

复测精度：前 20 步 loss 最大差 1.9e-6，首步采样梯度最大差 9.3e-8，推理 logits
最大差 1.36e-5，argmax 全一致，比较器 `status=passed`。整图编译冷启动更高
（训练 25.4 s、推理 8.6 s，旧配置 16.4 s / 8.8 s），按约定单独记录、不计入逐步耗时。

Paddle 3.3.0 实测只注册了 `FLAGS_use_cinn`、`FLAGS_prim_enable_dynamic`、
`FLAGS_prim_forward/backward`、`FLAGS_enable_pir_api`、`FLAGS_new_executor_serial_run`、
`FLAGS_use_stream_safe_cuda_allocator`；文档中的 `FLAGS_prim_all`、
`FLAGS_cinn_new_group_scheduler`、`FLAGS_group_schedule_tiling_first`、
`FLAGS_cinn_bucket_compile`、`FLAGS_enable_cinn_prim`、`FLAGS_cinn_compile_with_accuracy`
在本版本未注册，设置无效。排查未开启 IR 打印或 CINN 调试日志，也未做 FLAGS 网格搜索。

原始 SOT 1000 步验收材料保留不变；性能专项排查本身没有重跑长程实验。
最终整图静态配置的正式千步结果见下节。

## 最终正式结果（full_graph=True，formal_20261214_230334）

2026-12-14 23:03 以 `to_static(full_graph=True, backend="CINN")` 完成四项正式任务：
动态图/CINN 各 1000 步训练、各 150 次推理，warmup=50，独立进程顺序执行，
全部严格加载同一个随机初始化缩层 checkpoint（**非官方预训练权重**，
SHA256 `11cf8c474a87bc54e1e69b1456b44b564621301b095952e5893aa4fb51ed330b`），
比较器 `--convergence` 返回 `status=passed`。

复现命令（必须显式给出权重与数据目录）：

```bash
export PYTHON_BIN=/path/to/python
export TELECHAT_CINN_REPO=/path/to/TeleChat-1B-CINN
export CHECKPOINT_DIR="$TELECHAT_CINN_REPO/cinn/telechat/depth_only_fp32"
export DATA_DIR="$TELECHAT_CINN_REPO/scripts/data"
STEPS=1000 WARMUP=50 MODE=dynamic RESULTS_DIR=/path/to/results bash tests/cinn/telechat/train.sh
STEPS=1000 WARMUP=50 MODE=cinn    RESULTS_DIR=/path/to/results bash tests/cinn/telechat/train.sh
INFER_STEPS=150 WARMUP=50 MODE=dynamic RESULTS_DIR=/path/to/results bash tests/cinn/telechat/infer.sh
INFER_STEPS=150 WARMUP=50 MODE=cinn    RESULTS_DIR=/path/to/results bash tests/cinn/telechat/infer.sh
"$PYTHON_BIN" tests/cinn/telechat/compare_results.py /path/to/results --convergence
```

| 项目 | 动态图 | CINN | 提升率 |
|---|---:|---:|---:|
| 训练 ms/step（step 50–149 中位） | 16.380 | 14.333 | **+14.29%** |
| 训练 step/s（batch=1） | 61.05 | 69.77 | +14.29% |
| 推理 ms/次（50–149 中位） | 2.083 | 1.533 | **+35.87%** |
| 训练编译冷启动 ms | 15,279 | 34,590 | — |
| 推理编译冷启动 ms | 1,617 | 9,174 | — |
| 训练峰值显存 GiB | 8.07 | 8.07 | — |
| 推理峰值显存 GiB | 2.28 | 2.18 | — |

长程（step 50–999）训练耗时：动态图均值 16.334 ms、P50 16.007、P95 18.457、
标准差 1.118，分段中位 16.38→15.51 ms 缓慢下降；CINN 均值 14.557 ms、P50 14.439、
P95 15.181、标准差 0.302，分段中位 14.33–14.51 ms 平稳。两种模式均未出现旧 SOT
配置约第 400 步后翻倍的漂移。

精度与收敛：前 20 步 loss 最大绝对差 1.91e-6；首步采样梯度最大绝对差 9.31e-8；
全量推理 logits 最大绝对差 1.36e-5，64 个位置 argmax 全一致，无 NaN/Inf；
首 100 步平均 loss 5.178730063 / 5.178729951，末 100 步 0.0052215315 / 0.0052215333，
降低 99.899%，末 100 步 MAE 1.71e-8 ≤ 0.001，末段均值 ≤0.02，达到固定子集收敛门槛
（不代表任务泛化）。CINN 训练与推理原始日志各 1 次
`Compiling subgraph with CINN backend`，动态图两份日志均为 0 次。

完整数值见正式结果目录 `cinn_results_full_graph/formal_20261214_230334/comparison.json`。
权重、固定输入与日志已发布到 AIStudio 模型空间 `PaddleCFD/TeleChat-1B-CINN`
（https://git.aistudio.baidu.com/PaddleCFD/TeleChat-1B-CINN.git，
模型页面 https://aistudio.baidu.com/modelsdetail/56812/intro）。
