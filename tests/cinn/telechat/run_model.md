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

`CriterionLayer` 直接消费与每个位置对齐的下一 token 标签，内部不再移位
（见 `paddleformers/datasets/SFTDataset.py` 的 `res_labels = tokens[1:]` 约定）；
本入口显式构造 `labels[i] = token[i + 1]`，最后一个位置不参与 Loss。

## 环境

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

## 最终正式结果（full_graph=True）

以 `to_static(full_graph=True, backend="CINN")` 完成四项正式任务：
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

完整数值见正式结果目录 `cinn_results_full_graph/` 中的 `comparison.json`。
权重、固定输入与日志已发布到 AIStudio 模型空间 `PaddleCFD/TeleChat-1B-CINN`
（https://git.aistudio.baidu.com/PaddleCFD/TeleChat-1B-CINN.git，
模型页面 https://aistudio.baidu.com/modelsdetail/56812/intro）。
