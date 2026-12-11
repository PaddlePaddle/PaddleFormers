# Mistral 动态图 / CINN 训练与推理

使用当前 checkout 的 `MistralForCausalLM`，对比 Paddle 动态图和 `paddle.jit.to_static(backend="CINN")`。
两个后端在独立进程中，从同一份落盘初始权重和固定输入开始，分别完成前向推理与反向训练。

## 固定配置与范围

| 项目 | `PROFILE=depth2`（推荐复现） | `PROFILE=tiny`（默认快速检查） |
| --- | --- | --- |
| 层数 | Mistral-7B-Instruct-v0.3 的 32 层减为 2 层 | 2 |
| hidden / intermediate | 4096 / 14336，保留原始宽度 | 16 / 32 |
| Q heads / KV heads | 32 / 8 | 4 / 2 |
| 词表 | 32768 | 64 |
| RoPE theta / RMSNorm epsilon | 1000000 / 1e-5 | 10000 / 1e-6 |
| 注意力 | eager，全因果 | eager，sliding window=4 |
| 精度 / batch / 序列长度 | FP32 / 1 / 128 | FP32 / 2 / 8 |
| 初始权重 | seed=23 随机初始化 | seed=23 随机初始化 |
| 数据 | 固定合成 token 1–128 | 固定合成 token 1–16 |
| 训练 | 全参数 SGD，学习率 1e-3，无 momentum | 同左 |

两种配置均不是完整 32 层预训练模型，不代表 7B 任务精度或完整模型性能。
`depth2` 保留原始 hidden、FFN、注意力头和词表维度，仅减少层数；固定合成 token 用于框架数值与训练流程复现。
两端均关闭 AMP、TF32、KV cache 和 fused RMSNorm。

## 环境

复现环境为单张 NVIDIA GeForce RTX 3090（24 GiB）、Python 3.10、Paddle GPU `3.4.0.dev20260324`、CUDA 12.6、cuDNN 9.5.1。
按仓库说明安装 GPU 版 Paddle 和 PaddleFormers 依赖，另需 NumPy；CINN 需要匹配的 CUDA 工具链。
`result.json` 记录 Paddle commit、CUDA/cuDNN 版本、GPU、模型和入口代码摘要。

## 复现权重（AIStudio）

模型库：[yubb/Mistral-7B-Instruct-v0.3-Paddle](https://aistudio.baidu.com/modelsdetail/56626)。
本次自测使用库内 `cinn/depth2-20261211/checkpoint/` 的原宽度两层初始权重（约 2.82 GB），
与本文参考记录的 checkpoint SHA-256 一致；不是旧版 tiny 权重或训练完成后的权重。

- [初始权重 initial.pdparams](https://git.aistudio.baidu.com/api/v1/repos/yubb/Mistral-7B-Instruct-v0.3-Paddle/media/cinn/depth2-20261211/checkpoint/initial.pdparams)
- [配置 config.json](https://git.aistudio.baidu.com/api/v1/repos/yubb/Mistral-7B-Instruct-v0.3-Paddle/media/cinn/depth2-20261211/checkpoint/config.json)
- [文件清单与 SHA-256](https://git.aistudio.baidu.com/api/v1/repos/yubb/Mistral-7B-Instruct-v0.3-Paddle/media/cinn/depth2-20261211/manifest.json)

从仓库根目录下载并核对权重：

```bash
export CHECKPOINT_DIR="$PWD/output/cinn/mistral-depth2-checkpoint"
export AISTUDIO_BASE="https://git.aistudio.baidu.com/api/v1/repos/yubb/Mistral-7B-Instruct-v0.3-Paddle/media/cinn/depth2-20261211"
mkdir -p "$CHECKPOINT_DIR"
wget -c "$AISTUDIO_BASE/checkpoint/config.json" -O "$CHECKPOINT_DIR/config.json"
wget -c "$AISTUDIO_BASE/checkpoint/initial.pdparams" -O "$CHECKPOINT_DIR/initial.pdparams"
(
  cd "$CHECKPOINT_DIR"
  sha256sum -c <<'SHA256'
f2c3305dc7b2ea6ec6c2b36b588c018fb44983af8874ec38208c16557f46740f  config.json
9ae6c0d67d2f13a2ad207923f620ab1543cc5d43b7485a4a3052db5ad5c1e935  initial.pdparams
SHA256
)
```

## 执行训练与推理

使用上面设置的 `CHECKPOINT_DIR`，从仓库根目录执行，选择一张空闲 GPU：

```bash
export PYTHON_BIN=python
export GPU_ID=0
export PROFILE=depth2
export STEPS=100
export WARMUP=20
export RESULTS_DIR="$PWD/output/cinn/mistral-depth2-100"
bash tests/cinn/mistral/run_model.sh
bash tests/cinn/mistral/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/mistral/run.py --output "$RESULTS_DIR" --compare-only
```

首次运行加载 `CHECKPOINT_DIR` 的初始权重并保存到输出目录的 `checkpoint/`，同时生成固定的 `input_ids.npy`；
后续后端严格检查参数名、形状和 FP32 dtype，并加载这份初始权重，不能从另一端训练结束后的权重继续。
未设置 `CHECKPOINT_DIR` 时，入口按 seed=23 随机初始化；复现本文自测请使用上面发布的同一权重。无需下载完整 7B 权重。
两个后端须使用相同环境与配置；更换软件版本后应重新生成配对产物。

也可用一个命令执行两端及对比：

```bash
"$PYTHON_BIN" tests/cinn/mistral/run.py --profile depth2 --steps 100 --warmup 20 \
  --checkpoint-dir "$CHECKPOINT_DIR" --output "$PWD/output/cinn/mistral-depth2-paired"
```

输出目录必须是新的；已经存在的后端记录不会被覆盖。重新运行请修改 `RESULTS_DIR`。
快速检查可用 `PROFILE=tiny STEPS=20 WARMUP=5`，先 `unset CHECKPOINT_DIR` 以免误加载原宽度权重。`INFER_WARMUP=5`、`ITERATIONS=30` 为默认推理设置。
`TASK=train` / `TASK=infer` 可只执行一项；`train.sh` 和 `infer.sh` 支持 `MODE=dynamic/cinn/both`。
同一对照目录中的两端必须使用相同 profile、任务、步数和预热参数。

## 转静态适配

适配仅位于复现入口，不修改 `paddleformers/nn/norm.py` 或 `transformers/tensor_parallel_utils.py`：

- 在 GPU 上初始化真实的单进程 Fleet HCG，使公共 LM head 的并行状态查询在追踪时有有效上下文。
- 参照 `tests/cinn/olmo2`，只对本实例的 `config.get` 加 `paddle.jit.not_to_static`，配置常量读取留在 Python 侧，避免属性访问递归。先保存配置，再绑定该方法，保证 checkpoint 可序列化。
- CINN 模式对整个模型调用 `to_static(backend="CINN")`，使用默认 SOT 子图转换，允许 Python 图中断；不是 `full_graph=True` 的单一完整图。动态图模式不调用 `to_static`。

训练的前向和反向均经过该模型，优化器更新留在动态图。
最终比较必须同时满足数值对齐、完整训练记录以及原始日志中的实际 CINN 编译证据；仅设置开关不能判定通过。

## 输出与验收

```text
$RESULTS_DIR/
├── checkpoint/config.json
├── checkpoint/initial.pdparams
├── input_ids.npy
├── dynamic/
│   ├── run.log
│   ├── result.json
│   ├── logits.npz
│   ├── gradients.npz
│   ├── loss.jsonl
│   └── trained.pdparams
├── cinn/                     # 同样的产物
└── comparison.json
```

`loss.jsonl` 保存每一步原始 loss 与同步耗时；`logits.npz` 为训练前推理输出，`gradients.npz` 为首步完整梯度。
`result.json` 保存逐次推理耗时、逐步 loss 和运行配置。`comparison.json` 检查：

- 两端初始 checkpoint、配置、输入、入口和模型代码 SHA-256 相同，软件与 GPU 元数据一致。
- 推理 logits、首步梯度和逐步 loss 均为有限值，并满足 `rtol=1e-4, atol=1e-5`；输出最大绝对差和平均绝对差。
- 训练步数完整，CINN 日志有实际编译记录，动态图日志没有 CINN 编译记录。

上述容差是本固定实验的诊断标准。
推理耗时为预热 5 次后的 30 次同步前向均值，训练吞吐为排除预热步后的样本数 / 总同步耗时。
训练计时包含 forward、loss、backward 和 SGD 更新，不含梯度拷贝/压缩、loss 日志写入、模型加载和权重保存。
前期编译超过预热窗口时仍会计入耗时。

运行结果校验器的 CPU 回归：

```bash
"$PYTHON_BIN" -m unittest discover -s tests/cinn/mistral -p test_compare.py -v
```

可安装 Matplotlib 后为当前运行生成 loss 对比图：

```bash
"$PYTHON_BIN" tests/cinn/mistral/plot_results.py "$RESULTS_DIR"
```

## 自测耗时与加速效果（2026-12-11）

使用上面的 AIStudio 原宽度两层 checkpoint，在所列 RTX 3090 环境中完成一次配对自测。
推理为固定 128 token 的前向，预热 5 次后统计 30 次；训练两端各执行 100 步，排除前 20 步，统计第 21–100 步。

| 任务 | 不开 CINN | 开启 CINN | 加速比 | 加速百分比 |
| --- | ---: | ---: | ---: | ---: |
| 推理前向（ms/次） | 9.8041 | 12.0002 | 0.8170x | -18.30% |
| 训练（ms/步） | 39.4695 | 41.2675 | 0.9564x | -4.36% |

加速比 = `不开 CINN 耗时 / 开启 CINN 耗时`；加速百分比 = `(加速比 - 1) × 100%`，与 `tests/cinn/olmo2` 的吞吐提升口径一致。
负百分比表示本次自测 CINN 吞吐降低；这次测量没有获得加速。

| 累计计时 | 不开 CINN（s） | 开启 CINN（s） |
| --- | ---: | ---: |
| 30 次推理前向（不含预热） | 0.294124 | 0.360007 |
| 训练第 21–100 步 | 3.157564 | 3.301402 |
| 全部 100 步训练（含预热与首次编译） | 4.394762 | 33.006925 |

上述累计值为入口内部同步计时之和，不含模型加载、日志/梯度落盘和权重保存。
CINN 首次编译开销包含在全部 100 步计时内；推理不是 KV-cache 解码或文本生成。
单次自测仅对应上述环境、配置和计时窗口，设备、软件版本或负载变化时应重新测量。

[reference/performance.json](reference/performance.json) 保存未四舍五入的计时及百分比计算，
[reference/run.json](reference/run.json) 记录配置和环境，
[reference/comparison.json](reference/comparison.json) 保存数值比较和实际 CINN 编译检查。
AIStudio 同目录的 `dynamic/` 和 `cinn/` 提供此次自测的原始 `result.json`、`loss.jsonl`、`run.log.txt`，
`performance.json` 与本目录计时摘要一致。
