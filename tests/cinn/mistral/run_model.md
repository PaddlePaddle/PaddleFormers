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

本次参考环境为单张 NVIDIA GeForce RTX 3090（24 GiB）、Python 3.10、Paddle GPU `3.4.0.dev20260324`、CUDA 12.6、cuDNN 9.5.1。
按仓库说明安装 GPU 版 Paddle 和 PaddleFormers 依赖，另需 NumPy；CINN 需要匹配的 CUDA 工具链。
`result.json` 记录 Paddle commit、CUDA/cuDNN 版本、GPU、模型和入口代码摘要。

从仓库根目录执行，选择一张空闲 GPU：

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

首次运行按 seed=23 创建 `checkpoint/config.json`、`checkpoint/initial.pdparams` 和 `input_ids.npy`；
后续后端严格检查参数名、形状和 FP32 dtype，并加载这份初始权重，不能从另一端训练结束后的权重继续。
无需下载 7B 权重。也可通过 `CHECKPOINT_DIR=/absolute/path/to/checkpoint` 使用同配置的已保存初始权重。
参考摘要记录在 `reference/run.json`；复现该数值结果需使用相同环境与配置。换软件版本后应重新生成配对结果。

也可用一个命令执行两端及对比：

```bash
"$PYTHON_BIN" tests/cinn/mistral/run.py --profile depth2 --steps 100 --warmup 20 \
  --output "$PWD/output/cinn/mistral-depth2-paired"
```

输出目录必须是新的；已经存在的后端记录不会被覆盖。重新运行请修改 `RESULTS_DIR`。
`PROFILE=tiny STEPS=20 WARMUP=5` 可做快速检查。`INFER_WARMUP=5`、`ITERATIONS=30` 为默认推理设置。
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
前期编译超过预热窗口时仍会计入耗时，因此该结果是本入口的测量值，不保证有加速。

运行结果校验器的 CPU 回归：

```bash
"$PYTHON_BIN" -m unittest discover -s tests/cinn/mistral -p test_compare.py -v
```

## 参考结果

2026-12-11 在上述 RTX 3090 环境，`depth2` 两端各完成 100 步训练、5 次推理预热及 30 次独立前向。
参数量为 704,663,552；训练性能统计第 21–100 步。所有数值检查通过，并观察到实际 CINN 子图编译。

| 指标 | 动态图 | CINN |
| --- | ---: | ---: |
| 首步 loss | 11.467666626 | 11.467666626 |
| 第 100 步 loss | 0.00623756088 | 0.00623755157 |
| 推理平均耗时（ms） | 9.8041 | 12.0002 |
| 训练吞吐（samples/s） | 25.3360 | 24.2321 |

| 数值对照 | 最大绝对差 | 平均绝对差 |
| --- | ---: | ---: |
| 推理 logits | 1.31130e-5 | 1.90760e-6 |
| 首步完整梯度 | 1.08033e-6 | 1.45686e-9 |
| 100 步 loss | 9.53674e-7 | 2.38232e-8 |

这一次测量中 CINN 推理耗时增加约 22.4%，训练吞吐降低约 4.4%，因此不宣称加速。
结果仅属于本配置、软件版本和单次配对运行；真实任务或完整模型需另行测量。

快速 `tiny` 配置也通过双 shell 入口、推理及各 20 步训练；logits / 梯度 / loss 最大绝对差分别为
`1.90735e-6` / `5.96046e-7` / `4.76837e-7`。

`reference/comparison.json` 保存数值与性能汇总，`reference/run.json` 固定配置、环境、源码和权重摘要，
`reference/losses.csv` 保存未平滑的逐步数值。完整 checkpoint、梯度、逐步耗时和原始日志由入口生成。
历史公共模块修改版本的通过记录不作为本次验收结果。

![100 步原始 loss](reference/loss_comparison.png)

![逐步 loss 绝对差](reference/loss_diff.png)

可安装 Matplotlib 后为新的运行生成同样的图：

```bash
"$PYTHON_BIN" tests/cinn/mistral/plot_results.py "$RESULTS_DIR"
```
