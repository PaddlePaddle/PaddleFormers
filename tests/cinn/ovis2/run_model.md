# Ovis2 动态图 / CINN 训练与推理测试

使用当前 checkout 的 Ovis2 模型实现，单卡 FP32、batch=1。训练调用官方
`paddleformers.cli.train.tuner.run_tuner` 的 VL-SFT 流程，进行全参数训练。
CINN 通过 `paddle.jit.to_static(backend="CINN", full_graph=True)` 编译视觉编码层和
Qwen2 解码层；编译区域写入运行记录。两种模式使用相同初始权重、数据顺序和训练参数。

## 准备环境和模型

在 PaddleFormers 仓库根目录安装支持 GPU/CINN 的 Paddle 与本仓库依赖：

```bash
python -m pip install -e .
python -m pip install matplotlib pillow pyyaml
export PYTHON_BIN=python
export MODEL_DIR=/path/to/Ovis2
export DATA_DIR=/path/to/new-ovis2-data
export RESULTS_DIR=/path/to/new-ovis2-results
export GPU_ID=0
```

`MODEL_DIR` 使用 AI Studio `MiniCPM/Ovis2` 模型空间中的 Ovis2-1B 权重目录，
应包含 `model.safetensors`、`config.json`、Tokenizer 和 Processor 配置。
本入口使用完整模型，保留 checkpoint 中的层数、宽度和词表。
复现时记录 Paddle、PaddleFormers commit、CUDA/cuDNN 和 GPU 信息；脚本自动写入 `runtime.json`。

准备固定的 112 条彩色图形问答数据，按 ErnieKit 图文 SFT 格式保存。
问题作为 prompt，颜色答案作为监督标签：

```bash
"$PYTHON_BIN" tests/cinn/ovis2/prepare_data.py --output "$DATA_DIR"
```

## 运行

动态图和 CINN 分别在独立进程运行。默认各训练 500 step；推理先完成首次编译，
再预热 20 次、正式测量 100 次。可以先设置 `STEPS=30 INFER_STEPS=5` 进行短测。

```bash
bash tests/cinn/ovis2/run_model.sh
bash tests/cinn/ovis2/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/ovis2/compare_results.py "$RESULTS_DIR"
```

单独运行训练或推理：

```bash
MODE=dynamic bash tests/cinn/ovis2/train.sh
MODE=cinn bash tests/cinn/ovis2/train.sh
MODE=dynamic bash tests/cinn/ovis2/infer.sh
MODE=cinn bash tests/cinn/ovis2/infer.sh
```

`STEPS`、`WARMUP`、`INFER_STEPS` 分别控制训练步数、预热次数和推理测量次数。
短测的比较命令需传入对应窗口，如 `--stable-start 21 --stable-end 30`。
每次实验使用新的 `RESULTS_DIR`；训练从 `MODEL_DIR` 加载初始权重，保存日志与统计。
Shell 入口检查 CINN 编译标记，并保留 Python 的失败退出码。

## 输出和统计口径

```text
$RESULTS_DIR/
├── train_log/
│   ├── dy.log                 # 每 step 的 loss 和训练输出
│   ├── cinn.log
│   └── {dy,cinn}/             # steps.jsonl、运行信息、解析后的训练配置
├── infer_log/
│   ├── dy.log                 # 每次推理耗时
│   ├── cinn.log
│   └── {dy,cinn}/             # 耗时、前20位置 logits、所有位置 argmax
├── comparison.json
├── loss.csv
├── loss-comparison.png
└── loss-diff.png
```

训练 FPS 为稳定窗口内样本数除以总 step 耗时，覆盖同步后的 forward、backward、
优化器更新；逐步输入校验及日志写入在计时外。默认统计 step 400–500，含首尾共 101 步，
分别输出两组平均 loss、均值差、逐步 MAE 和最大误差。

推理测量完整图文前向并返回所有位置 logits，关闭 KV cache；正式耗时排除模型加载、
预处理、首次编译和预热。首次前向耗时另存为 `first_forward_s`。
推理吞吐提升为 `(动态图耗时 / CINN 耗时 - 1) × 100%`；
训练提升为 `(CINN FPS / 动态图 FPS - 1) × 100%`。

比较脚本检查权重、数据、代码版本、环境、逐步输入顺序及配置是否一致。
默认 loss 最大绝对差阈值为 `1e-4`，前20位置 logits 最大绝对差阈值为 `1e-3`，
并检查所有位置 argmax 相同；可通过 `--loss-atol`、`--logits-atol` 设置阈值。
日志、权重和运行产物保留在输出目录和模型空间。

CPU 入口与结果统计测试：

```bash
python -m pytest tests/cinn/ovis2/test_benchmark.py -q
```
