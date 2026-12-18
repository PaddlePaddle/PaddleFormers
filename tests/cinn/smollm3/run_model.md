# SmolLM3-3B 动态图 / CINN 训练与推理测试

使用本仓库的 SmolLM3-3B 实现和官方完整权重，保留全部 36 层、2048 隐藏维度及 128256 词表。
动态图与 CINN 使用相同初始权重、数据和训练配置；训练调用官方 SFT 入口进行 FP32 LoRA 微调，推理测量独立的基础模型前向。

## 固定配置

| 项目 | 设置 |
| --- | --- |
| 训练 | 单卡 FP32 LoRA + AdamW，300 步，batch size=1，无梯度累积 |
| LoRA | rank=8、alpha=16、dropout=0；注意力 q/k/v/o 和 MLP gate/up/down，共 15,114,240 个可训练参数 |
| 优化器 | 固定学习率 1e-4，betas=0.9/0.999，epsilon=1e-8，weight_decay=0，无梯度裁剪 |
| 数据 | 随脚本提供的 10 条 GSM8K 样本，固定长度 512，不打乱顺序，重复至 300 步 |
| 显存 | full/uniform/1 层重计算；基础权重、adapter 和梯度均为 FP32 |
| 随机性 | seed=23；LoRA A 确定性初始化，B 为 0；核对初始 adapter 与逐步输入摘要 |
| 推理 | 原始基础权重，FP32、eval，固定输入 `[1, 128]`，关闭 KV cache |
| CINN 编译范围 | 全部 36 个 decoder 的 forward，`paddle.jit.to_static(full_graph=True, backend="CINN")` |
| 动态执行范围 | 外层模型、embedding、RoPE 准备、LM head、loss、Trainer 和优化器 |
| 精度策略 | eager attention，关闭 AMP、TF32、融合 RMSNorm 和并行 matmul 融合；开启精度兼容内核 |

配置中的 `to_static: false` 避免 Trainer 再次编译整模型。
CINN 入口在创建 LoRA 模型后编译 decoder，开启 `FLAGS_use_cinn`、`FLAGS_prim_all` 和 `FLAGS_prim_enable_dynamic`；动态图关闭这三个开关。
本测试使用固定小样本检查编译精度与性能，训练只更新 LoRA 参数。

两端均固定 `FLAGS_deny_cinn_ops=concat`。参考 Paddle 版本在 RoPE 与 GQA 组合的 K 梯度融合内核中出现数值错误，
将拼接保留为原生算子可避开该融合。
此设置仅作用于复现进程，模型实现保持不变；全部 decoder 仍参与 CINN 编译。性能测量关闭额外的算子精度检查。

## 环境和权重

自测环境：单张 NVIDIA GeForce RTX 3090（24GB），Python 3.10.20，Paddle `3.4.0.dev20260324`，CUDA 12.6、cuDNN 9.5.1。
Paddle commit 为 `cc7f1fc73707bb34414a986d2103bdccd9e5f0b7`。本次单卡环境的 `paddlefleet` 和 `paddlefleet-ops` 均未安装。
其他参考版本为 Transformers 5.3.0、NumPy 1.26.4、Datasets 4.8.4。
安装上述 GPU 版 Paddle 及仓库 `requirements.txt` 中的 SFT 依赖；比较脚本需要 NumPy，绘图需要 Matplotlib。
每次运行的 `run.json` 保留实际 Paddle commit、软件版本、设备、模型代码和资源摘要。更换环境后需重新测量。

权重已公开发布至 [AI Studio 模型仓库](https://git.aistudio.baidu.com/yubb/SmolLM3-3B-Paddle)，固定版本为
`898c1a2e596a649671d355ac3ecd153400bb831b`。
来源为 [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)，上游 revision 为
`a07cc9a04f16550a088caea529712d1d335b0ac1`，采用 Apache-2.0 许可。
镜像保留原始 safetensors 参数名和布局，未量化或缩减模型；加载时设置 `convert_from_hf=True`。
9 个必要模型文件合计 6,167,529,097 字节，逐文件 SHA-256 固定在 `asset_manifest.json`。

安装 Git LFS 后，在新目录下载，无需 Access Token：

```bash
git lfs install
export MODEL_PATH="$PWD/models/SmolLM3-3B"
GIT_LFS_SKIP_SMUDGE=1 git clone https://git.aistudio.baidu.com/yubb/SmolLM3-3B-Paddle.git "$MODEL_PATH"
GIT_LFS_SKIP_SMUDGE=1 git -C "$MODEL_PATH" checkout --detach 898c1a2e596a649671d355ac3ecd153400bb831b
git -C "$MODEL_PATH" lfs pull
```

已有同版本权重时，将 `MODEL_PATH` 设为其绝对路径。
`data/train.jsonl` 取自 [GSM8K](https://github.com/openai/grade-school-math) train split 的零基索引
`3903, 2953, 6617, 3162, 2598, 3332, 6761, 5884, 4730, 5956`，原始数据采用 MIT 许可，见 `data/LICENSE`。
聊天模板日期固定为 `07 December 2026`；`data/inference.json` 为首条 prompt 的固定 128-token 输入。
入口在加载 Paddle 前核验模型、训练数据和推理输入。保留 `.gitattributes` 中的数据字节设置。

## 运行

在仓库根目录执行，两种模式顺序使用同一张卡：

```bash
export PYTHON_BIN=python
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GPU_ID=0
export RESULTS_DIR="$PWD/tests/cinn/smollm3/results/full-300"
bash tests/cinn/smollm3/run_model.sh
bash tests/cinn/smollm3/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/smollm3/compare_results.py "$RESULTS_DIR"
```

也可分别调用 `MODE=dynamic bash tests/cinn/smollm3/train.sh`、`MODE=cinn bash tests/cinn/smollm3/train.sh`，
以及两种模式的 `infer.sh`；同一结果目录选择一套入口，重复运行需指定新的 `RESULTS_DIR`。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `MODEL_PATH` | 必填 | 同版本权重目录 |
| `PYTHON_BIN` | `python` | 已安装依赖的解释器 |
| `GPU_ID` | 可选 | 设置可见 GPU |
| `RESULTS_DIR` | `tests/cinn/smollm3/results` | 输出根目录，不覆盖已有任务 |
| `STEPS` | `300` | 训练总步数，含预热 |
| `WARMUP` | `20` | 排除训练性能统计的前若干步 |
| `INFER_WARMUP` | `5` | 推理预热次数，含首次编译 |
| `ITERATIONS` | `30` | 正式推理测量次数 |
| `DEVICE` | `gpu:0` | Paddle 设备，编号基于可见设备 |

短测可设置 `STEPS=2`；默认排除前 20 步，因此短测不产生训练 FPS。
两端的步数、预热与测量次数必须一致。

## 输出和统计

训练和推理分别在独立进程运行，输出到 `$RESULTS_DIR/{dynamic,cinn}-{train,infer}/`。
训练日志位于 `scripts/train_log/{dy,cinn}.log`，推理日志位于 `scripts/infer_log/{dy,cinn}.log`。
比较入口生成 `comparison.json`、逐步 `loss-comparison.csv`、`loss-comparison.png` 和 `loss-diff.png`；日志与运行结果不加入源码提交。

训练 FPS 为第 21–300 步样本数除以同步耗时，覆盖 forward、loss、backward、优化器更新和步内输入/loss 记录开销。
模型加载、编译预热和步回调前的数据读取不计入。推理耗时为 30 次同步前向的算术平均值，另记录中位数；排除模型加载、输入准备、日志写入与 logits 拷贝。

比较入口核对运行环境、权重、数据、模型源码、开关、初始 adapter 与逐步输入，要求全部 300 步完成且所有 36 个 decoder 均有编译缓存。
CINN shell 入口还要求日志存在实际编译记录。
固定精度检查为 FP32 logits 最大绝对差不超过 `1e-2`，全部训练步 loss 最大绝对差不超过 `1e-3`；末 50 步的配对 MAE 单独报告。
性能提升如实输出，允许负值：推理耗时降低为 `1 - cinn_ms/dynamic_ms`，训练吞吐提升为 `cinn_fps/dynamic_fps - 1`。

CPU 检查：

```bash
"$PYTHON_BIN" -m unittest discover -s tests/cinn/smollm3 -p "test_*.py"
"$PYTHON_BIN" tests/cinn/smollm3/run_model.py --help
"$PYTHON_BIN" tests/cinn/smollm3/compare_results.py --help
```

## 自测结果

2026-12-11 在上述 RTX 3090 环境使用统一入口，完成两端各 300 步训练和独立推理。
运行环境、权重与数据、初始 adapter、全部 300 步输入、精度门槛均检查通过；两个 CINN 任务均编译了全部 36 个 decoder。

| 指标 | 动态图 | CINN | 对比 |
| --- | ---: | ---: | ---: |
| 平均前向耗时（ms） | 96.6740 | 91.7111 | 耗时降低 5.13%，吞吐提升 5.41% |
| 训练 FPS（samples/s，第 21–300 步） | 1.3385 | 1.4658 | 提升 9.52% |
| 第 251–300 步平均 loss | 4.68192223e-05 | 4.68201873e-05 | 配对 MAE 为 3.61393e-09 |

全部 300 步 loss MAE 为 `7.23699e-07`，最大绝对差为 `0.000105492771`。
FP32 logits MAE 为 `1.33898e-05`，最大绝对差为 `0.00023078918457`，argmax 一致率为 100%。
以上加速比例使用预热后的测量窗口，首次编译时间保留在原始日志中。逐步数值、同步耗时与对比图由入口写入结果目录。
