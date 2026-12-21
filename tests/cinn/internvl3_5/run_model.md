# InternVL3.5 图文 CINN 测试

模型与 CINN 脚本同属 [PR #4867](https://github.com/PaddlePaddle/PaddleFormers/pull/4867)。
本入口使用 InternVL3.5-1B 原始预训练权重，不缩层、不缩宽；动态图与 CINN 加载同一份权重和同一批输入。

## 固定配置

| 项目 | 本次设置 |
|---|---|
| 参考模型 | OpenGVLab/InternVL3_5-1B（InternViT-300M + MLP projector + Qwen3-0.6B） |
| 视觉 层数 / hidden / FFN / heads / patch | 24 / 1024 / 4096 / 16 / 14，输入 448×448 |
| 文本 层数 / hidden / FFN / Q heads / KV heads / vocab | 28 / 1024 / 3072 / 16 / 8 / 151936 |
| 参数量 / 权重 | 1,060,897,792；上游 BF16 safetensors（2.12 GB）按模型自身的 HF 转换规则加载为 FP32 |
| 输入 | batch=1，320 tokens（266 个有效 + 54 个 padding），单块 448×448，256 个 `<IMG_CONTEXT>` |
| 数据 | ImageNet 固定 20 张训练图片，prompt `<image>\nClass ID:\n`，目标为三位类别 ID＋EOS |
| 训练 | 全参数 AdamW，lr=2e-6，weight_decay=0.01；1000 steps；无 warmup、无梯度裁剪 |
| 精度 | FP32、TF32 关闭；无 AMP、无分布式 |
| CINN | 顶层显式 Tensor 参数 wrapper，`to_static(full_graph=False, backend="CINN")`，SOT 自动分图 |
| 推理 | 相同初始权重上的固定图文前向；不是 KV cache / decode / 自由生成 |

动态图不调用 `to_static`。CINN 不手选层、不设算子黑名单、不冻结任何模块；
配置对象的纯 Python `get` 访问使用实例级 `not_to_static`，不改变模型张量运算
（否则 `paddleformers/nn/norm.py` 中的 `config.get` 在 AST 转换时递归溢出）。
SOT 自动分图不等于所有算子进入一个静态大图。日志必须出现真实 CINN 编译标记。
本入口不保存最终权重或优化器断点；不支持 RESUME，不覆盖已有结果。

## 与其他图文入口不同的三处设置

以下设置两端完全相同，均写入 `run.json`，依据是本机实测而不是沿用其他模型的数值。

1. **视觉注意力固定为 matmul/softmax 路径。** FP32 下 `F.scaled_dot_product_attention`
   会选择 memory-efficient 内核，同一输入重复调用结果不逐位一致：两次动态图运行首步梯度最大差
   3.2e-4，20 步内 loss 最大差 0.98。测试用 `paddle.nn.functional.sdp_kernel` 只启用 math 路径后，
   两次动态图运行 25 步 loss 与 573 项首步梯度逐位相同。模型代码未修改，语言模型本来就是 eager。
2. **`drop_path_rate` 由 0.1 置为 0。** 随机深度在训练时消耗随机数，无法逐步比较；推理不受影响。
3. **学习率为 2e-6。** 随机初始化缩层入口使用的 2e-5 在本模型全参数、batch=1、无 warmup 的条件下，
   动态图自身 1000 步也不收敛（末 100 步均值 0.61，仍有超过 3 的尖峰）；2e-6 约 300 步降到 0.01 以下。

## 环境

单张 A100-SXM4-80GB，Python 3.10.22，Paddle 3.4.0.post20260907
（commit `4d8f64b704921ab3baebbb7f28bba363f5703af8`，CUDA 12.9，cuDNN 9.9.0），
paddlefleet 0.4.0.post20260909，Transformers 5.3.0、NumPy 1.26.4、Pillow 12.3.0、SciPy 1.15.3、
safetensors 0.8.0。语言模型复用 Qwen3 实现，需要安装 paddlefleet。
从当前 PaddleFormers checkout 导入模型；实际依赖版本、GPU、代码和资源哈希写入每次运行的 `run.json`。
训练显存峰值约 18.2 GiB，推理约 5.9 GiB。

## 获取资源

权重、配置、tokenizer 和预处理配置来自星河模型库 `Saijiehou/InternVL3_5-1B`
（内容与 OpenGVLab/InternVL3_5-1B 一致），`asset_manifest.json` 固定版本、字节数与 SHA256，
下载及加载前均校验。模型库公开时不需要 token；私有期间可导出 `AISTUDIO_ACCESS_TOKEN`，
该 token 只发往 `git.aistudio.baidu.com`，不随重定向转发。
`run_model.py` 还会校验加载后全部 FP32 参数的摘要（`benchmark_identity.json`）。

图片遵守 [ImageNet 使用条款](https://www.image-net.org/download.php)，本仓库不分发图片。
获得授权的源数据后，在新目录重建固定 24 张子集（训练使用前 20 张）；
该文件与其他图文 CINN 入口使用的 `images24.npz` 逐字节相同：

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install scipy matplotlib
export CINN_RESOURCE_DIR=/path/to/new-internvl3_5-resources
export CHECKPOINT_DIR=/path/to/internvl3_5-checkpoint

"$PYTHON_BIN" tests/cinn/internvl3_5/prepare_data.py \
  --train-archive /path/to/imagenet100.zip \
  --val-archive /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --selection tests/cinn/internvl3_5/image_selection.json \
  --asset-manifest tests/cinn/internvl3_5/asset_manifest.json \
  --layout multimodal --output "$CINN_RESOURCE_DIR"

"$PYTHON_BIN" tests/cinn/internvl3_5/download_resources.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/internvl3_5/verify_assets.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
```

如代理导致下载缓慢，可在网络允许直连时给下载命令加 `--no-proxy`。

## 执行

```bash
# 一轮完整验收：两端各 1000 步训练，各 150 次独立推理
"$PYTHON_BIN" tests/cinn/internvl3_5/run_suite.py --output /path/to/new-full-results

# 快速入口：两端各 150 步训练与独立推理（前 50 步预热）；各任务独立进程
export RESULTS_DIR=/path/to/new-smoke-results
bash tests/cinn/internvl3_5/run_model.sh
bash tests/cinn/internvl3_5/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/internvl3_5/compare_results.py "$RESULTS_DIR"

# 单项入口
MODE=dynamic STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/internvl3_5/train.sh
MODE=cinn STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/internvl3_5/train.sh
MODE=dynamic RESULTS_DIR=/path/to/new-infer bash tests/cinn/internvl3_5/infer.sh
MODE=cinn RESULTS_DIR=/path/to/new-infer bash tests/cinn/internvl3_5/infer.sh
```

默认 GPU_ID=0。STEPS 包含预热更新；推理默认总计 150 次，预热 50 次。
训练和推理均在 step 50–149 取耗时中位数，前后 GPU 同步，
排除下载、预处理、H2D、首步梯度诊断及首次编译。
训练包含 forward、loss、backward、AdamW；两端均释放梯度缓冲。
吞吐提升 = `(动态图耗时 / CINN 耗时 - 1) × 100%`，负值如实保留；batch=1 时训练 FPS = `1000 / step 耗时(ms)`。

## 验收与输出

`acceptance.json` 固定本地测试门槛，数值按本模型实测留余量设定，不冒充官方通用标准：

- 相同初始权重、输入、模型代码、环境和编译策略；动态图不得出现 CINN 编译标记。
- 初始 logits（每 32 个位置采样、末位置、4 个监督位置）最大绝对差 ≤ 2e-3，全部位置 argmax 一致。
  实测 9.7e-4，logits 幅值约 18；同一模型 Paddle 与 PyTorch 的 FP32 logits 最大差为 3.1e-3。
- 首步采样梯度最大绝对差 ≤ 1e-3（实测 3.2e-4）；所有参数梯度存在且有限，
  视觉 / 文本 / projector 均须有非零梯度。
- 前 10 步 loss 最大绝对差 ≤ 1e-4（实测 1.6e-5）。全参数 AdamW 会在数步内放大末位差异，
  因此前 20 步最大差（实测 1.7e-3）只记录、不设门槛；上文动态图对动态图的分叉说明这不是 CINN 特有的。
- 长程对比要求两端至少 1000 步；末 100 步 loss MAE ≤ max(0.001, 动态图末段均值的 5%)。
  末 100 步平均 loss 和相对首 100 步的降幅只作统计，不设置绝对 loss 或下降比例门槛。
- 为兼容已有命令，保留 --convergence 参数及同名结果字段，含义为长程数值对齐和统计，不自动判定收敛。
- 这些检查只用于固定训练子集上的框架对比，不是完整模型能力或泛化验收。

输出包含逐步 `steps.jsonl`、初始 logits / 梯度样本、环境和哈希、`comparison.json`、
原始 loss 对比图 `loss_raw.png`，以及性能汇总 `status.json`。

## A100 单轮结果（2026-12-04）

模型代码 `b9a30c26`，上述环境，动态图与 CINN 各完成 1000 步训练和 150 次独立推理，冻结的数值检查通过。
下表取各自 step 50–149 的耗时中位数，只有一轮，不说明统计显著性。

| 推理动态图 ms | 推理 CINN ms | 推理吞吐提升 | 训练动态图 FPS | 训练 CINN FPS | 训练吞吐提升 |
|---:|---:|---:|---:|---:|---:|
| 97.107 | 94.515 | +2.74% | 3.113 | 3.251 | +4.42% |

训练耗时 321.197 → 307.591 ms/step。CINN 首步含编译和梯度诊断约 177 秒，推理首步含编译约 93 秒，
均不计入稳定耗时。训练显存峰值 18.12 / 18.22 GiB。

首步 loss 为 5.346396 / 5.346403；初始 logits 最大差 9.70e-4，全部位置 argmax 一致；
首步采样梯度最大差 3.22e-4；前 10 步 loss 最大差 1.65e-5，前 20 步 1.75e-3（不设门槛）。
首步梯度的相对差异集中在视觉塔并随反向深度累积（相对 L2 中位数约 1.7e-4，语言模型约 7e-6）。
末 100 步平均 loss 为 0.00013994 / 0.00009892，尾段 MAE=1.12e-4；
step 400–499 均值为 0.00076276 / 0.00044619。两端从第 300 步起的 100 步平均 loss 均低于 0.01。

无 GPU 的入口回归检查：

```bash
"$PYTHON_BIN" -m unittest tests.cinn.internvl3_5.test_compare_results tests.cinn.internvl3_5.test_delivery
```

CINN 测试不加入默认 CI 收集；以上命令显式执行 CPU 检查。
自定义步数必须超过预热步数；比较脚本从 result.json 记录的实际 warmup 后选取最多 100 个有效计时步。
run_suite 固定使用 50 步预热；自定义 WARMUP 用独立 shell 入口运行。
缺少 matplotlib 时仍保存 comparison.json，安装后重跑比较命令生成 loss 图。
