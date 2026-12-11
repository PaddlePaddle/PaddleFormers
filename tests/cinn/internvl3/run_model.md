# InternVL3 图文 CINN 测试

模型与 CINN 脚本同属 [PR #4867](https://github.com/PaddlePaddle/PaddleFormers/pull/4867)。
本入口使用 InternVL3-1B 原始预训练权重，不缩层、不缩宽；动态图与 CINN 加载同一份权重和同一批输入。
InternVL3 与 InternVL3.5 共用 `paddleformers/transformers/internvl/` 的实现，区别是语言模型为 Qwen2.5；
InternVL3.5 的入口在 `tests/cinn/internvl3_5/`，两个入口的脚本结构、数据和验收门槛相同。

## 固定配置

| 项目 | 本次设置 |
|---|---|
| 参考模型 | OpenGVLab/InternVL3-1B（InternViT-300M + MLP projector + Qwen2.5-0.5B） |
| 视觉 层数 / hidden / FFN / heads / patch | 24 / 1024 / 4096 / 16 / 14，输入 448×448 |
| 文本 层数 / hidden / FFN / Q heads / KV heads / vocab | 24 / 896 / 4864 / 14 / 2 / 151674 |
| 参数量 / 权重 | 938,193,024；上游 BF16 safetensors（1.88 GB）按模型自身的 HF 转换规则加载为 FP32 |
| 输入 | batch=1，320 tokens（266 个有效 + 54 个 padding），单块 448×448，256 个 `<IMG_CONTEXT>` |
| 数据 | ImageNet 固定 20 张训练图片，prompt `<image>\nClass ID:\n`，目标为三位类别 ID＋EOS |
| 训练 | 全参数 AdamW，lr=2e-6，weight_decay=0.01；1000 steps；无 warmup、无梯度裁剪 |
| 精度 | FP32、TF32 关闭；无 AMP、无分布式 |
| CINN | 顶层显式 Tensor 参数 wrapper，`to_static(full_graph=False, backend="CINN")`，SOT 自动分图 |
| 推理 | 相同初始权重上的固定图文前向；不是 KV cache / decode / 自由生成 |

动态图不调用 `to_static`。CINN 不手选层、不设算子黑名单、不冻结任何模块；
配置对象的纯 Python `get` 访问使用实例级 `not_to_static`，不改变模型张量运算。
这一处理与 InternVL3.5 入口相同：去掉后，`paddleformers/nn/norm.py` 中的 `config.get` 在 AST 转换时递归溢出，
本模型上实测同样如此。
SOT 自动分图不等于所有算子进入一个静态大图。日志必须出现真实 CINN 编译标记。
本入口不保存最终权重或优化器断点；不支持 RESUME，不覆盖已有结果。
prompt 不经过对话模板，不含 InternVL3 的默认系统提示词。

## 沿用 InternVL3.5 入口的三处设置

以下设置两端完全相同，均写入 `run.json`。它们最初是在 InternVL3.5 入口上按实测确定的，
本入口沿用，并在本模型上做了下面写明的验证。

1. **视觉注意力固定为 matmul/softmax 路径。** 两个模型的视觉塔结构相同（InternViT-300M）。
   FP32 下 `F.scaled_dot_product_attention` 会选择 memory-efficient 内核，InternVL3.5 入口实测它对同一输入
   重复调用结果不逐位一致。测试用 `paddle.nn.functional.sdp_kernel` 只启用 math 路径；本模型上两次独立的
   动态图运行，前 20 步 loss 与 517 项首步梯度采样逐位相同。模型代码未修改，语言模型本来就是 eager。
2. **`drop_path_rate` 由 0.1 置为 0。** 随机深度在训练时消耗随机数，无法逐步比较；推理不受影响。
3. **学习率为 2e-6。** 本模型在该学习率下动态图 1000 步收敛（末 100 步平均 loss 9.0e-5）。
   InternVL3.5 入口上 2e-5 不收敛；2e-5 没有在本模型上测试。

## 环境

单张 A100-SXM4-80GB，Python 3.10.22，Paddle 3.4.0.post20260907
（commit `4d8f64b704921ab3baebbb7f28bba363f5703af8`，CUDA 12.9，cuDNN 9.9.0），
paddlefleet 0.4.0.post20260909，Transformers 5.3.0、NumPy 1.26.4、Pillow 12.3.0、SciPy 1.15.3、
safetensors 0.8.0。语言模型复用 Qwen2 实现，需要安装 paddlefleet。
从当前 PaddleFormers checkout 导入模型；实际依赖版本、GPU、代码和资源哈希写入每次运行的 `run.json`。
训练显存峰值约 16.4 GiB，推理约 5.3 GiB。

## 获取资源

权重、配置、tokenizer 和预处理配置来自星河模型库 `Saijiehou/InternVL3-1B`
（内容与 OpenGVLab/InternVL3-1B 一致），`asset_manifest.json` 固定版本、字节数与 SHA256，
下载及加载前均校验。模型库是公开的，不需要 token；如果设置了 `AISTUDIO_ACCESS_TOKEN`，
该 token 只发往 `git.aistudio.baidu.com`，不随重定向转发。
只下载清单中的 10 个文件，不下载也不执行模型库里的远程代码（`*.py`）。
`run_model.py` 还会校验加载后全部 FP32 参数的摘要（`benchmark_identity.json`）。

图片遵守 [ImageNet 使用条款](https://www.image-net.org/download.php)，本仓库不分发图片。
获得授权的源数据后，在新目录重建固定 24 张子集（训练使用前 20 张）；
该文件与其他图文 CINN 入口使用的 `images24.npz` 逐字节相同：

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install scipy matplotlib
export CINN_RESOURCE_DIR=/path/to/new-internvl3-resources
export CHECKPOINT_DIR=/path/to/internvl3-checkpoint

"$PYTHON_BIN" tests/cinn/internvl3/prepare_data.py \
  --train-archive /path/to/imagenet100.zip \
  --val-archive /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --selection tests/cinn/internvl3/image_selection.json \
  --asset-manifest tests/cinn/internvl3/asset_manifest.json \
  --layout multimodal --output "$CINN_RESOURCE_DIR"

"$PYTHON_BIN" tests/cinn/internvl3/download_resources.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/internvl3/verify_assets.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
```

如代理导致下载缓慢，可在网络允许直连时给下载命令加 `--no-proxy`。

## 执行

```bash
# 一轮完整验收：两端各 1000 步训练，各 150 次独立推理
"$PYTHON_BIN" tests/cinn/internvl3/run_suite.py --output /path/to/new-full-results

# 快速入口：两端各 150 步训练与独立推理（前 50 步预热）；各任务独立进程
export RESULTS_DIR=/path/to/new-smoke-results
bash tests/cinn/internvl3/run_model.sh
bash tests/cinn/internvl3/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/internvl3/compare_results.py "$RESULTS_DIR"

# 单项入口
MODE=dynamic STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/internvl3/train.sh
MODE=cinn STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/internvl3/train.sh
MODE=dynamic RESULTS_DIR=/path/to/new-infer bash tests/cinn/internvl3/infer.sh
MODE=cinn RESULTS_DIR=/path/to/new-infer bash tests/cinn/internvl3/infer.sh
```

默认 GPU_ID=0。STEPS 包含预热更新；推理默认总计 150 次，预热 50 次。
训练和推理均在 step 50–149 取耗时中位数，前后 GPU 同步，
排除下载、预处理、H2D、首步梯度诊断及首次编译。
训练包含 forward、loss、backward、AdamW；两端均释放梯度缓冲。
吞吐提升 = `(动态图耗时 / CINN 耗时 - 1) × 100%`，负值如实保留；batch=1 时训练 FPS = `1000 / step 耗时(ms)`。

## 验收与输出

`acceptance.json` 固定本地测试门槛，与 InternVL3.5 入口的门槛相同，不冒充官方通用标准；
本模型的实测值都在门槛之内：

- 相同初始权重、输入、模型代码、环境和编译策略；动态图不得出现 CINN 编译标记。
- 初始 logits（每 32 个位置采样、末位置、4 个监督位置）最大绝对差 ≤ 2e-3，全部位置 argmax 一致。
  实测 3.2e-4，logits 幅值约 24；同一模型 Paddle 与 transformers 原生实现的 FP32 logits 最大差为 1.8e-3。
- 首步采样梯度最大绝对差 ≤ 1e-3（实测 4.3e-5）；所有参数梯度存在且有限，
  视觉 / 文本 / projector 均须有非零梯度。
- 前 10 步 loss 最大绝对差 ≤ 1e-4（实测 1.3e-5）。全参数 AdamW 会逐步放大末位差异，
  因此前 20 步最大差（实测 2.8e-5）只记录、不设门槛。
- 长程对比要求两端至少 1000 步；末 100 步 loss MAE ≤ max(0.001, 动态图末段均值的 5%)。
  末 100 步平均 loss 和相对首 100 步的降幅只作统计，不设置绝对 loss 或下降比例门槛。
- 为兼容已有命令，保留 --convergence 参数及同名结果字段，含义为长程数值对齐和统计，不自动判定收敛。
- 这些检查只用于固定训练子集上的框架对比，不是完整模型能力或泛化验收。

输出包含逐步 `steps.jsonl`、初始 logits / 梯度样本、环境和哈希、`comparison.json`、
原始 loss 对比图 `loss_raw.png`，以及性能汇总 `status.json`。
本轮的逐步日志、对比结果和脚本使用说明也放在星河模型库 `Saijiehou/InternVL3-1B` 的 `scripts/` 目录。

## A100 单轮结果（2026-12-07）

上述环境，动态图与 CINN 各完成 1000 步训练和 150 次独立推理，冻结的数值检查通过。
下表取各自 step 50–149 的耗时中位数，来自使用最终脚本的一轮，不说明统计显著性。

| 推理动态图 ms | 推理 CINN ms | 推理吞吐提升 | 训练动态图 FPS | 训练 CINN FPS | 训练吞吐提升 |
|---:|---:|---:|---:|---:|---:|
| 91.962 | 86.848 | +5.89% | 3.389 | 3.538 | +4.40% |

训练耗时 295.074 → 282.636 ms/step。CINN 首步含编译和梯度诊断约 158 秒，推理首步含编译约 82 秒，
均不计入稳定耗时。训练显存峰值 16.30 / 16.39 GiB。

首步 loss 为 3.311424 / 3.311430；初始 logits 最大差 3.18e-4，全部位置 argmax 一致；
首步采样梯度最大差 4.30e-5；前 10 步 loss 最大差 1.28e-5，前 20 步 2.85e-5（不设门槛）。
末 100 步平均 loss 为 0.00008976 / 0.00011945，尾段 MAE=4.96e-5。

两条 loss 曲线在中段并不逐步重合：前 50 步最大差 3.1e-4，前 100 步 2.1e-2。
step 300–399 的平均 loss 为 0.002046 / 0.042139，CINN 一端在第 316–357 步之间有 8 步 loss 超过 0.1
（最大 1.12），动态图同一区间最大为 0.029；step 400–499 为 0.00048578 / 0.00090493。
第 400 步之后两端所有 step 的 loss 均低于 0.01。
同一天在脚本注释和资源地址定稿前还完整跑过两轮，两端的 1000 步 loss 与本轮各自逐位相同（稳定耗时相差 0.7% 以内），
所以这段差异是确定的、可复现的；没有另做实验定位它具体来自哪一步运算。

无 GPU 的入口回归检查：

```bash
"$PYTHON_BIN" -m unittest tests.cinn.internvl3.test_compare_results tests.cinn.internvl3.test_delivery
```

CINN 测试不加入默认 CI 收集；以上命令显式执行 CPU 检查。
自定义步数必须超过预热步数；比较脚本从 result.json 记录的实际 warmup 后选取最多 100 个有效计时步。
run_suite 固定使用 50 步预热；自定义 WARMUP 用独立 shell 入口运行。
缺少 matplotlib 时仍保存 comparison.json，安装后重跑比较命令生成 loss 图。
