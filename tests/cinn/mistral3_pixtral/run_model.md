# Mistral3 / Pixtral 图文 CINN 测试

模型与 CINN 脚本同属 [PR #4591](https://github.com/PaddlePaddle/PaddleFormers/pull/4591)。
本入口使用原宽度缩层模型，替换旧 tiny 入口；旧结果只作为历史记录，不与新配置混用。

## 固定配置

| 项目 | 本次设置 |
|---|---|
| 参考模型 | Mistral-Small-3.1-24B-Instruct-2503 |
| 文本 / 视觉层数 | 40 → 1 / 24 → 1 |
| 文本 hidden / FFN / vocab | 5120 / 32768 / 131072，均未缩减 |
| 文本 Query / KV heads / head_dim | 32 / 8 / 128 |
| 视觉 hidden / FFN / heads / patch | 1024 / 4096 / 16 / 14 |
| 参数量 / 初始权重 | 1,950,972,928 / FP32 约 7.27 GiB |
| 输入 | batch=1，128 tokens，实际图片 224×224；原处理器 longest_edge=1540 |
| 训练 | 全参数 AdamW，lr=2e-5，weight_decay=0.01；1000 steps |
| 数据 | ImageNet 固定 20 张训练图片，类别 ID＋EOS next-token 子集拟合 |
| 精度 | FP32、eager attention、TF32 关闭；无 AMP、无分布式 |
| CINN | 顶层显式参数 wrapper，`to_static(full_graph=False, backend="CINN")`，SOT 自动分图 |
| 推理 | 相同初始权重上的固定图文前向；不是 KV cache / decode / 自由生成 |

动态图不调用 `to_static`。CINN 不手选 decoder 层、不设算子黑名单、不冻结视觉塔；
配置对象的纯 Python `get` 访问使用实例级 `not_to_static`，不改变模型张量运算。
SOT 自动分图不等于所有算子进入一个静态大图。日志必须出现真实 CINN 编译标记。

当前入口默认关闭 `FLAGS_enable_fuse_parallel_matmul_pass`，其他 CINN 编译仍启用。
原因是该 pass 在每步合并文本 MLP 的 gate/up 权重时产生约 1.25 GiB 的 concat 输出，
额外的数据搬运可能抵消融合收益；保留公共 MLP 实现、参数布局和计算语义。
可设置 `CINN_FUSE_PARALLEL_MATMUL=on`（Python 参数 `--fuse-parallel-matmul on`）
复测框架默认策略。实际开关写入 `run.json`，比较时要求两端策略相同。
两端均保留处理器产出的 `image_sizes` 为 CPU 尺寸元数据，避免 GPU→CPU 往返；
图像、token、标签和输入哈希不变。不据此保证在所有硬件上加速。

权重是复现框架测试的随机初始权重，不是预训练权重，也不是训练后的最终权重。
训练、推理、动态图和 CINN 四种运行均加载同一份 `initial.pdparams`。
本入口不保存最终权重或优化器断点；不支持 RESUME，不覆盖已有结果。

## 环境

历史基线：单张 V100S 32GB，Python 3.10.20，Paddle 3.5.0.dev20260722
（commit `08de6be508389d5277b02e78fbc8742f1ed78160`，编译 CUDA 12.6，cuDNN 9.5.1），
Transformers 5.3.0、NumPy 1.26.4、Pillow 12.3.0、SciPy 1.15.3。
从当前 PaddleFormers checkout 导入模型，不使用另一份已安装源码。
实际依赖版本、CUDA/cuDNN、GPU、代码和资源哈希写入每次运行的 `run.json`。
显存峰值接近 30 GiB，应独占 32 GiB GPU；初始化权重与 CPU 加载还需要足够主机内存。

## 获取资源

[星河模型库](https://aistudio.baidu.com/modelsdetail/53385/space) 中使用
`cinn/mistral3_pixtral/depth_only_fp32_20261118/`，不要使用旧 `checkpoint/` tiny 权重。
仅需 `initial.pdparams`、`config.json` 和说明。仓库的 `asset_manifest.json`
固定字节数与 SHA256；下载及加载前均校验，不需要星河 token。

Tokenizer 与 processor 来自上游固定 revision
`68faf511d618ef198fef186659617cfd2eb8e33a`，由下载脚本获取并校验。
配置文件保留上游的 `torch_dtype` 元数据；测试显式使用 FP32，并检查所有参数 dtype。

图片遵守 [ImageNet 使用条款](https://www.image-net.org/download.php)，本仓库不再分发图片。
获得授权的源数据后，先在新目录重建固定 24 张子集（训练使用前 20 张，另 4 张不计入本次收敛指标）：

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install scipy matplotlib
export CINN_RESOURCE_DIR=/path/to/new-mistral3-resources
export CHECKPOINT_DIR=/path/to/mistral3-checkpoint

"$PYTHON_BIN" tests/cinn/mistral3_pixtral/prepare_data.py \
  --train-archive /path/to/imagenet100.zip \
  --val-archive /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --selection tests/cinn/mistral3_pixtral/image_selection.json \
  --asset-manifest tests/cinn/mistral3_pixtral/asset_manifest.json \
  --layout multimodal --output "$CINN_RESOURCE_DIR"

"$PYTHON_BIN" tests/cinn/mistral3_pixtral/download_resources.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/mistral3_pixtral/verify_assets.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
```

训练 ZIP 需要包含 selection 文件列出的 `imagenet100/<WNID>/<filename>`。
准备脚本按历史 RGB resize/center crop 重建 NPZ；不匹配时应检查数据和依赖，不修改参考哈希。
如代理导致下载缓慢，可在网络允许直连时给下载命令加 `--no-proxy`。

## 执行

```bash
# 两端各 150 步训练与独立推理（前 50 步预热）；各任务独立进程
export RESULTS_DIR=/path/to/new-smoke-results
bash tests/cinn/mistral3_pixtral/run_model.sh
bash tests/cinn/mistral3_pixtral/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/mistral3_pixtral/compare_results.py "$RESULTS_DIR"

# 一轮完整验收：两端各 1000 步训练，各 150 次独立推理
"$PYTHON_BIN" tests/cinn/mistral3_pixtral/run_suite.py --output /path/to/new-full-results

# 单项入口
MODE=dynamic STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/mistral3_pixtral/train.sh
MODE=cinn STEPS=1000 RESULTS_DIR=/path/to/new-run bash tests/cinn/mistral3_pixtral/train.sh
MODE=dynamic RESULTS_DIR=/path/to/new-infer bash tests/cinn/mistral3_pixtral/infer.sh
MODE=cinn RESULTS_DIR=/path/to/new-infer bash tests/cinn/mistral3_pixtral/infer.sh
```

默认 GPU_ID=0。STEPS 包含预热更新；推理默认总计 150 次，预热 50 次。
完整套件默认只跑一轮，训练和推理均在 step 50–149 取耗时中位数。
如需评估重复波动，可显式指定 `--repeats 3`；后两轮训练各 150 步，最终对各轮中位数取均值。
前后 GPU 同步，排除下载、预处理、H2D、首步梯度诊断及首次编译。
训练包含 forward、loss、backward、AdamW；两端均释放梯度缓冲以控制显存。

吞吐提升 = `(动态图耗时 / CINN 耗时 - 1) × 100%`，负值如实保留。
batch=1 时训练 FPS = `1000 / step 耗时(ms)`，并非 tokens/s。

## 验收与输出

`acceptance.json` 固定本地测试门槛，不冒充官方通用标准：

- 相同初始权重、输入、模型代码、环境和编译策略；动态图不得出现 CINN 编译标记。
- 初始采样 logits、前 20 步 loss、首步采样梯度的最大绝对差分别不超过 1e-4；
  所有参数梯度检查存在、有限，视觉/文本/projector 均须有非零梯度。
- 长程对比要求两端至少 1000 步，末 100 步平均 loss 和相对首 100 步的降幅只作统计；
  末 100 步 loss MAE ≤ max(0.001, 动态图末段均值的 5%)。
- 不设置绝对 loss 或下降比例门槛。是否收敛需结合完整曲线及任务表现，数值对齐不等于收敛。
- 为兼容已有命令，保留 --convergence 参数及同名结果字段，含义为长程数值对齐和统计，不自动判定收敛。
- 这些检查只用于固定训练子集上的框架对比，不是完整模型能力或泛化验收。

输出包含逐步 `steps.jsonl`、初始 logits/梯度样本、环境和哈希、`comparison.json`、
原始 loss 对比图 `loss_raw.png`，以及性能汇总 `status.json`。
短测通过不代表长程收敛；历史分层编译数据不作为本入口的新验收结果。

## A100 单轮复核（2026-12-04）

代码 `42f384e`，单张 A100-PCIE-40GB，沿用原 checkpoint、FP32 和训练超参；
上述默认策略（parallel-matmul fusion 关闭、CPU image_sizes）下完成两端各
1000 步训练和 150 次独立推理，冻结的数值检查通过。

| 推理动态图 ms | 推理 CINN ms | 推理吞吐提升 | 训练动态图 FPS | 训练 CINN FPS | 训练吞吐提升 |
|---:|---:|---:|---:|---:|---:|
| 24.7671 | 23.8167 | +3.99% | 9.0174 | 9.1227 | +1.17% |

训练耗时 110.8969 → 109.6171 ms/step；仍取 step 50–149 中位数，单轮不说明统计显著性。
末 100 步平均 loss 为 0.00075645 / 0.00075660，尾段 MAE=8.42e-6；
step 400–499 均值为 0.24818589 / 0.24818504。
采样 logits / 首步梯度最大差为 1.25e-5 / 1.34e-7，前 20 步 loss 最大差为 1.91e-5。
CINN 训练首步含编译/梯度诊断约 107 秒，推理首步含编译约 51 秒，均不计入稳定耗时。
新旧结果各自使用配对的同版本代码，不混用不同策略的数据。

## 历史单轮参考结果（2026-12-02）

以下历史数据使用 parallel-matmul fusion 开启、GPU image_sizes 的旧入口；
不代表当前默认策略的性能，修改编译策略后须在同一环境重新配对测量。

上述 V100S 环境，动态图与 CINN 各完成 1000 步训练和 150 次独立推理。
下表均取各自 step 50–149 的耗时中位数，非多轮平均；不据此宣称统计显著性。

| 推理动态图 ms | 推理 CINN ms | 推理吞吐提升 | 训练动态图 FPS | 训练 CINN FPS | 训练吞吐提升 |
|---:|---:|---:|---:|---:|---:|
| 28.453 | 31.471 | -9.59% | 7.240 | 7.107 | -1.84% |

训练耗时 138.127 → 140.714 ms/step；本轮没有测得加速，负值保留。
两端末 100 步平均 loss 为 0.000748570 / 0.000755057，step 400–499 均值为
0.247933334 / 0.248376297（日志 step 从 0 开始）。
初始采样 logits 最大差 1.34e-5，首步采样梯度最大差 1.64e-7，
前 20 步 loss 最大差 3.72e-5，满足上述本地验收门槛。

![原始 loss 曲线对比](reference/loss_raw.png)

无 GPU 的入口回归检查：

```bash
"$PYTHON_BIN" -m pytest tests/cinn/mistral3_pixtral/test_compare_results.py tests/cinn/mistral3_pixtral/test_delivery.py -q
```

按维护者要求，CINN 测试暂不加入默认 CI 收集；以上命令显式执行 CPU 检查。
自定义步数必须超过预热步数；比较脚本从 result.json 记录的实际 warmup 后选取最多 100 个有效计时步。
不足 100 步时使用实际有效步数，训练首步梯度诊断不计时；JSON 记录两端所用步号，并要求窗口一致。
run_suite 固定使用 50 步预热；自定义 WARMUP 用独立 shell 入口运行。
缺少 matplotlib 时仍保存 comparison.json，安装后重跑比较命令生成 loss 图。
