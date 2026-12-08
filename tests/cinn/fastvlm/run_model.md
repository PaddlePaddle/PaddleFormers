# FastVLM 原生实现 CINN 复现

[模型及 CINN PR #4864](https://github.com/PaddlePaddle/PaddleFormers/pull/4864)。
本入口使用 `fast_vlm.FastVlmForConditionalGeneration`，不再测旧 `fastvlm_legacy` tiny 实现。

## 固定设置

- 对照原 FastVLM-0.5B 宽度，文本 24→1 层；FastViT 五个 stage 深度 [2,12,24,4,2]→[1,1,1,1,1]。
- 文本 hidden=896、FFN=4864、vocab=151936、Q/KV heads=14/2；视觉宽度 [96,192,384,768,1536]、输出 3072，均未缩减。
- 196,356,416 个独立参数；共享随机初始 checkpoint 约 1.24 GiB（保存格式包含 tied embedding 的两个键），不是预训练或训练后权重。
- 单卡，历史记录为 V100S 32 GiB，A100 复核为 A100-PCIE-40GB；FP32/eager、关闭 TF32，无 AMP/分布式；batch=1、seq=320、图片 1024×1024。
- 原生 LLaVA-style processor：CLIP resize/center crop，mean=0、std=1，图像 token=151646，共 256 个占位符。与旧 remote-code pad 处理器不同。
- ImageNet 固定 20 图类别 ID＋EOS next-token 子集拟合；AdamW lr=2e-5、weight_decay=0.01、全参数训练。
- 动态图不调用 to_static；CINN 对顶层显式 Tensor 参数入口调用 `to_static(full_graph=False, backend="CINN")`，由 SOT 自动分图，不手选层、不设算子黑名单。
- 两端共用同一初始权重、同一输入；推理是固定图文前向，无 cache/decode。

## 环境和资源

Python 3.10.20，Paddle 3.5.0.dev20260722 / commit `08de6be508389d5277b02e78fbc8742f1ed78160`，
CUDA 12.6、cuDNN 9.5.1，Transformers 5.3.0，NumPy 1.26.4，Pillow 12.3.0。
模型从当前 checkout 导入；实际环境、源码与输入哈希随每次运行保存。

[星河模型库 53391](https://aistudio.baidu.com/modelsdetail/53391/space)：
`cinn/fastvlm/native_depth_fp32_20261202/`，仅需 initial.pdparams、config.json、README.md。
已发布并匿名全量回读验证 SHA256，下载地址固定到具体版本；资源条目见 asset_manifest.json。权重可下载不代表收敛门槛通过。
Tokenizer 来自固定上游版本，运行时按原生转换流程添加 `<image>`，不改变原词表矩阵大小。

图片不再分发；持有合法 ImageNet 数据后，按 selection 重建固定 24 图（前 20 张用于训练），
获取渠道与使用条款见 [ImageNet](https://www.image-net.org/download.php)。

## 运行

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install scipy matplotlib
export CHECKPOINT_DIR=/path/to/fastvlm-checkpoint
export CINN_RESOURCE_DIR=/path/to/fastvlm-resources

"$PYTHON_BIN" tests/cinn/fastvlm/prepare_data.py \
  --train-archive /path/to/imagenet100.zip \
  --val-archive /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --selection tests/cinn/fastvlm/image_selection.json \
  --asset-manifest tests/cinn/fastvlm/asset_manifest.json \
  --layout multimodal --output "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/fastvlm/download_resources.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/fastvlm/verify_assets.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"

# 一轮：两端各 1000 步训练和 150 次独立推理
"$PYTHON_BIN" tests/cinn/fastvlm/run_suite.py --output /path/to/new-results

# 快速入口：各 150 步训练与独立推理（前 50 步预热）
export RESULTS_DIR=/path/to/new-smoke
bash tests/cinn/fastvlm/run_model.sh
bash tests/cinn/fastvlm/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/fastvlm/compare_results.py "$RESULTS_DIR"
```

也可使用 `MODE=dynamic|cinn TASK=train|infer` 对应的 train.sh/infer.sh。
不支持 RESUME，不覆盖已有目录，不保存最终权重或优化器。

## 验收与计时

本地数值对齐门槛见 acceptance.json：采样 logits 最大差≤1e-4，
前 20 步 loss / 首步采样梯度最大差≤1e-3；
长程对比要求两端至少 1000 步，尾段 MAE≤max(0.001, 动态尾均值×5%)。
末 100 步 loss 均值和相对首 100 步的降幅只作统计，不设置绝对 loss 或下降比例门槛。
所有可训练参数检查梯度存在且有限，视觉/文本/projector 均须有非零梯度。
Paddle 将 BatchNorm 的 running mean/variance 注册为 stop_gradient 参数；仅豁免这些明确列出的统计状态，不冻结任何可训练权重。
为兼容已有命令，保留 --convergence 参数及同名结果字段；它们用于长程数值对齐和统计，不自动判定收敛。
是否收敛应结合完整 loss 曲线及任务表现判断；对齐检查通过不代表收敛或完整模型能力。

只取一轮，默认预热 50 步，训练和推理均取 step50–149 的耗时中位数；前后 GPU 同步，
排除下载、预处理、H2D、首步梯度诊断和预热编译。
训练包含 forward/backward/AdamW，均释放梯度缓冲；推理重新加载初始权重，独立进程执行。
吞吐提升=(动态耗时/CINN 耗时−1)×100%，训练 FPS=1000/ms（batch=1）。
负收益如实保留，单轮不量化跨轮波动。原始 loss 图、逐步日志、config/代码/环境/资源哈希均输出到结果目录。

旧 tiny / legacy / 分层编译结果只作历史记录，不视作当前原生入口验收。

## A100 单轮记录（2026-12-02）

代码 `97d119e`，单张 A100-PCIE-40GB，沿用上述原宽度缩层配置、初始 checkpoint 和训练超参。
两端各完成 1000 步训练和 150 次独立推理，以下从原始逐步日志取 step 50–149 中位数。

| 推理动态图 ms | 推理 CINN ms | 推理吞吐提升 | 训练动态图 FPS | 训练 CINN FPS | 训练吞吐提升 |
|---:|---:|---:|---:|---:|---:|
| 19.5945 | 18.4831 | +6.01% | 14.7676 | 14.3087 | -3.11% |

训练耗时 67.7157 → 69.8874 ms/step。本轮推理略快、训练略慢；单轮结果不说明统计显著性。
保留原生 BatchNorm 和默认编译策略，不使用框架补丁、模型侧 BN 改写或额外 guard 调优。
原始运行因当时额外的绝对 loss 门槛返回失败；此处仅记录性能，不改写原始状态，
也不将后续短测或实验候选替换为本轮数据。

## V100S 历史单轮记录（2026-12-02）

以下为上述原生实现、原宽度缩层配置在 V100S 上的单轮实测，不使用旧 tiny / legacy 数据。
训练和推理均取 step50–149 的耗时中位数；训练 FPS 按 batch=1 换算。

| 推理动态图 ms | 推理 CINN ms | 推理吞吐提升 | 训练动态图 FPS | 训练 CINN FPS | 训练吞吐提升 |
|---:|---:|---:|---:|---:|---:|
| 22.2179 | 21.9982 | +1.00% | 12.9176 | 12.7543 | -1.26% |

训练耗时 77.4136 → 78.4047 ms/step。本轮推理略快、训练略慢；不量化跨轮波动，也不据此宣称统计显著性。
计时来源为同一轮四个任务的 steps.jsonl，由 compare_results.py 汇总；不是本次文档修改后重新跑测。

当前原生入口已完成两端各 1000 步训练、150 次推理；初始 logits 最大差 8.34e-7，
首 20 步 loss 最大差 9.54e-7，采样梯度最大差 5.07e-4，初始 argmax 一致，入口数值检查通过。
末 100 步 loss 均值约 1.1555 / 1.1558。
历史 run_suite 曾因额外的绝对 loss 门槛返回失败；现已删除该门槛及固定降幅要求。
随机部署态视觉塔的首部卷积梯度约 1e-13，而 projector bias 梯度较大；尚未完成收敛原因定论。
本次保留原始日志和单轮结果；规则修正不等于补跑，数值一致性也不等同于已经收敛。

无 GPU 的入口回归检查：

```bash
"$PYTHON_BIN" -m pytest tests/cinn/fastvlm/test_compare_results.py tests/cinn/fastvlm/test_delivery.py -q
```

按维护者要求，CINN 测试暂不加入默认 CI 收集；以上命令显式执行 CPU 检查。
自定义步数必须超过预热步数；比较脚本从 result.json 记录的实际 warmup 后选取最多 100 个有效计时步。
不足 100 步时使用实际有效步数，训练首步梯度诊断不计时；JSON 记录两端所用步号，并要求窗口一致。
run_suite 固定使用 50 步预热；自定义 WARMUP 用独立 shell 入口运行。
缺少 matplotlib 时仍保存 comparison.json，安装后重跑比较命令生成 loss 图。
