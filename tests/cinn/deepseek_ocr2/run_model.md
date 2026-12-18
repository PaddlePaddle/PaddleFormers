# DeepSeek-OCR-2 原生实现 CINN 复现

[模型及 CINN PR #4866](https://github.com/PaddlePaddle/PaddleFormers/pull/4866)。
本入口使用 `DeepseekOcr2ForConditionalGeneration` 原生实现，不再使用 legacy remote-code tiny 模型。

## 固定设置

- 对照 DeepSeek-OCR-2，文本 12→2 层（dense＋MoE）；SAM 12→1 层、视觉 Qwen2 24→1 层。保留首层 SAM window attention。
- 文本 hidden=1280、dense FFN=6848、vocab=129280、heads=10；MoE 64 routed＋2 shared experts、top-6、expert FFN=896，不缩专家数。
- SAM hidden=768、heads=12、output=256，downsample=[512,896]；视觉 Qwen2 hidden=896、FFN=4864、Q/KV heads=14/2，均与原生转换配置一致。
- 630,875,520 个参数；共享随机初始 checkpoint 约 2.35 GiB，不是预训练或训练后权重。
- 单张 V100S 32 GiB，FP32/eager、关闭 TF32，无 AMP/分布式；batch=1、seq=320、1024×1024 全局图，不生成 local crop。
- 图像 token=128815，共 257 个图像位置（256 visual＋separator）。原生 SAM、视觉 Qwen2、projector、文本均参与训练；本输入未使用的 query_768_resolution.weight 单独列为预期无梯度，不冻结视觉塔。
- ImageNet 固定 20 图类别 ID＋EOS next-token 子集拟合；AdamW lr=2e-5、weight_decay=0.01、全参数训练。
- 动态图不调用 to_static；CINN 对顶层显式 Tensor 参数入口调用 `to_static(full_graph=False, backend="CINN")`，由 SOT 自动分图，不手选层、不设算子黑名单。
- 两端共用同一初始权重、同一输入；推理是固定图文前向，无 cache/decode。

## 环境和资源

Python 3.10.20，Paddle 3.5.0.dev20260722 / commit `08de6be508389d5277b02e78fbc8742f1ed78160`，
CUDA 12.6、cuDNN 9.5.1，Transformers 5.3.0，NumPy 1.26.4，Pillow 12.3.0。
模型从当前 checkout 导入；实际环境、源码与输入哈希随每次运行保存。

[星河模型库 53389](https://aistudio.baidu.com/modelsdetail/53389/space)：
`cinn/deepseek_ocr2/native_depth_fp32_20261202/`，仅需 initial.pdparams、config.json、README.md。
已发布并匿名全量回读验证 SHA256，下载地址固定到具体版本；资源条目见 asset_manifest.json。权重可下载不代表验收门槛通过。
Tokenizer 来自固定上游版本，不改变词表矩阵大小。

图片不再分发；持有合法 ImageNet 数据后，按 selection 重建固定 24 图（前 20 张用于训练），
获取渠道与使用条款见 [ImageNet](https://www.image-net.org/download.php)。

## 运行

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install scipy matplotlib
export CHECKPOINT_DIR=/path/to/deepseek_ocr2-checkpoint
export CINN_RESOURCE_DIR=/path/to/deepseek_ocr2-resources

"$PYTHON_BIN" tests/cinn/deepseek_ocr2/prepare_data.py \
  --train-archive /path/to/imagenet100.zip \
  --val-archive /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --selection tests/cinn/deepseek_ocr2/image_selection.json \
  --asset-manifest tests/cinn/deepseek_ocr2/asset_manifest.json \
  --layout multimodal --output "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/deepseek_ocr2/download_resources.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/deepseek_ocr2/verify_assets.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"

# 一轮：两端各 1000 步训练和 150 次独立推理
"$PYTHON_BIN" tests/cinn/deepseek_ocr2/run_suite.py --output /path/to/new-results

# 快速入口：各 150 步训练与独立推理（前 50 步预热）
export RESULTS_DIR=/path/to/new-smoke
bash tests/cinn/deepseek_ocr2/run_model.sh
bash tests/cinn/deepseek_ocr2/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/deepseek_ocr2/compare_results.py "$RESULTS_DIR"
```

也可使用 `MODE=dynamic|cinn TASK=train|infer` 对应的 train.sh/infer.sh。
不支持 RESUME，不覆盖已有目录，不保存最终权重或优化器。

## 验收与计时

本地数值对齐门槛见 acceptance.json：采样 logits 最大差≤1e-4，
前 20 步 loss / 首步采样梯度最大差≤1e-3；
长程对比要求两端至少 1000 步，尾段 MAE≤max(0.001, 动态尾均值×5%)。
末 100 步 loss 均值和相对首 100 步的降幅只作统计，不设置绝对 loss 或下降比例门槛。
每个参数检查梯度存在且有限，视觉/文本/projector 均须有非零梯度。
为兼容已有命令，保留 --convergence 参数及同名结果字段；它们用于长程数值对齐和统计，不自动判定收敛。
是否收敛应结合完整 loss 曲线及任务表现判断；对齐检查通过不代表收敛或完整模型能力。

只取一轮，默认预热 50 步，训练和推理均取 step50–149 的耗时中位数；前后 GPU 同步，
排除下载、预处理、H2D、首步梯度诊断和预热编译。
训练包含 forward/backward/AdamW，均释放梯度缓冲；推理重新加载初始权重，独立进程执行。
吞吐提升=(动态耗时/CINN 耗时−1)×100%，训练 FPS=1000/ms（batch=1）。
负收益如实保留，单轮不量化跨轮波动。原始 loss 图、逐步日志、config/代码/环境/资源哈希均输出到结果目录。

旧 tiny / legacy / 分层编译结果只作历史记录，不视作当前原生入口验收。

## 原生视觉编码器的 SOT 回归

本地 Paddle 构建中，视觉 Qwen2 子类的 super().forward 在 SOT 恢复执行时会错误绑定子类签名，报 num_patches 缺失。
显式调用 Qwen2Model.forward 保留相同父类计算，不改变 mask、参数、权重或编译边界。
最小动态图参考逐元素相同，CINN 训练模式的前向/全参数梯度回归通过；FastVLM、LFM2 的对应模块没有相同 super-forward 调用。

```bash
RUN_CINN_TESTS=1 OMP_NUM_THREADS=1 "$PYTHON_BIN" -m pytest -o addopts='' -q \
  tests/transformers/deepseek_ocr2/test_native_cinn.py
```

## 专家分发与 2026-12-04 A100 复核

专家分发改为一次稳定排序和计数，避免对每个专家分别执行 nonzero 并同步结果。
保留 top-k 路由、专家内 token 顺序、全部专家和参数布局；动态图与 CINN 使用同一实现。
空专家、零路由权重、输入/权重梯度以及 CINN 下变化路由的回归见
`tests/transformers/deepseek_ocr2/test_expert_routing.py`（CINN 用例设置 `RUN_CINN_TESTS=1`）。

代码 `d6f0d48`，单张 A100-PCIE-40GB，沿用上述 FP32 checkpoint、输入和超参，
一轮两端各 1000 步训练、150 次独立推理通过冻结的数值对齐检查。

| 项目 | 动态图 ms | CINN ms | 吞吐提升 |
|---|---:|---:|---:|
| 推理 | 31.1945 | 25.1431 | +24.07% |
| 训练 | 134.8039 | 135.2465 | -0.33% |

仍取 step 50–149 中位数，训练接近持平，不把单轮微小差异解释为确定加速。
末 100 步平均 loss 为 0.00019306 / 0.00020175，尾段 MAE=2.17e-5；
step 400–499 均值为 0.03964693 / 0.04042711。只说明固定子集拟合和对齐。
CINN 训练首步含编译与梯度诊断约 352 秒，不计入稳定耗时，但属于实际冷启动成本。
此前的不同代码/硬件结果仅供历史追溯，不与本轮拼成动态/CINN 对照。

## 历史 2026-12-02 单轮结果

修复后两端各 1000 步训练、150 次独立推理完成，数值对齐检查通过。
末 100 步 loss 为 0.00018982 / 0.00019606，尾段 MAE=1.83e-5；只说明固定子集拟合。
step50–149 中位数：推理 39.5052→40.4167 ms（吞吐 -2.26%），
训练 173.1434→175.3498 ms（5.7756→5.7029 FPS，吞吐 -1.26%）。
单轮未量化跨轮波动，不因收益为负而改计时窗口或更换初始权重。

无 GPU 的入口回归检查：

```bash
"$PYTHON_BIN" -m pytest tests/cinn/deepseek_ocr2/test_compare_results.py tests/cinn/deepseek_ocr2/test_delivery.py -q
```

按维护者要求，CINN 测试暂不加入默认 CI 收集；以上命令显式执行 CPU 检查。
自定义步数必须超过预热步数；比较脚本从 result.json 记录的实际 warmup 后选取最多 100 个有效计时步。
不足 100 步时使用实际有效步数，训练首步梯度诊断不计时；JSON 记录两端所用步号，并要求窗口一致。
run_suite 固定使用 50 步预热；自定义 WARMUP 用独立 shell 入口运行。
缺少 matplotlib 时仍保存 comparison.json，安装后重跑比较命令生成 loss 图。
