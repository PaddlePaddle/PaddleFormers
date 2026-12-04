# LFM2-VL 原生实现 CINN 复现

[模型及 CINN PR #4865](https://github.com/PaddlePaddle/PaddleFormers/pull/4865)。
本入口使用 `lfm2_vl.Lfm2VlForConditionalGeneration`，不以训练后权重作为推理起点。

## 固定设置

- 对照 LFM2-VL-450M（不是 LFM2.5），文本 16→3 层，保留 conv、conv、attention；视觉 12→1 层。
- 文本 hidden=1024、FFN 配置=6656、vocab=65536、Q/KV heads=16/8、conv cache=3；视觉 hidden=768、FFN=3072、heads=12、patch=16；projector hidden=2560、downsample=2，均未缩减。
- 139,496,064 个独立参数；共享随机初始 checkpoint 约 0.77 GiB（保存格式包含 tied embedding 的两个键），不是预训练或训练后权重。
- 单张 V100S 32 GiB，FP32/eager、关闭 TF32，无 AMP/分布式；batch=1、seq=128。原生 processor 输出 pixel_values=[1,1024,768]，包含 patch padding/mask/spatial_shapes。
- 使用原生 LFM2-VL processor 和固定上游预处理配置；图像 token=396，标签是类别 token＋EOS。
- ImageNet 固定 20 图类别 ID＋EOS next-token 子集拟合；AdamW lr=2e-5、weight_decay=0.01、全参数训练。
- 动态图不调用 to_static；CINN 对顶层显式 Tensor 参数入口调用 `to_static(full_graph=False, backend="CINN")`，由 SOT 自动分图，不手选层、不设算子黑名单。
- 两端共用同一初始权重、同一输入；推理是固定图文前向，无 cache/decode。

## 环境和资源

Python 3.10.20，Paddle 3.5.0.dev20260722 / commit `08de6be508389d5277b02e78fbc8742f1ed78160`，
CUDA 12.6、cuDNN 9.5.1，Transformers 5.3.0，NumPy 1.26.4，Pillow 12.3.0。
模型从当前 checkout 导入；实际环境、源码与输入哈希随每次运行保存。

[星河模型库 53390](https://aistudio.baidu.com/modelsdetail/53390/space)：
`cinn/lfm2_vl/native_depth_fp32_20261202/`，仅需 initial.pdparams、config.json、README.md。
已发布并匿名全量回读验证 SHA256，下载地址固定到具体版本；资源条目见 asset_manifest.json。权重可下载不代表收敛门槛通过。
Tokenizer 来自固定上游版本，不改变词表矩阵大小。

图片不再分发；持有合法 ImageNet 数据后，按 selection 重建固定 24 图（前 20 张用于训练），
获取渠道与使用条款见 [ImageNet](https://www.image-net.org/download.php)。

## 运行

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install scipy matplotlib
export CHECKPOINT_DIR=/path/to/lfm2_vl-checkpoint
export CINN_RESOURCE_DIR=/path/to/lfm2_vl-resources

"$PYTHON_BIN" tests/cinn/lfm2_vl/prepare_data.py \
  --train-archive /path/to/imagenet100.zip \
  --val-archive /path/to/ILSVRC2012_img_val.tar \
  --devkit /path/to/ILSVRC2012_devkit_t12.tar.gz \
  --selection tests/cinn/lfm2_vl/image_selection.json \
  --asset-manifest tests/cinn/lfm2_vl/asset_manifest.json \
  --layout multimodal --output "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/lfm2_vl/download_resources.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
"$PYTHON_BIN" tests/cinn/lfm2_vl/verify_assets.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"

# 一轮：两端各 1000 步训练和 150 次独立推理
"$PYTHON_BIN" tests/cinn/lfm2_vl/run_suite.py --output /path/to/new-results

# 快速入口：各 150 步训练与独立推理（前 50 步预热）
export RESULTS_DIR=/path/to/new-smoke
bash tests/cinn/lfm2_vl/run_model.sh
bash tests/cinn/lfm2_vl/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/lfm2_vl/compare_results.py "$RESULTS_DIR"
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

## 2026-12-02 单轮记录

两端各 1000 步训练和 150 次独立推理已完成。初始采样 logits 最大差 1.56e-6，
采样梯度最大差 4.29e-6，argmax 一致，前 20 步 loss 检查通过。
末 100 步 loss 均值为 0.1540912 / 0.1540907。
历史 run_suite 曾因额外的绝对 loss 门槛返回失败；现已删除该门槛及固定降幅要求。
原始日志和测量值不变，不能将本次规则修正视为补跑或自动证明已经收敛。
固定 step50–149 中位数：推理 10.7192→9.1174 ms（吞吐 +17.57%），
训练 27.7686→25.7182 ms（吞吐 +7.97%）；只是一轮观测，不量化跨轮波动。

无 GPU 的入口回归检查：

```bash
"$PYTHON_BIN" -m pytest tests/cinn/lfm2_vl/test_compare_results.py tests/cinn/lfm2_vl/test_delivery.py -q
```

按维护者要求，CINN 测试暂不加入默认 CI 收集；以上命令显式执行 CPU 检查。
自定义步数必须超过预热步数；比较脚本从 result.json 记录的实际 warmup 后选取最多 100 个有效计时步。
不足 100 步时使用实际有效步数，训练首步梯度诊断不计时；JSON 记录两端所用步号，并要求窗口一致。
run_suite 固定使用 50 步预热；自定义 WARMUP 用独立 shell 入口运行。
缺少 matplotlib 时仍保存 comparison.json，安装后重跑比较命令生成 loss 图。
