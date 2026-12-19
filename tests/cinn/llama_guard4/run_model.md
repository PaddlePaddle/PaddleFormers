# Llama Guard4 图文：原宽度缩层动态图/CINN 复现

## 模型与测试范围

本页只记录最终原宽度缩层交付，与 [PR #5033](https://github.com/PaddlePaddle/PaddleFormers/pull/5033) 一致，不展示早期缩宽度实验结果。

- 文本 2 层、视觉 2 层；文本 hidden=5120，视觉 hidden=1408，词表 202048，图像 336×336。
- 参数量 2,556,564,992，FP32，batch=1，关闭 AMP/TF32，单卡。
- 固定 20 张训练/4 张留出图片及图像类别文本；RGB resize 到 336×336 后归一化，实际图文序列长度 207。
- 训练冻结大文本 embedding 与 LM head，保留文本、视觉 block 的参数更新。仅图文，不包含音频，也不评价安全分类质量。
- 两端使用相同初始权重、样本顺序和 AdamW lr=2e-5，各训练 500 步。结果用于框架对比，不代表完整预训练模型质量或生产性能。

## 环境与源码

交付实验：Python 3.10.12，Paddle 3.2.0，commit `e22e2f9af7eeced7e3c9582ddb69a617887d3eb9`；
驱动 580.126.20，编译 CUDA 12.9、编译 cuDNN 9.13、运行 cuDNN 9.9。
实验使用 GPU0，记录时该卡存在约 35 GiB 外部显存占用，结果不视为独占卡基准。

实验以 PaddleFormers `9bdac96731f8678cfb4ffa21247ad9caa4dbe874` 为基线，使用交付 runner。
本 PR 基于 develop `eb5f15b56af09eba79f8901137dbe9d77d00d977` 整理；模型从当前 checkout 导入。
按仓库 requirements 准备依赖，使用包含本 PR 的 checkout，并从仓库根目录运行以下命令。

## 下载与校验

AI Studio 仓库：`sainalu/llama_guard4_originalwidth_fp32_2text_2v`。
[上传 manifest](https://git.aistudio.baidu.com/api/v1/repos/sainalu/llama_guard4_originalwidth_fp32_2text_2v/media/upload_manifest.json) 记录文件大小与 SHA256。

`CHECKPOINT_DIR` 包含 `initial.pdparams` 和 `inference.pdparams`，分别供共同训练起点和独立推理使用。
两文件均为 10226267175 字节，SHA256 均为 `fa96352ecf4a695e3025f81253fe70550fe7164a9cba751d3df6c183360aa10b`。
资源包包含匹配配置、tokenizer、测试数据和来源说明；请遵守数据集及上游模型许可证，不以本仓库重新授权外部资产。
使用新的空目录解压，避免与其他实验资产混用。

先设置 Python：

```bash
export PYTHON_BIN=/path/to/python
```

```bash
export CINN_RESOURCE_DIR=/path/to/llama-guard4-original-width-resources
mkdir "$CINN_RESOURCE_DIR"
curl -fL 'https://git.aistudio.baidu.com/api/v1/repos/sainalu/llama_guard4_originalwidth_fp32_2text_2v/media/resources.tar.gz' \
  -o "$CINN_RESOURCE_DIR/resources.tar.gz"
printf '3351cef9e1500ff23b63321862fa1028b045b219ad4b8a77588113938905cc0b  %s\n' "$CINN_RESOURCE_DIR/resources.tar.gz" | sha256sum -c -
tar -xzf "$CINN_RESOURCE_DIR/resources.tar.gz" -C "$CINN_RESOURCE_DIR"

export CHECKPOINT_DIR=/path/to/llama-guard4-original-width-checkpoint
mkdir "$CHECKPOINT_DIR"
curl -fL 'https://git.aistudio.baidu.com/api/v1/repos/sainalu/llama_guard4_originalwidth_fp32_2text_2v/media/initial.pdparams' \
  -o "$CHECKPOINT_DIR/initial.pdparams"
curl -fL 'https://git.aistudio.baidu.com/api/v1/repos/sainalu/llama_guard4_originalwidth_fp32_2text_2v/media/inference.pdparams' \
  -o "$CHECKPOINT_DIR/inference.pdparams"
"$PYTHON_BIN" tests/cinn/llama_guard4/verify_assets.py "$CHECKPOINT_DIR" --resource-dir "$CINN_RESOURCE_DIR"
```

初始加载和续跑均严格检查 key、shape 和加载返回值；缺失或不匹配直接报错，不回退到随机初始化。
校验和运行入口默认使用 `asset_manifest_original_width.json` 与 `$CINN_RESOURCE_DIR/assets` 配置，不再选择历史 tiny 清单或配置。
SHA256 按块读取，避免校验大权重时将整个文件载入内存。

## 运行

运行入口默认复现交付设置：训练 500 步，冻结 embedding 与 LM head、不冻结 MoE FFN；推理预热 2 次、计时 20 次。
请在新的 shell 中运行，避免旧的 `ASSET_MANIFEST`、`MODEL_CONFIG`、冻结或步数环境变量覆盖这些默认值。
Shell 将资源根目录通过 --resource-dir 显式传给校验脚本和 runner，配置、tokenizer 与数据使用同一套资源。
自定义 MODEL_CONFIG 必须匹配资源包中的配置及 manifest 校验值；不允许混用其他模型配置。

```bash
export RESULTS_DIR=/path/to/new-llama_guard4-results
bash tests/cinn/llama_guard4/run_model.sh
bash tests/cinn/llama_guard4/run_model_cinn.sh
```

入口分别启动独立训练和推理进程，训练计算、AdamW、状态保存/恢复均委托 `tests/cinn/llama_runner.py`。
`GPU_ID` 默认 0；拒绝覆盖已有结果。CINN 日志须包含 `Compiling subgraph with CINN backend`。
如需续跑，使用本入口生成且来源可信的 `training_state.pdstate`；保持初始权重、配置及冻结设置不变。

## 最终交付结果

| 项目 | 动态图 | CINN | 吞吐提升 |
|---|---:|---:|---:|
| 训练稳态 ms/step | 118.8591 | 117.0753 | 1.52% |
| 独立推理 ms | 45.8292 | 45.3094 | 1.15% |

- 训练：排除前 10 步，取其后 490 步中位数；首次 CINN 调用 159.26 秒包含 trace/编译/首次执行，不计入稳态。
- 推理：固定输入的完整 logits 前向，不是自回归生成；重新加载共同 checkpoint，预热 2 次，计时 20 次，每次计时前后同步 GPU，不含预处理/H2D。
- 吞吐提升 = `(dynamic_ms / cinn_ms - 1) × 100%`，不是延迟下降比例。
- 最后 50 步（日志 step450–499）平均绝对 loss 差 `6.77108765e-7`，小于明确容差 `0.001`。
- 推理 logits 最大绝对差 `1.83105469e-4`。

以上来自交付包既有实验，本轮文档整理没有重新执行 GPU 性能或训练测试。只保留原宽度缩层结果，不将旧 tiny 收益混入本表。

## 产物与入口检查

- `<mode>-train/loss.jsonl`、`validation.jsonl`：逐步训练及留出集记录。
- `<mode>-infer/inference.json`、`logits.npy`：逐次推理耗时与数值输出。
- `run.json`、`inputs.npz`、完整日志：参数/源码/环境与实际输入记录。
- 训练状态和最终权重用于本地续跑，不作为新初始权重提交。

显式回归入口（不加入默认 CI 收集）：

```bash
"$PYTHON_BIN" -m pytest -o addopts='' -q tests/cinn/test_llama_entrypoints.py
"$PYTHON_BIN" -m pytest -o addopts='' -q \
  tests/cinn/test_checkpoint_utils.py tests/cinn/test_llama_runner.py
```
