# Mistral 动态图 / CINN 训练与推理

本目录提供动态图和 CINN 的配对训练、推理入口，保存逐 step loss、推理输出及数值对照结果。两个后端使用同一份配置、初始 checkpoint 和输入。

## 运行

在 PaddleFormers 仓库根目录，使用支持 CUDA/CINN 的 Paddle 及仓库依赖、NumPy。
两个后端使用独立进程，并加载同一份落盘初始 checkpoint 和输入：

```bash
export PYTHON_BIN=/path/to/python
export GPU_ID=0
export RESULTS_DIR=/path/to/new-mistral-results
# 下载模型空间的checkpoints/initial目录后可设置；未设置时按seed=23创建初始权重。
export CHECKPOINT_DIR=/path/to/downloaded/checkpoints/initial
bash tests/cinn/mistral/run_model.sh
bash tests/cinn/mistral/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/mistral/run.py --output "$RESULTS_DIR" --compare-only
```

入口参照 PR #4591的目录和动态/CINN 双入口组织。默认 TASK=all（先推理、再训练），STEPS=20；可设 TASK=train 或 TASK=infer 只执行单项。`train.sh`、`infer.sh`支持 MODE=dynamic/cinn/both；默认 both。
也可直接执行 `python tests/cinn/mistral/run.py --output /path/to/new-results --steps 20` 一次完成配对运行和对照。
已有后端输出不覆盖，复测请用新目录。CINN 通过顶层`to_static(backend="CINN")`启用，动态图不调用该接口；两个后端均关闭 TF32。

产物含 `input_ids.npy`、`checkpoint/config.json`、`checkpoint/initial.pdparams`，每后端的原始`run.log`、`result.json`、推理`logits.npz`、每 step `loss.jsonl`、首步`gradients.npz`及`trained.pdparams`。单项运行仅生成对应任务产物。
`comparison.json`保留逐步 loss、logits、梯度的数值对照（rtol=1e-4、atol=1e-5）和 CINN 编译标记；该阈值是本脚本的诊断设置。

## 配套配置

复现参数以 `checkpoints/initial/config.json` 和运行产物中的 `result.json` 为准：

| 配置项 | 值 |
| --- | --- |
| `num_hidden_layers` / `hidden_size` | 2 / 16 |
| `intermediate_size` / `vocab_size` | 32 / 64 |
| 初始权重 | seed=23 随机初始化，或显式指定 `CHECKPOINT_DIR` |
| 精度 / batch / 序列长 | FP32 / 2 / 8 |
| 优化器 / 学习率 / 步数 | SGD / 1e-3 / 每后端20步 |
| 输入 | 固定合成 token，两个后端共用 `input_ids.npy` |

## 上传到对应 AIStudio 模型空间

1. 本说明上传至 `scripts/readme.md`。
2. `dynamic/loss.jsonl`、`cinn/loss.jsonl`分别上传为 `scripts/train_log/dy.log.txt`、`scripts/train_log/cinn.log.txt`，保留每 step loss。
3. 推理输入、两个后端`logits.npz`、原始`run.log`及`result.json`上传至 `scripts/infer_log/`。
4. 将本次运行的 `checkpoint/config.json` 与 `checkpoint/initial.pdparams` 上传到 `checkpoints/initial/`，保证复现时使用匹配的配置与权重。

模型空间和具体运行记录见交付表。原模型来源为 AIStudio 51397 `ModelHunter/Mistral-7B-Instruct-v0.3`，按要求另建自有库交付本次修改与测试材料。

## AIStudio log filenames

AIStudio rejects the `.log` suffix. As confirmed by the model publisher on 2026-12-06,
upload each log with an extra `.txt`: `scripts/train_log/dy.log.txt`,
`scripts/train_log/cinn.log.txt`, and `run.log.txt` for raw inference logs.
Locally generated logs retain their original names and contents.
The published `aistudio_file_mapping.json` records every renamed path.
