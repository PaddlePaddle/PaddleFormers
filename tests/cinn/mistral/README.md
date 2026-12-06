# Mistral 动态图 / CINN 缩层测试

本次使用2层、hidden=16、intermediate=32、vocab=64的随机初始化模型，FP32、batch=2、序列长8、seed=23、SGD 1e-3，每后端默认20步。输入是固定合成 token。本次仅交付该缩层框架测试，不代表完整7B 预训练模型精度。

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

## 上传到对应 AIStudio 模型空间

1. 本说明上传至 `scripts/readme.md`。
2. `dynamic/loss.jsonl`、`cinn/loss.jsonl`分别上传为 `scripts/train_log/dy.log`、`scripts/train_log/cinn.log`，保留每 step loss。
3. 推理输入、两个后端`logits.npz`、原始`run.log`及`result.json`上传至 `scripts/infer_log/`。
4. 将 `checkpoint/config.json` 与 `checkpoint/initial.pdparams`上传到 `checkpoints/initial/`；这是本次随机缩层测试匹配的权重，不能标为完整预训练7B 权重。

模型空间和具体运行记录见交付表。原模型来源为 AIStudio 51397 `ModelHunter/Mistral-7B-Instruct-v0.3`，按要求另建自有库交付本次修改与测试材料。

## AIStudio log filenames

AIStudio rejects the `.log` suffix. As confirmed by the model publisher on 2026-12-06,
upload each log with an extra `.txt`: `scripts/train_log/dy.log.txt`,
`scripts/train_log/cinn.log.txt`, and `run.log.txt` for raw inference logs.
Locally generated logs retain their original names and contents.
The published `aistudio_file_mapping.json` records every renamed path.
