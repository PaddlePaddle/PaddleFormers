# MiniCPM3 CINN 统一入口

参照 PaddleFormers PR #4591 的 `tests/cinn/<模型>/` 目录与动态/CINN 双入口组织。
运行配置和验收范围见 [README.md](README.md)；这里不照搬参考模型的缩层配置、1000 步或精度阈值。

训练仍为已验证的完整 62 层 4B、BF16、8 卡 Stage 3、每后端 300 步；独立推理为完整模型 FP32。

## 准备与运行

从本仓库根目录执行。使用支持 CUDA/CINN 的 Paddle、仓库依赖，以及 `transformers`、`pyarrow`、`numpy`。
`MODEL_DIR` 包含同一模型的权重、config 和 tokenizer；`TRAIN_PARQUET` 使用 GSM8K main/train parquet。

```bash
export PYTHON_BIN=/path/to/python
export MODEL_DIR=/path/to/MiniCPM3-weights
export TRAIN_PARQUET=/path/to/gsm8k/main/train-00000-of-00001.parquet
export GPUS=0,1,2,3,4,5,6,7
export GPU_ID=0
export RESULTS_DIR=/path/to/new-minicpm3-results
# 原生 Paddle 权重设为 1；原始 HF 权重设为 0。
export NATIVE_PADDLE=1

bash tests/cinn/minicpm3/run_model.sh
bash tests/cinn/minicpm3/run_model_cinn.sh

# 检查逐 rank 训练日志并导出通知指定的 dy.log / cinn.log。
"$PYTHON_BIN" tests/cinn/minicpm3/collect_training.py \
  --source "$RESULTS_DIR/train" --output-dir /path/to/new-minicpm3-delivery
# 比较两个独立推理进程保存的输入、元数据、logits 和 CINN 编译标记。
"$PYTHON_BIN" tests/cinn/minicpm3/infer.py --model-dir "$MODEL_DIR" \
  --output "$RESULTS_DIR/infer" --compare-only
```

默认 `TASK=all`，先训练再独立推理；可设 `TASK=train` 或 `TASK=infer` 单独执行。
训练卡数由 `GPUS` 设置，推理使用 `GPU_ID` 单卡；配对运行须保持同一硬件和资源。
训练默认 `STEPS=300`，推理默认 `SEQ_LEN=128`、`INFER_RUNS=5`、`WARMUP=2`。
`train.sh dynamic|cinn` 与 `infer.sh` 原入口保留；后者不指定 `--mode` 时仍一次运行两个后端并比较。

两个统一入口复用训练目录，推理复用同一份 `input_ids.npy`，已有后端产物不允许覆盖。
不支持 RESUME；失败记录保留，复测需选择新目录。统一入口改变启动方式，不会自动重新生成历史日志。
`collect_training.py` 检查完整性与有限 loss，不把该检查作为训练曲线精度验收。

## 交付位置

- GitHub：本目录的脚本、说明及所需运行时代码；原始测试大文件不提交到 Git。
- AIStudio：`scripts/readme.md`；`scripts/train_log/dy.log`、`cinn.log`；完整推理目录归档到 `scripts/infer_log/`。
- 如运行缩层模型，另上传与该次运行匹配的配置及初始 checkpoint，并标注模型尺寸。

## AIStudio log filenames

AIStudio rejects the `.log` suffix. As confirmed by the model publisher on 2026-12-06,
upload each log with an extra `.txt`: `scripts/train_log/dy.log.txt`,
`scripts/train_log/cinn.log.txt`, and `run.log.txt` for raw inference logs.
Locally generated logs retain their original names and contents.
The published `aistudio_file_mapping.json` records every renamed path.
