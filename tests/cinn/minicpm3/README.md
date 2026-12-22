# MiniCPM3 动态图 / CINN 训推交付

从 PaddleFormers 仓库根目录执行。训练入口保留已完成的完整 62 层、BF16、Stage 3、GSM8K 路径；没有用历史两层诊断数据替代完整模型日志。

```bash
export PYTHON=python
export MODEL_DIR=/path/to/MiniCPM3-4B
export TRAIN_PARQUET=/path/to/gsm8k/main/train-00000-of-00001.parquet
export GPUS=0,1,2,3,4,5,6,7
export OUTPUT_DIR=output/cinn/minicpm3
bash tests/cinn/minicpm3/train.sh dynamic --steps 300
bash tests/cinn/minicpm3/train.sh cinn --steps 300
python tests/cinn/minicpm3/collect_training.py \
  --source "$OUTPUT_DIR" --output-dir output/minicpm3-aistudio
```

依赖使用仓库要求及 `pyarrow`、Hugging Face `transformers`、`numpy`。权重是原始 HF MiniCPM3-4B，加载时转换；数据为官方 GSM8K 的 main/train parquet（7,473 条）。所有路径从参数或环境变量提供。

两种后端须分开启动，使用相同 GPU、权重、数据和参数；全局 batch=卡数×4，seed=23，每卡 batch=1，128-token 分桶，最大长度8,192。原8卡完整日志不意味着4卡也能容纳同一序列计划。运行前检查 GPU 可用显存。

历史8卡运行使用 `--fast-exit-after-barrier` 规避 NCCL 析构崩溃：所有 rank 完成、barrier、写出完成标记后 `os._exit(0)`。默认新入口不启用该规避；需要重现历史退出行为时显式追加这个参数。历史运行不是 NCCL 析构修复证明。

`collect_training.py` 检查每个 rank 完整步数、有限 loss、配对元数据和编译/完成标记；导出通知要求的 `scripts/train_log/dy.log`、`cinn.log`。主日志为各 rank 局部均值的算术平均，并保留所有原始 rank JSONL 及启动日志；它不是按 token 数加权的全局交叉熵。汇总文件只验证材料完整性，不替代精度/性能验收。

训练运行结束不会保存新权重；这里交付的是完整模型训练日志与复现入口。若另行交付缩层模型，需上传其配置和匹配 checkpoint。

完整4B 的独立进程推理（FP32，合成 token，forward logits，不是生成/任务精度评测）：

```bash
CUDA_VISIBLE_DEVICES=0 bash tests/cinn/minicpm3/infer.sh \
  --seq-len 128 --runs 5 --warmup 2 --output output/minicpm3-infer
```

推理目录保存 `input_ids.npy`、`dynamic/` 和 `cinn/` 的完整 logits、`run.log`、`result.json` 以及 `comparison.json`。对照阈值 rtol=atol=1e-4，并检查原始日志出现 CINN 编译标记。复制整个目录到 AIStudio `scripts/infer_log/`。本说明同时放到 AIStudio 的 `scripts/readme.md`。

用户确认原始模型空间51005属于他人；自有库应另建，包含转换后的完整 Paddle 权重、tokenizer、配置和上述交付文件。自有库创建及上传状态以交付清单为准，原始 HF `.bin` 不能直接称为原生 Paddle checkpoint。

若 MODEL_DIR 指向自有库中的原生 Paddle 权重，两条训练命令和推理命令均须追加 `--native-paddle`，使用 `convert_from_hf=False, load_checkpoint_format="legacy"`。默认命令仍按原始 HF 权重加载，以保留历史复现路径。

统一的动态图 / CINN shell 入口、运行步骤及交付位置见 [run_model.md](run_model.md)。

## AIStudio log filenames

AIStudio rejects the `.log` suffix. As confirmed by the model publisher on 2026-12-06,
upload each log with an extra `.txt`: `scripts/train_log/dy.log.txt`,
`scripts/train_log/cinn.log.txt`, and `run.log.txt` for raw inference logs.
Locally generated logs retain their original names and contents.
The published `aistudio_file_mapping.json` records every renamed path.
