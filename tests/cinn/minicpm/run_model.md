# MiniCPM-1B CINN 测试

完整 MiniCPM-1B；FP32，batch=1；q/v LoRA r8，alpha16。推理128 token，训练64 token。
复用模型原生加载接口、Tokenizer 和 PaddleFormers LoRA，不需要单独转换权重。

## 运行

在仓库根目录运行，使用支持 CINN 的 Paddle GPU 版本，安装仓库依赖。
将官方完整模型、配置和 Tokenizer 下载至本地目录。
两个训练进程必须使用相同目录、显卡、环境和精度；结果目录必须为新目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export FLAGS_cinn_parallel_compile_thread=1
export FLAGS_allocator_strategy=auto_growth
export MODEL_DIR=/path/to/MiniCPM-1B
export RESULT_DIR=outputs/minicpm_cinn
python tests/cinn/lora_inference.py --model minicpm --source "$MODEL_DIR" --dtype float32 --output "$RESULT_DIR/inference"
python tests/cinn/lora_training.py --model minicpm --source "$MODEL_DIR" --dtype float32 --mode dynamic --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/lora_training.py --model minicpm --source "$MODEL_DIR" --dtype float32 --mode cinn --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/compare_lora_results.py "$RESULT_DIR/training" --output "$RESULT_DIR/training/comparison.json"
```

CINN 使用 `backend="CINN", full_graph=True`。推理计时不包含首次编译；
训练计时不包含前5步预热，两个进程都从相同完整基座、相同随机种子初始化适配器。
保存逐步 loss/耗时、输入哈希、初始参数采样和首步梯度采样。
比较脚本分别报告数值检查和吞吐提升，数值通过不代表有加速。

## 参考结果

RTX 3090 上同设备配对：推理吞吐提升 94.92%，训练吞吐提升 233.76%。
训练为固定文本、动静各1000步的 LoRA 对照，表内 loss 使用第401—500步平均值。
速度会随设备和环境变化。这是编译器回归测试，不以固定文本结果替代完整数据集任务精度。
