# LLaVA-OneVision-1.5 CINN 测试

完整4B 图像塔和语言模型，FP32、batch1；使用真实图像，语言模型融合 qkv LoRA r8，
alpha16，训练标签仅保留图像描述文本。复用 PaddleFormers 原生加载和 LoRA，
图像预处理使用已有 Qwen2VLImageProcessor 与模型 get_rope_index。

## 运行

安装仓库依赖及 transformers、Pillow；使用支持 CINN 的 Paddle GPU 版本。
下载官方完整4B 权重、配置、Tokenizer 和 preprocessor_config.json 至本地目录。
准备一张真实图像及其描述。以下命令在仓库根目录执行，两个训练进程保持同卡同环境，
结果目录使用新目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export FLAGS_cinn_parallel_compile_thread=1
export FLAGS_allocator_strategy=auto_growth
export MODEL_DIR=/path/to/LLaVA-OneVision-1.5-4B
export RESULT_DIR=outputs/llava_cinn
python tests/cinn/llavaonevision1_5/prepare_input.py --source "$MODEL_DIR" --image /path/to/image.jpg --caption "An accurate description of the image." --output "$RESULT_DIR/input.npz"
python tests/cinn/lora_inference.py --model llava --source "$MODEL_DIR" --dtype float32 --image-input "$RESULT_DIR/input.npz" --output "$RESULT_DIR/inference"
python tests/cinn/lora_training.py --model llava --source "$MODEL_DIR" --dtype float32 --image-input "$RESULT_DIR/input.npz" --mode dynamic --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/lora_training.py --model llava --source "$MODEL_DIR" --dtype float32 --image-input "$RESULT_DIR/input.npz" --mode cinn --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/compare_lora_results.py "$RESULT_DIR/training" --output "$RESULT_DIR/training/comparison.json"
```

编译边界为所有文本 decoder block、视觉 attention 的投影与 MLP；
动态 mask、视觉几何和分段调度保留原生执行，并非整个多模态前向的单一静态图。
推理计时不含首次编译，训练不含前5步预热，两端从相同基座和随机种子初始化适配器。
输出逐步 loss/耗时、输入哈希、初始参数采样、首步梯度采样，比较脚本分别报告数值与速度。

## 参考结果

A100-SXM4-80GB、560×560湖景图像及13 token 描述下，完整模型推理吞吐提升4.60%，
LoRA 训练吞吐提升4.37%。训练为固定图文输入、动静各1000步的对照，
表内 loss 使用第401—500步平均值。速度随输入和设备变化，
固定输入编译回归不替代完整数据集任务精度评估。
