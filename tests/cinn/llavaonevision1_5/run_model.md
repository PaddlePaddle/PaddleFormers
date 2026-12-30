# LLaVA-OneVision-1.5 CINN 测试

完整 4B 图像塔和语言模型，FP32、batch size 1；使用真实图像，语言模型融合 qkv LoRA r8，
alpha16，训练标签仅保留图像描述文本。复用 PaddleFormers 原生加载和 LoRA，
图像预处理使用已有 Qwen2VLImageProcessor 与模型 get_rope_index。

## 权重与环境

安装仓库依赖及 transformers、Pillow；使用支持 CINN 的 Paddle GPU 版本。
以下命令均在仓库根目录执行。
完整官方权重已上传至 [AI Studio 模型库配套资源](https://aistudio.baidu.com/modelsdetail/56664)，
包括两个 safetensors 分片、配置、分词器、图像预处理配置、来源记录和逐文件校验清单。
配套 [AI Studio 项目](https://aistudio.baidu.com/projectdetail/10658925)提供实际测试图像、
描述、预处理数组、运行步骤和 GPU 参考记录。

默认从 AI Studio 公开资源下载完整官方权重，无需账号令牌：

```bash
curl --noproxy '*' -fL -C - -o llava_official_weights.zip \
  'https://ai-studio-online.bj.bcebos.com/a872ed1ea6c04d61a13b6c1b36b994817e93bda884014c4e8e9b275dda4439da'
echo '2e5e69ac034db39161ab7b97b577366f155c6009bdaefdca52e58f4c28a7c4c6  llava_official_weights.zip' | sha256sum -c -
unzip llava_official_weights.zip -d weights/LLaVA-OneVision-1.5-4B
export MODEL_DIR="$PWD/weights/LLaVA-OneVision-1.5-4B"
export WEIGHTS_SHA256="$PWD/tests/cinn/llavaonevision1_5/weights.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$WEIGHTS_SHA256")
```

权重对应官方固定版本
[`ae6819dedee37f667accb33cd4bed14a14eec147`](https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-4B-Instruct/tree/ae6819dedee37f667accb33cd4bed14a14eec147)，
通过仓库 AOA 原生加载，无需转换。模型卡和上游许可声明保留在包内 `upstream/README.md`。
已有相同官方权重时，可指定 `MODEL_DIR` 并运行同一份逐文件校验。

## 数据

下载 AI Studio 中与参考记录一致的图像及预处理输入：

```bash
curl --noproxy '*' -fL -o llava_cinn_data.zip \
  'https://ai-studio-online.bj.bcebos.com/7c4fc8db4a8f48799a0b909ea0894c64a773fe0c5a414d369bd6c9c9053967fd'
echo '6ad99ed0783f14c7e3f9eaa91ace6c69f9cd6133a6c945e42cafd9ad651a79ca  llava_cinn_data.zip' | sha256sum -c -
unzip llava_cinn_data.zip -d data/llava_cinn
(cd data/llava_cinn && sha256sum -c SHA256SUMS)
export IMAGE_INPUT="$PWD/data/llava_cinn/input.npz"
```

包内含原图 `waterview.jpg`、描述与来源 `image_source.json`、四组输入数组 `input.npz`
及元数据 `input.json`，原图来自上游 LLaVA 示例，保留来源信息。
使用自己的图像时，调用本目录的准备脚本生成新的 `.npz` 和同名 `.json`：

```bash
python tests/cinn/llavaonevision1_5/prepare_input.py \
  --source "$MODEL_DIR" --image /path/to/image.jpg \
  --caption "An accurate description of the image." --output data/custom/input.npz
export IMAGE_INPUT="$PWD/data/custom/input.npz"
```

## 运行

两个训练进程保持同卡、同环境、同权重和输入，结果目录使用新目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export FLAGS_cinn_parallel_compile_thread=1
export FLAGS_allocator_strategy=auto_growth
export RESULT_DIR=outputs/llava_cinn
python tests/cinn/llavaonevision1_5/lora_inference.py --source "$MODEL_DIR" --dtype float32 --image-input "$IMAGE_INPUT" --output "$RESULT_DIR/inference"
python tests/cinn/llavaonevision1_5/lora_training.py --source "$MODEL_DIR" --dtype float32 --image-input "$IMAGE_INPUT" --mode dynamic --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/llavaonevision1_5/lora_training.py --source "$MODEL_DIR" --dtype float32 --image-input "$IMAGE_INPUT" --mode cinn --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/llavaonevision1_5/compare_lora_results.py "$RESULT_DIR/training" --output "$RESULT_DIR/training/comparison.json"
```

编译边界为所有文本 decoder block、视觉 attention 的投影与 MLP；
动态 mask、视觉几何和分段调度保留原生执行，并非整个多模态前向的单一静态图。
推理计时不含首次编译，训练不含前 5 步预热，两端从相同基座和随机种子初始化适配器。
输出逐步 loss/耗时、输入哈希、初始参数采样、首步梯度采样，比较脚本分别报告数值与速度。

## 参考结果

A100-SXM4-80GB、560×560 湖景图像及 13 token 描述下，完整模型推理吞吐提升 4.60%，
LoRA 训练吞吐提升 4.37%。训练为固定图文输入、动静各 1000 步的对照，
表内 loss 使用第 401—500 步平均值。速度随输入和设备变化，
固定输入编译回归不替代完整数据集任务精度评估。
