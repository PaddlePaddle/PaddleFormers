# MiMo-7B CINN 测试

完整 MiMo-7B；FP32，batch=1；融合 qkv LoRA r8，alpha16。推理128 token，训练64 token。
复用模型原生加载接口、Tokenizer 和 PaddleFormers LoRA，不需要单独转换权重。

## 权重与环境

在仓库根目录运行，使用支持 CINN 的 Paddle GPU 版本，安装仓库依赖。
完整官方权重已托管在 [AI Studio 模型库](https://aistudio.baidu.com/modelsdetail/51099)
（`ModelHunter/MiMo-7B-Base`），包含全部四个 safetensors 分片、索引、配置及分词器。
配套代码、固定测试输入和 GPU 参考结果见 [AI Studio 项目](https://aistudio.baidu.com/projectdetail/10658926)。

使用 AI Studio SDK 下载，不需要下载或运行原模型库中的组网代码：

```bash
python -m pip install aistudio-sdk
python - <<'PY'
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(
    repo_id="ModelHunter/MiMo-7B-Base",
    revision="master",
    local_dir="models/MiMo-7B-Base",
    allow_patterns=[
        "config.json", "generation_config.json", "model*.safetensors", "model.safetensors.index.json",
        "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ],
)
PY
export MODEL_DIR="$PWD/models/MiMo-7B-Base"
export WEIGHTS_SHA256="$PWD/tests/cinn/mimo/weights.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$WEIGHTS_SHA256")
```

权重保持原始 Hugging Face 命名和布局，由 PaddleFormers 原生加载，无需另行转换。
原始来源为 [XiaomiMiMo/MiMo-7B-Base](https://huggingface.co/XiaomiMiMo/MiMo-7B-Base/tree/c47ff18753ada0c9e0c8c0dfe73233d75c4f77aa)，
已有完整权重时可直接将 `MODEL_DIR` 指向该目录，并运行同一份 SHA256 校验。
AI Studio 下载服务不可用时，也可从该固定原始版本或对应的[魔搭镜像](https://modelscope.cn/models/XiaomiMiMo/MiMo-7B-Base)获取并校验相同文件。

## 运行

FP32 参考测试使用 A100-SXM4-80GB。
两个训练进程必须使用相同目录、显卡、环境和精度；结果目录必须为新目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export FLAGS_cinn_parallel_compile_thread=1
export FLAGS_allocator_strategy=auto_growth
export RESULT_DIR=outputs/mimo_cinn
python tests/cinn/mimo/lora_inference.py --source "$MODEL_DIR" --dtype float32 --output "$RESULT_DIR/inference"
python tests/cinn/mimo/lora_training.py --source "$MODEL_DIR" --dtype float32 --mode dynamic --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/mimo/lora_training.py --source "$MODEL_DIR" --dtype float32 --mode cinn --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/mimo/compare_lora_results.py "$RESULT_DIR/training" --output "$RESULT_DIR/training/comparison.json"
```

CINN 使用 `backend="CINN", full_graph=True`。推理计时不包含首次编译；
训练计时不包含前5步预热，两个进程都从相同完整基座、相同随机种子初始化适配器。
保存逐步 loss/耗时、输入哈希、初始参数采样和首步梯度采样。
比较脚本分别报告数值检查和吞吐提升，数值通过不代表有加速。

## 参考结果

A100-SXM4-80GB 上同设备配对：推理吞吐提升 4.24%，训练吞吐提升 8.69%。
训练为固定文本、动静各1000步的 LoRA 对照，表内 loss 使用第401—500步平均值。
速度会随设备和环境变化。这是编译器回归测试，不以固定文本结果替代完整数据集任务精度。
