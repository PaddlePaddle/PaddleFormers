# MiniCPM-1B CINN 测试

完整 MiniCPM-1B；FP32，batch=1；q/v LoRA r8，alpha16。推理128 token，训练64 token。
复用模型原生加载接口、Tokenizer 和 PaddleFormers LoRA，不需要单独转换权重。

## 权重与环境

在仓库根目录运行，使用支持 CINN 的 Paddle GPU 版本，安装仓库依赖。
完整官方权重已托管在 [AI Studio 模型库](https://aistudio.baidu.com/modelsdetail/51004)
（`ModelHunter/MiniCPM-1B-sft-bf16`），与本测试使用的官方版本一致。
配套代码、固定测试输入和 GPU 参考结果见 [AI Studio 项目](https://aistudio.baidu.com/projectdetail/10658927)。

使用 AI Studio SDK 下载权重、配置和分词器；不需要下载或运行原模型库中的组网代码：

```bash
python -m pip install aistudio-sdk torch
python - <<'PY'
from aistudio_sdk.snapshot_download import snapshot_download

snapshot_download(
    repo_id="ModelHunter/MiniCPM-1B-sft-bf16",
    revision="master",
    local_dir="models/MiniCPM-1B",
    allow_patterns=[
        "config.json", "generation_config.json", "pytorch_model.bin",
        "special_tokens_map.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    ],
)
PY
export MODEL_DIR="$PWD/models/MiniCPM-1B"
export WEIGHTS_SHA256="$PWD/tests/cinn/minicpm/weights.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$WEIGHTS_SHA256")
```

权重保留官方 `pytorch_model.bin` 格式，由仓库原生 `origin` 加载接口读取；
`torch` 仅供读取该格式，模型训练和推理使用 Paddle GPU。
原始来源为 [openbmb/MiniCPM-1B-sft-bf16](https://huggingface.co/openbmb/MiniCPM-1B-sft-bf16/tree/85252935bfc9acb3ee93dcea4b793fb87a0b43e8)，
已有完整权重时可直接将 `MODEL_DIR` 指向该目录，并运行同一份 SHA256 校验。
AI Studio 下载服务不可用时，也可从该固定原始版本或对应的[魔搭镜像](https://modelscope.cn/models/openbmb/MiniCPM-1B-sft-bf16)获取并校验相同文件。

## 运行

两个训练进程必须使用相同目录、显卡、环境和精度；结果目录必须为新目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export FLAGS_cinn_parallel_compile_thread=1
export FLAGS_allocator_strategy=auto_growth
export RESULT_DIR=outputs/minicpm_cinn
python tests/cinn/minicpm/lora_inference.py --source "$MODEL_DIR" --dtype float32 --output "$RESULT_DIR/inference"
python tests/cinn/minicpm/lora_training.py --source "$MODEL_DIR" --dtype float32 --mode dynamic --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/minicpm/lora_training.py --source "$MODEL_DIR" --dtype float32 --mode cinn --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/minicpm/compare_lora_results.py "$RESULT_DIR/training" --output "$RESULT_DIR/training/comparison.json"
```

CINN 使用 `backend="CINN", full_graph=True`。推理计时不包含首次编译；
训练计时不包含前5步预热，两个进程都从相同完整基座、相同随机种子初始化适配器。
保存逐步 loss/耗时、输入哈希、初始参数采样和首步梯度采样。
比较脚本分别报告数值检查和吞吐提升，数值通过不代表有加速。

## 参考结果

RTX 3090 上同设备配对：推理吞吐提升 94.92%，训练吞吐提升 233.76%。
训练为固定文本、动静各1000步的 LoRA 对照，表内 loss 使用第401—500步平均值。
速度会随设备和环境变化。这是编译器回归测试，不以固定文本结果替代完整数据集任务精度。
