# LLaVA-OneVision-1.5 图文微调

使用完整的官方 LLaVA-OneVision-1.5-4B 模型，复用 PaddleFormers 的
Qwen 多模态预处理、数据加载和 LoRA 训练流程。

## 准备模型与数据

安装仓库依赖，将官方 `lmms-lab/LLaVA-OneVision-1.5-4B-Instruct` 的完整
权重、配置、Tokenizer 和图像预处理配置下载至 `./LLaVA-OneVision-1.5-4B`。
原始 safetensors 由 AOA 加载，无需额外转换脚本。

按[数据集格式](../../../docs/zh/dataset_format.md)准备 JSONL 文件，分别保存为
`data/llavaonevision1_5/train.jsonl` 和 `data/llavaonevision1_5/eval.jsonl`。
每行是一组图文对话，例如：

```json
{"messages":[{"role":"user","content":"<image>Describe this image."},{"role":"assistant","content":"A wooden dock extends into a lake."}],"images":["/absolute/path/to/lake.jpg"]}
```

`images` 使用可访问的图片路径，占位符数量应与图片数量一致。模板会将
`<image>` 展开为对应数量的 `<|image_pad|>`，并添加视觉起止标记。

## 训练

在仓库根目录运行，使用支持 BF16 的 GPU，并按显存调整序列长度和批大小：

```bash
paddleformers-cli train examples/best_practices/LLaVA-OneVision-1.5/lora.yaml
```

配置默认冻结视觉塔和投影层，使用语言模型 LoRA 微调。训练输出写入
`outputs/llavaonevision1_5-lora`。CINN 复现步骤见
[CINN 测试](../../../tests/cinn/llavaonevision1_5/run_model.md)。
