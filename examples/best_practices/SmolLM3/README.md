# SmolLM3

## 1. 模型介绍

PaddleFormers 支持 `HuggingFaceTB/SmolLM3-3B` 的模型加载、文本生成和全参数 SFT。模型采用 GQA，每四层中的最后一层使用 NoPE，其余层使用 RoPE，并共享输入 embedding 和语言模型输出层权重。

## 2. 文本生成

先按仓库首页的安装说明准备 PaddleFormers 和支持 BF16 的 CUDA 环境。在仓库根目录运行以下示例，`model_name_or_path` 也可替换为本地模型目录。

```python
import paddle
from paddleformers.transformers import AutoModelForCausalLM, AutoTokenizer

paddle.set_device("gpu:0")
paddle.set_flags({"FLAGS_use_accuracy_compatible_kernel": True})
model_name_or_path = "HuggingFaceTB/SmolLM3-3B"
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    dtype="bfloat16",
    _attn_implementation="eager",
    fuse_rms_norm=False,
).eval()

messages = [{"role": "user", "content": "What is 12 + 30?"}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer(text, add_special_tokens=False, return_tensors="pd")
with paddle.no_grad():
    generated = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        decode_strategy="greedy_search",
        max_new_tokens=128,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )[0]
print(tokenizer.decode(generated[0].tolist(), skip_special_tokens=True))
```

BF16 eager 推理使用 `FLAGS_use_accuracy_compatible_kernel` 保持 softmax 的精度兼容行为；该开关对当前进程生效。聊天模板从模型目录的 `chat_template.jinja` 加载，`enable_thinking` 控制思考模式。

## 3. 全参数 SFT

### 3.1. 数据准备

将训练数据和验证数据保存为 `./data/smollm3/train.jsonl` 和 `./data/smollm3/eval.jsonl`，每行一条 `messages` 数据，例如：

```json
{"messages": [{"role": "system", "content": "/no_think"}, {"role": "user", "content": "What is 12 + 30?"}, {"role": "assistant", "content": "42"}]}
```

数据格式见[数据集说明](../../../docs/zh/dataset_format.md)。首条 `system` 消息中的 `/think` 或 `/no_think` 可指定思考模式。

### 3.2. 启动训练

`sft_full.yaml` 基于仓库通用 SFT 配置，使用 BF16/O2、重计算和 sharding stage1。示例使用四张 GPU，显存不足时可增加 optimizer offload 参数：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 paddleformers-cli train \
  examples/best_practices/SmolLM3/sft_full.yaml \
  tensorwise_offload_optimizer=true sharding_offload_opt_buffersize_GB=-1 \
  split_param=true sd_release_grads=true amp_master_grad=true
```

训练使用 `template_backend: custom` 和 `template: smollm3`，由模型的官方模板处理聊天边界，不额外添加 BOS/EOS。可在 YAML 中调整模型路径、数据路径、训练步数和输出目录。

## 4. 单元测试

```bash
python -m unittest discover -s tests/transformers/smollm3 -v
```
