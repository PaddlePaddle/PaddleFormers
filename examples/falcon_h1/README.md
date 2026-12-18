# Falcon-H1

[Falcon-H1](https://arxiv.org/abs/2507.22448) 是 TII 发布的语言模型，在每层并行结合注意力和 Mamba2 状态空间分支。本示例使用 [Falcon-H1-0.5B-Base](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Base)，支持文本续写。

每层将同一归一化输入分别送入分组查询注意力和 Mamba2，再合并两路输出并经过前馈网络。注意力保存 KV cache，Mamba2 保存卷积与状态空间状态，供逐 token 续写使用。输入为 `[batch, sequence]` 的 token ID，输出 logits 为 `[batch, sequence, vocab_size]`。

## 准备模型

按照仓库首页安装 PaddlePaddle 和 PaddleFormers，下载官方模型权重、配置和分词器到本地目录：

```bash
hf download tiiuae/Falcon-H1-0.5B-Base --local-dir ./weights/Falcon-H1-0.5B-Base
```

模型权重遵循官方模型卡中的 [Falcon-LLM License](https://falconllm.tii.ae/falcon-terms-and-conditions.html)。

## 文本续写

在仓库根目录执行：

```bash
python examples/falcon_h1/infer.py \
  --model_name_or_path ./weights/Falcon-H1-0.5B-Base \
  --prompt "The capital of France is" \
  --max_new_tokens 32
```

Base 模型直接接收文本，不需要套用对话模板。权重加载、分词和生成均使用 PaddleFormers 标准接口。

## LoRA 继续训练

使用仓库标准训练入口和已有的文本示例数据运行三步训练：

```bash
paddleformers-cli train examples/falcon_h1/pt_lora.yaml
```

配置中的训练数据为 JSONL 格式，每行包含 `text` 字段，例如 `{"text": "Weather forecasting uses atmospheric observations."}`。使用自己的语料时，修改 `train_dataset_path`、`eval_dataset_path` 和训练步数；适配器保存在 `output_dir`。当前配置使用单卡、非 packed 数据。

配置默认使用 FP32，可通过 `bf16=true` 启用 BF16 训练。模型使用标准 AutoConfig、AutoModelForCausalLM、Tokenizer、Trainer 和 LoRA 接口；训练时保持 `packing=false`、`padding_free=false`、`tensor_model_parallel_size=1`、`sequence_parallel=false`。

## CINN 验证

在空闲 GPU 上比较相同权重、相同输入的动态图和 CINN prefill：

```bash
python examples/falcon_h1/benchmark_cinn.py \
  --model_name_or_path ./weights/Falcon-H1-0.5B-Base \
  --seq_length 128
```

脚本输出 logits 误差、最高概率 token 一致率和耗时。首次编译耗时单独记录，不计入稳态耗时；该测试不包含逐 token 解码。

## 验证结果

使用官方 0.5B 权重，与 Transformers 4.56.1 的原实现进行单卡 FP32 对齐。四条真实文本长度分别为 5、22、9、257 token，logits 相对 L2 误差为 `1.73e-7` 至 `2.84e-7`，各位置最高概率 token 一致率为 100%，每条文本的 16 token 贪心续写也完全一致。

在 RTX 3090、FP32、batch size 1 下，prefill CINN 实测如下。测试使用完整官方权重，排除首次编译；共享显卡环境下的耗时供参考，可用上述命令在目标设备复测。

| 输入长度 | logits 相对 L2 | 最高概率 token 一致率 | 动态图耗时 | CINN 耗时 | 加速比 |
| --- | --- | --- | --- | --- | --- |
| 128 | 1.22e-6 | 100% | 131.77 ms | 52.89 ms | 2.49× |
| 257 | 8.58e-7 | 100% | 144.81 ms | 91.87 ms | 1.58× |

单元测试覆盖状态空间递推、因果性、缓存、padding、损失和梯度、LoRA、保存加载及重计算，可在仓库根目录运行：

```bash
python -m unittest tests.transformers.falcon_h1.test_modeling -v
```
