# Falcon-H1 CINN 测试

Falcon-H1 在每层并行结合注意力与 Mamba2 状态空间分支。本例使用完整官方
`tiiuae/Falcon-H1-0.5B-Base`，通过 PaddleFormers 原生加载、LoRA 和 CINN 接口，
比较相同权重、相同输入下的动态图与 CINN 结果。

## 权重与环境

按照仓库首页安装支持 CINN 的 Paddle GPU 版本和 PaddleFormers 依赖。
以下命令均在仓库根目录执行，使用同一张 GPU、同一环境和 FP32 精度。

完整官方权重已上传至 [AI Studio 模型库配套资源](https://aistudio.baidu.com/modelsdetail/56665)，
包含权重、配置、分词器、来源记录和逐文件 SHA256 清单。
默认从 AI Studio 公开资源地址下载并校验，无需账号令牌：

```bash
curl --noproxy '*' -fL -C - -o falcon_h1_official_weights.zip \
  'https://ai-studio-online.bj.bcebos.com/ea8926c744434773b6b593659e7e6e93f2192bb212fe4daf905d31bbf820b3a8'
echo '1e461239ac1265e53e4300968189634a39f32515244819d1b13ed4fb3abba5f2  falcon_h1_official_weights.zip' | sha256sum -c -
unzip falcon_h1_official_weights.zip -d weights/Falcon-H1-0.5B-Base
export MODEL_DIR="$PWD/weights/Falcon-H1-0.5B-Base"
export WEIGHTS_SHA256="$PWD/tests/cinn/falcon_h1/weights.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$WEIGHTS_SHA256")
```

原始 safetensors 通过仓库 AOA 加载，无需另行转换权重。
包内文件对应官方固定版本
[`59fb76e8c5d3fc7441b062be638e1ba0afd5c687`](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Base/tree/59fb76e8c5d3fc7441b062be638e1ba0afd5c687)。
已有完整官方权重时，可直接指定 `MODEL_DIR` 并运行相同的逐文件校验。
权重遵循官方 [Falcon-LLM License](https://falconllm.tii.ae/falcon-terms-and-conditions.html)，
代码沿用 PaddleFormers Apache-2.0 许可。
[AI Studio 项目](https://aistudio.baidu.com/projectdetail/10965089)已提供固定输入、
运行步骤和参考记录；对应[模型库](https://aistudio.baidu.com/modelsdetail/56665)。

## 推理比较

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export FLAGS_allow_tf32_cublas=0
export FLAGS_allow_tf32_cudnn=0
export FLAGS_cinn_parallel_compile_thread=1
export FLAGS_allocator_strategy=auto_growth
export RESULT_DIR=outputs/falcon_h1_cinn

python tests/cinn/falcon_h1/benchmark_cinn.py \
  --model_name_or_path "$MODEL_DIR" --seq_length 128 \
  --dtype float32 --output "$RESULT_DIR/inference.json"
```

推理输入为确定性的 `arange(seq_length) % vocab_size`，形状为 `[1,128]`。
测试覆盖完整模型的 prefill，不包含缓存逐 token 解码。输出 logits 最大绝对误差、
相对 L2、最高概率 token 一致率及动静态耗时；首次编译单独计时，不计入稳态耗时。
可将 `--seq_length` 改为 `257`，检查跨 Mamba 分块的输入。

## LoRA 训练比较

训练脚本内置固定文本 `Weather forecasting uses atmospheric observations and physical models to predict future weather. `，
重复 32 次后由官方分词器编码，前 64 个 token 为输入，右移一位为标签，无需额外数据集。
完整模型使用 q/v LoRA r8、alpha16、batch size 1、学习率 1e-5。

```bash
python tests/cinn/falcon_h1/lora_training.py \
  --source "$MODEL_DIR" --dtype float32 --mode dynamic \
  --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/falcon_h1/lora_training.py \
  --source "$MODEL_DIR" --dtype float32 --mode cinn \
  --steps 1000 --output "$RESULT_DIR/training"
python tests/cinn/falcon_h1/compare_lora_results.py \
  "$RESULT_DIR/training" --output "$RESULT_DIR/training/comparison.json"
```

每个模式从相同基座和随机种子开始，使用 `backend="CINN", full_graph=True` 编译。
前 5 步预热不计入吞吐；结果保存逐步 loss、耗时、输入哈希、初始参数采样及首步梯度采样。
复测请使用新的 `RESULT_DIR`。比较脚本分别报告数值结果和吞吐变化，数值通过不代表有加速。
固定输入的 loss 用于编译回归，不代表完整数据集训练收敛。

## 原生 CLI 微调

```bash
paddleformers-cli train examples/best_practices/Falcon-H1/pt_lora.yaml
```

示例使用仓库已有 PT JSONL 数据，每行包含 `text` 字段。
使用自己的语料时修改 `train_dataset_path`、`eval_dataset_path` 和训练步数。
保持 `use_attn_mask_startend_row_indices: false`、`packing: false`、
`padding_free: false`、`tensor_model_parallel_size: 1` 和 `sequence_parallel: false`。

## 参考结果

完整官方权重在 RTX 3090、FP32、batch size 1 上的 prefill 参考结果：

| 输入长度 | logits 相对 L2 | 最高概率 token 一致率 | 动态图耗时 | CINN 耗时 |
| --- | --- | --- | --- | --- |
| 128 | 1.22e-6 | 100% | 131.77 ms | 52.89 ms |
| 257 | 8.58e-7 | 100% | 144.81 ms | 91.87 ms |

相同设备下，动静态各 1000 步固定文本 LoRA 参考记录的前 10 步 loss 最大绝对差为
`3.58e-7`，首步梯度采样最大绝对差为 `1.21e-8`，末 100 步 loss MAE 为 `4.17e-9`；
训练吞吐由 `3.1155` 提升至 `9.7412` samples/s。编译开销已排除，耗时随设备和环境变化。

模型回归测试：

```bash
python -m unittest tests.transformers.falcon_h1.test_modeling -v
```
