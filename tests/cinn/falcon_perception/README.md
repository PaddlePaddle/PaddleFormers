# Falcon-Perception CINN 推理测试

本目录仅包含推理验收：FP32、关闭 TF32，验证前向 logits、生成 token、实例位置/大小、掩码与完整推理耗时。本次迁移不提供训练测试，训练 loss 和 `train_log` 不适用。

## 环境与资源

- 已验证：Python 3.12.16、Paddle `3.4.0.post20260728+8a1040b3d08`、A100-SXM4-40GB。CUDA / cuDNN 报告版本为 12.9 / 9.9.0；其他 Paddle 版本和设备需重新验证。
- 在包含本模型实现的 PaddleFormers 源码根目录运行，按仓库要求安装 PaddleFormers 依赖；模型额外依赖按下面命令安装，不修改全仓基础依赖。安装支持 GPU 和 CINN 的 Paddle 版本，CPU 版不适用。
- 完整 Paddle 权重及 tokenizer：`MiniCPM/Falcon-Perception`。模型仓库地址为 `https://git.aistudio.baidu.com/MiniCPM/Falcon-Perception.git`。

```bash
git lfs install
git clone https://git.aistudio.baidu.com/MiniCPM/Falcon-Perception.git /path/to/Falcon-Perception
cd /path/to/Falcon-Perception
git lfs pull
```

如需鉴权，使用个人 Access Token；不要把 token 写入测试代码或日志。权重目录需包含 `model_state.pdparams`、`conversion_manifest.json`、`config.json` 和完整 tokenizer 文件。`checkpoint.py` 校验权重 SHA256、参数名称和形状，并通过官方 `AutoModel.from_pretrained` 加载与检查 FP32 模型。

验收图片随本目录提供：[assets/sample_four_cats.png](assets/sample_four_cats.png)，原图为 1280×480。SHA256：

```text
weights: 588cfe7d29c01bd513029e6e77365567b37d38f7ba30388c012f288aac9cf15a
image:   d6800de93cdc4f4cfdaf05e30eed5bf4ffe5b07dd7cfb772ef6b114f3b90d8ec
```

## 标准模型接口

模型遵循 PaddleFormers 的 `PretrainedConfig` / `PretrainedModel` 约定。`AutoConfig` 通过 `model_type="falcon_perception"` 解析配置；`AutoModel` 返回 `FalconPerceptionForSegmentation`，原始 HF safetensors 和转换后的 Paddle `.pdparams` 均可加载。

```python
import paddle
from PIL import Image
from paddleformers.transformers import AutoConfig, AutoModel, AutoTokenizer

paddle.set_device("gpu:0")
model_dir = "/path/to/Falcon-Perception"
config = AutoConfig.from_pretrained(model_dir)
model = AutoModel.from_pretrained(model_dir, config=config, dtype="float32")
image = Image.open("tests/cinn/falcon_perception/assets/sample_four_cats.png").convert("RGB")
with paddle.no_grad():
    predictions = model.generate(
        images=image, queries="cat", min_dimension=256, max_dimension=512, max_new_tokens=64
    )
print(predictions)

# 官方默认格式为 safetensors；线性层转置由正反向 AOA 规则处理。
model.save_pretrained("/path/to/saved-model")
# 生成接口还需要 tokenizer，需一同保存。
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
tokenizer.save_pretrained("/path/to/saved-model")
restored = AutoModel.from_pretrained("/path/to/saved-model", dtype="float32")

# 如需原生 Paddle 权重：
model.save_pretrained("/path/to/saved-paddle-model", save_checkpoint_format="naive", save_safetensors=False)
```

可使用 `max_shard_size="1GB"` 保存分片权重。输入与输出 embedding 保持独立，不进行权重绑定。模型输出为图像实例位置、大小和掩码，`generate(images, queries, ...)` 是结构化视觉接口，因此仅接入 `AutoModel`，不接入 `AutoModelForCausalLM` 或 `AutoModelForConditionalGeneration`。

## 模型专用依赖

`einops` 用于 Falcon 的张量变换，`pycocotools` 用于 COCO RLE 掩码输出，`scipy` 仅供验收工具进行实例匹配。这些是按需依赖，仓库根目录和 `tests/requirements.txt` 保持原样。未安装 `einops` 时仍可导入 PaddleFormers、解析 Falcon 配置并使用其他模型；实例化 Falcon 时给出安装提示。未安装掩码依赖时，仅相关掩码测试会跳过。

```bash
# 从 PaddleFormers 根目录安装本模型的推理与完整验收依赖。
python -m pip install -r tests/transformers/falcon_perception/requirements.txt
python -m pytest tests/transformers/falcon_perception -q
```

## 统一 run_model 入口

与参考 PR #4591 的入口命名对齐，仅保留本模型支持的推理任务：

| 文件 | 用途 |
| --- | --- |
| `run_model.py` | 推理计时及精度回归主程序，支持 dynamic / cinn / compare |
| `run_model.sh` | 动态图推理入口 |
| `run_model_cinn.sh` | CINN 推理入口 |
| `run_model_common.sh` | 共用参数、日志、退出码及 CINN 编译标记检查 |
| [run_model.md](run_model.md) | 运行步骤、参数及输出说明 |

```bash
# 在 PaddleFormers 根目录运行，使用同一个 RESULTS_DIR 分别保存两种模式。
export MODEL_PATH=/path/to/Falcon-Perception
export RESULTS_DIR="$PWD/cinn-output/falcon_perception/run-001"
export TASK=infer
export GPU_ID=0
export ITERATIONS=10
export WARMUP=3
bash tests/cinn/falcon_perception/run_model.sh
bash tests/cinn/falcon_perception/run_model_cinn.sh
```

日志自动保存到 `$RESULTS_DIR/scripts/infer_log/dy.log` 和 `cinn.log`，结果分别为
`$RESULTS_DIR/dynamic-infer/` 和 `$RESULTS_DIR/cinn-infer/`。拒绝覆盖已有结果，
重复测试需指定新的 `RESULTS_DIR`。`TASK` 仅接受 `infer`；不创建训练入口或训练日志。
CINN 日志必须包含真实的编译标记，动态图日志不得包含该标记；两者均须通过四组精度回归。
原有命令行入口保持兼容，`benchmark_inference.py` 转交同一个 `run_model.py`，不复制推理实现。

## 执行命令

在 PaddleFormers 根目录设置路径。模型目录需替换为本机权重路径，图片默认使用本目录附带的验收样例。确保 CUDA 动态库可见，并激活 GPU Paddle 环境。

```bash
MODEL_DIR=/path/to/Falcon-Perception
IMAGE="$PWD/tests/cinn/falcon_perception/assets/sample_four_cats.png"
OUT="$PWD/cinn-output/falcon_perception"
mkdir -p "$OUT"

# 相同优化实现，关闭 CINN；包含四组精度回归。
bash tests/cinn/falcon_perception/falcon_perception_dynamic.sh   --model-dir "$MODEL_DIR" --image "$IMAGE"   --output-dir "$OUT/dy" --runs 10 > "$OUT/dy.log" 2>&1

# 相同优化实现，开启 CINN；包含四组精度回归。
bash tests/cinn/falcon_perception/falcon_perception_dynamicTostatic.sh   --model-dir "$MODEL_DIR" --image "$IMAGE"   --output-dir "$OUT/cinn" --runs 10 > "$OUT/cinn.log" 2>&1

# 推荐：同一进程交错计时，减少运行顺序造成的偏差。
bash tests/cinn/falcon_perception/run_compare.sh   --model-dir "$MODEL_DIR" --image "$IMAGE"   --output-dir "$OUT/compare" --runs 10 > "$OUT/compare.log" 2>&1
```

默认 `--warmup 3 --max-new-tokens 64`，图像 min/max dimension 固定为 `256/512`、query=`cat`、seed=`42`。profiler 与正式验收分开，避免 profiler 自身的故障影响性能和精度结果。脚本失败会返回非零退出码。

## 比较口径

`dynamic` 和 `cinn` 使用相同的 mask 复用、KV 更新和窗口几何索引缓存实现，唯一切换项为 `backend=None` / `backend="CINN"`。通过 `enable_cinn_inference(..., optimize_window=True)` 安装优化，保留原权重；`handle.restore()` 恢复原模型。prefill 保留动态图；28 层 decode 主干及 AnyUp 局部窗口计算走 CINN，不声明整模型编译覆盖率。

`compare` 同时保留 `original_eager`，用于额外记录原始模型到最终优化模型的整体收益。正式 CINN 开关数据取 `summary.json` 的 `compiler_comparison`，不能取相对 `original_eager` 的整体收益。

2026-12-07 的历史参考数据（同进程 10 轮）：

| 动态图耗时 ms | CINN 耗时 ms | 耗时降低比例 |
| ---: | ---: | ---: |
| 829.85 | 359.19 | 56.72% |

原始代码 1378.14 ms 到最终 CINN 359.19 ms 的 73.94% 降幅包含代码优化，只能作为整体收益。首次 CINN 调用含编译约 39.68 秒；编译、预热、权重加载和 profiler 不计入稳态计时。新形状或新 KV 容量可能重新编译，本次数据不能外推到所有分辨率、生成长度或硬件。

## 验证与输出

- 每条路径第一次运行后预热，再同步 GPU 计时完整 `generate()`；图片预先读入内存，包含预处理、prefill、解码、AnyUp 和分割后处理。
- 原图、镜像图、`dog` 查询和较小分辨率四组输入，分别对比原始动态图与优化路径。
- prefill 前 20 个位置全词表 logits，以及所有 decode logits：最大绝对差阈值 `1e-2`；所有生成 token 一致，实例数和位置/大小一致，掩码 IoU ≥ `0.99`，logits 有限。
- 固定样例通常自然生成 14 个 token、4 个实例；`dog` 查询可无实例。四组回归不等同于完整数据集精度评估。
- 当前入口不启用 profiler。2026-12-09 验证环境中单独采集 profiler 时发生段错误；本次精度和性能结果来自未开启 profiler 的完整成功运行。性能数字不代表编译覆盖率。
- `summary.json`：逐轮耗时、首次耗时、精度数据、恢复检查；`compare` 模式另含编译开关对比。
- `*-predictions.json`：主样例预测。查看日志末尾 `FINAL_SUCCESS`，并检查精度项的 `passed=true`。

源码、图片与权重在同一输入下运行；CINN 不改变权重、不降低精度、不缩层，也不裁剪任务输出。

2026-12-09 整理后入口复测（同进程 10 轮）：动态图 **990.44 ms**，CINN **414.79 ms**，耗时降低 **58.12%**。四组精度回归和两个独立入口均通过。逐轮耗时、四组精度检查及恢复检查见 [reference/summary_20261209.json](reference/summary_20261209.json)。原始日志保存在验证环境，本次 PR 未上传 AIStudio 说明与日志。

## AutoModel 接入后的完整回归（2026-12-09）

104 个模型测试项（含子测试）全部通过，Black、isort、flake8 和版权头检查通过；另验证 Llama 的 AutoModel 与 AutoModelForCausalLM 路由不受影响。

完整 231 张量模型分别从原始 HF safetensors、转换后的 Paddle 权重和官方默认格式分片保存结果加载，与本次接入前的 Paddle 实现比较：全部权重逐位一致，prefill 前 20 个位置及全部 decode logits 的最大绝对差均为 0；14 个生成 token、4 个实例的位置/大小和掩码完全一致。此处的 0 差异指本次框架接入前后比较，历史 Paddle/PyTorch 对齐结果保留在 PR 描述中。小模型测试另覆盖 safetensors 和原生 Paddle 权重的单文件、分片保存重载。结果见 [auto_integration_20261209.json](reference/auto_integration_20261209.json)。

CINN 入口改用官方 AutoModel 后，在上述同一环境预热 3 轮、同进程交错计时 10 轮：

| 动态图耗时（ms） | CINN 耗时（ms） | 耗时降低比例 |
| ---: | ---: | ---: |
| 1080.65 | 472.06 | 56.32% |

四组精度回归与恢复检查全部通过。上述数字仅比较同一优化实现的 CINN 开关，不包含相对原始实现的代码优化收益。逐轮耗时和精度记录见 [summary_auto_20261209.json](reference/summary_auto_20261209.json)。
