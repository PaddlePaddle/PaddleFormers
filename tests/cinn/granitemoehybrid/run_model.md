# Granite 4.0-350M-base dynamic/CINN entry

This directory mirrors PR #4766 (`feat/add-granite-model`, baseline commit `92b162b`) with a CINN comparison entry for the complete official `ibm-granite/granite-4.0-350m-base` checkpoint. It does not modify the accepted Granite model, shared configuration, generation code, or CI.

## Assets

- Weights: ModelScope mirror `ibm-granite/granite-4.0-350m-base` (Hugging Face-format bf16), converted once to a FP32 Paddle checkpoint through the PaddleFormers AOA mapping. Both modes load `assets/weights/initial/model_state.pdparams` (`1,820,586,544` bytes, SHA256 `60ebf69b...78b269`, 227 tensors, 352,379,904 unique parameters, tied embeddings).
- Tokenizer: the official Granite tokenizer files shipped with the checkpoint; a fixed probe string is re-encoded at startup and checked against `dataset_info.json`.
- Data: GSM8K main at commit `3101c7d5072418e28b9008a6636bde82a006892c`; 7473 training examples are formatted as `Question: ...\nAnswer: ...\n\n` with EOS and concatenated in file order (`shuffle=False`) into a 1,220,303-token stream. Step `s`, row `r` reads `train_ids[((s-1)*batch+r)*128:+128]`; 1000 steps use 256,000 tokens and need no wrap-around. Inference uses the first two GSM8K test examples truncated/padded to `(2, 128)`.
- Labels: explicit host-side next-token shift, `label[t] = input_ids[t+1]`, final position `-100` ignored by the unmodified `CriterionLayer`.

Run `python tests/cinn/granitemoehybrid/prepare_assets.py` once to download the weights, build the FP32 checkpoint, tokenize GSM8K, and refresh `asset_manifest.json`. Weights, data, logs and caches stay outside Git.

## Commands

```bash
# smoke (20 training steps, 5 warmup, 10 inference iterations)
RUN_ID=smoke STAGE=smoke GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model.sh
RUN_ID=smoke STAGE=smoke GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model_cinn.sh
python tests/cinn/granitemoehybrid/compare_results.py experiments/cinn/smoke

# formal (1000 training steps, 50 warmup, 150 inference iterations)
RUN_ID=formal GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model.sh
RUN_ID=formal GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model_cinn.sh
python tests/cinn/granitemoehybrid/compare_results.py experiments/cinn/formal --convergence
```

Independent entry points: `train.sh` and `infer.sh`, each with `MODE=dynamic|cinn`. `run_model.sh`/`run_model_cinn.sh` run both tasks. `CHECKPOINT_DIR`, `DATA_DIR`, `RESULTS_DIR`, `STEPS`, `WARMUP`, `INFER_WARMUP`, `ITERATIONS`, `GPU_ID`, `PYTHON_BIN` and `PROJECT_ROOT` are environment-configurable; no server-specific path is hard-coded.

## Implementation

- `run_model.py` builds the model with `AutoConfig.from_pretrained` + `AutoModelForCausalLM.from_config(dtype="float32")`, verifies every tensor shape/dtype/finite value and strictly loads the checkpoint, and re-encodes the tokenizer probe with `AutoTokenizer`.
- Training and inference share one `Net` wrapper around `GraniteMoeHybridForCausalLM.forward`; the wrapper also executes the model's own `CriterionLayer`. Training runs `forward -> loss.backward -> optimizer.step -> clear_grad(set_to_zero=False)` on all parameters; inference runs under `eval()`/`no_grad()` from the same initial checkpoint with `use_cache=False`.
- CINN: `paddle.jit.to_static(net, full_graph=False, backend="CINN")` with `FLAGS_use_cinn=true` and `ENABLE_CINN_IN_DY2ST=1` set before importing Paddle. The run logs one real marker per CINN task, `add_cinn_pass.cc:334] Compiling subgraph with CINN backend`; the dynamic baseline logs none. `run_model_common.sh` rejects a CINN log without the marker and rejects the marker in dynamic logs.
- Two test-process-only adaptations are required for SOT and are applied identically to both modes:
  1. `PretrainedConfig.get` is bound with `@paddle.jit.not_to_static`, excluding Python-only metadata access from AST translation.
  2. `tensor_parallel_utils.parallel_matmul` is replaced by its exact single-GPU form `matmul(+bias)`. The original helper unconditionally probes `fleet.get_hybrid_communicate_group()`, whose `_hcg` attribute SOT cannot trace. No tensor operation is removed and `tensor_model_parallel_size` must be 1.
- Timing synchronizes the GPU before and after every step; the first step (compilation), the 50 warmup steps and the gradient-diagnostic step are excluded. Training uses the first 100 steps after warmup, inference the 150 iterations after 50 warmups.

## Verified results (`RUN_ID=formal07`, RTX 5090 GPU 0, FP32)

| Metric | Dynamic | CINN | Threshold |
|---|---:|---:|---:|
| Initial logits max / mean abs diff | - | 0.0 / 0.0 | max <= 1e-3 |
| Argmax agreement | - | 1.0 | >= 0.999 |
| First-step loss | 1.480704665 | 1.480703473 | abs diff <= 1e-3 |
| First-20-step max loss diff | - | 1.17e-5 | <= 5e-3 |
| Step-1 gradient sample max abs diff | - | 1.01e-5 | atol 1e-3, rtol 1e-2 |
| Last-100 loss mean | 1.565239 | 1.572687 | - |
| Last-100 tail MAE | - | 0.032026 | <= 0.078262 |
| Non-finite values | none | none | none |
| Training median | 65.779 ms/step | 65.669 ms/step | 1.002x |
| Training throughput | 3891.8 tokens/s | 3898.4 tokens/s | - |
| Training peak allocated / reserved | 5867.9 / 6259.5 MiB | 5868.9 / 6259.5 MiB | - |
| Inference median | 17.686 ms | 25.571 ms | 0.692x |
| Inference throughput | 14474.6 tokens/s | 10011.4 tokens/s | - |
| Inference peak allocated | 1639.2 MiB | 1639.2 MiB | - |
| First-step / first-iteration cost | 7.30 s / 2.13 s | 92.21 s / 42.58 s | compile overhead |

The host is shared, so SM clocks swing between 180 MHz idle and 2827 MHz under load; the 40-92 s CINN compile leaves the GPU idle and lowers clocks, and other tenant jobs appeared during the formal run. Seven formal repeats were recorded (`formal01`-`formal07`, see the delivery readme). Warm-clock medians are 39-43 ms/step and 13.2-13.4 ms/iteration for dynamic, 45-47 ms/step and 20.5-20.8 ms/iteration for CINN (0.89-0.92x training, 0.64x inference); no repeat shows a stable speedup. Rows where one mode ran at low clocks or under contention are listed but not used to claim speedup. Locking SM clocks requires root (`nvidia-smi -lgc`), which is unavailable here.

CINN does not accelerate this model on the local RTX 5090; both training and inference are slower. The numbers are reported as measured without tuning for a positive speedup. Thresholds were frozen in `acceptance.json` before the formal run and were not relaxed afterwards.

## AIStudio

The delivery bundle is generated outside Git at `Granite4/cinn_delivery/` (`checkpoint/`, `script/readme.md`, `scripts/train_log/{dy,cinn}.log`, `scripts/infer_log/{dy,cinn}.log`, `scripts/infer_log/comparison.json`, plus loss curve, compile logs and environment). No real AIStudio model-space link exists yet for Granite 4 CINN; the bundle is marked pending upload and no link is fabricated.

## AIStudio 复现资源

- 模型空间：https://aistudio.baidu.com/modelsdetail/56808/space
- Repo ID：`PaddleCFD/Granite-4.0-350M-Base-CINN`
- Git 仓库：https://git.aistudio.baidu.com/PaddleCFD/Granite-4.0-350M-Base-CINN.git
- 固定资源版本：`502dd7d6a8ecb4511f2d0c06941efe7423b0d1d7`
- 初始权重：`checkpoint/model_state.pdparams`
- 权重大小：1820586544 bytes
- SHA256：`60ebf69bc20ba22328cc44efafe308d4b9a12e788433fc858c01a9167978b269`

模型空间提供完整初始 Paddle 权重、模型配置、
Tokenizer、训练推理使用说明、逐步 Loss、
推理对比结果及 CINN 编译日志。

### 权重下载

在 PaddleFormers 仓库根目录执行：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone \
    https://git.aistudio.baidu.com/PaddleCFD/Granite-4.0-350M-Base-CINN.git \
    granite4-cinn-assets

GIT_LFS_SKIP_SMUDGE=1 git -C granite4-cinn-assets checkout 502dd7d6a8ecb4511f2d0c06941efe7423b0d1d7

git -C granite4-cinn-assets lfs pull

(cd granite4-cinn-assets && sha256sum -c SHA256SUMS.txt)

export CHECKPOINT_DIR="$(pwd)/granite4-cinn-assets/checkpoint"
```

按照本文已有的数据准备流程生成固定 GSM8K 输入，
随后执行以下训练及推理命令：

```bash
MODE=dynamic bash tests/cinn/granitemoehybrid/train.sh
MODE=cinn bash tests/cinn/granitemoehybrid/train.sh
MODE=dynamic bash tests/cinn/granitemoehybrid/infer.sh
MODE=cinn bash tests/cinn/granitemoehybrid/infer.sh
```

### AIStudio 日志目录

- 使用说明：`script/readme.md`
- 动态图训练：`scripts/train_log/dy.log.txt`
- CINN 训练：`scripts/train_log/cinn.log.txt`
- 动态图推理：`scripts/infer_log/dy.log.txt`
- CINN 推理：`scripts/infer_log/cinn.log.txt`
- 推理对比：`scripts/infer_log/comparison.json`
- 编译日志：`scripts/compile_logs/`
- 环境记录：`environment.json`

日志文件仅调整上传后缀，原始日志内容保持不变。
