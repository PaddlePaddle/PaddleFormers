# Granite 4.0-350M-base dynamic/CINN entry

This directory mirrors PR #4766 (`feat/add-granite-model`, baseline commit `92b162b`) with a CINN comparison entry for the complete official `ibm-granite/granite-4.0-350m-base` checkpoint. It does not modify the accepted Granite model, shared configuration, generation code, or CI.

## Assets

- Weights: ModelScope mirror `ibm-granite/granite-4.0-350m-base` (Hugging Face-format bf16), converted once to a FP32 Paddle checkpoint through the PaddleFormers AOA mapping. Both modes load `assets/weights/initial/model_state.pdparams` (`1,820,586,544` bytes, SHA256 `60ebf69b...78b269`, 227 tensors, 352,379,904 unique parameters, tied embeddings).
- Tokenizer: the official Granite tokenizer files shipped with the checkpoint; a fixed probe string is re-encoded at startup and checked against `dataset_info.json`.
- Data: GSM8K main at commit `3101c7d5072418e28b9008a6636bde82a006892c`; 7473 training examples are formatted as `Question: ...\nAnswer: ...\n\n` with EOS and concatenated in file order (`shuffle=False`) into a 1,220,303-token stream. Step `s`, row `r` reads `train_ids[((s-1)*batch+r)*128:+128]`; 1000 steps use 256,000 tokens and need no wrap-around. Inference uses the first two GSM8K test examples truncated/padded to `(2, 128)`.
- Labels: explicit host-side next-token shift, `label[t] = input_ids[t+1]`, final position `-100` ignored by the unmodified `CriterionLayer`.

## AIStudio assets and data preparation

- Model space: https://aistudio.baidu.com/modelsdetail/56808/space
- Repo ID: `PaddleCFD/Granite-4.0-350M-Base-CINN`
- Git repository: https://git.aistudio.baidu.com/PaddleCFD/Granite-4.0-350M-Base-CINN.git
- Pinned revision: `53cb82d909e8b73e7d2bdee2455222f013df3b8f`
- Checkpoint: `checkpoint/model_state.pdparams`
- Prepared GSM8K data: `datasets/gsm8k/` (`train_ids.npy`, `infer_ids.npy`, `infer_labels.npy`, `dataset_info.json`)
- Size: 1820586544 bytes
- SHA256: `60ebf69bc20ba22328cc44efafe308d4b9a12e788433fc858c01a9167978b269`

Run from the PaddleFormers repository root with Git LFS installed:

```bash
export ASSETS_DIR="$(cd .. && pwd)/assets"
mkdir -p "$ASSETS_DIR"

GIT_LFS_SKIP_SMUDGE=1 git clone \
    https://git.aistudio.baidu.com/PaddleCFD/Granite-4.0-350M-Base-CINN.git \
    "$ASSETS_DIR/granite4-cinn-assets"

GIT_LFS_SKIP_SMUDGE=1 git -C "$ASSETS_DIR/granite4-cinn-assets" \
    checkout --detach 53cb82d909e8b73e7d2bdee2455222f013df3b8f

git -C "$ASSETS_DIR/granite4-cinn-assets" lfs pull

export CHECKPOINT_DIR="$ASSETS_DIR/granite4-cinn-assets/checkpoint"
export DATA_DIR="$ASSETS_DIR/datasets/gsm8k"

python tests/cinn/granitemoehybrid/prepare_assets.py \
    --assets-dir "$ASSETS_DIR" \
    --checkpoint-dir "$CHECKPOINT_DIR"
```

The preparation script verifies the published checkpoint and tokenizer,
prepares the pinned GSM8K data, and checks the resulting data against the
committed asset manifest. It does not download or reconvert model weights
when `--checkpoint-dir` is supplied, and does not overwrite the manifest.

The original ModelScope conversion path remains available without
`--checkpoint-dir`, but all resulting assets must match the frozen
manifest before they can be used for the reported benchmark.

Alternatively, point `DATA_DIR` at `$ASSETS_DIR/granite4-cinn-assets/datasets/gsm8k`
to use the published GSM8K arrays directly without rebuilding them.

### Published benchmark files

- Instructions: `script/readme.md`
- Training: `scripts/train_log/dy.log.txt`, `scripts/train_log/cinn.log.txt`
- Inference: `scripts/infer_log/dy.log.txt`, `scripts/infer_log/cinn.log.txt`
- Comparison: `scripts/infer_log/comparison.json`
- Compilation evidence: `scripts/compile_logs/`
- Environment: `environment.json`
- File checksums: `SHA256SUMS.txt`

The `.log.txt` files preserve the original log contents.

## Commands

Use the checkpoint and data paths exported above.
Use a fresh run ID to avoid overwriting existing results.

```bash
# Smoke
export RUN_ID="smoke_$(date +%Y%m%d_%H%M%S)"
export RESULTS_DIR="$(cd .. && pwd)/experiments/cinn/$RUN_ID"

STAGE=smoke GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model.sh
STAGE=smoke GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model_cinn.sh

python tests/cinn/granitemoehybrid/compare_results.py "$RESULTS_DIR"

# Formal
export RUN_ID="formal_$(date +%Y%m%d_%H%M%S)"
export RESULTS_DIR="$(cd .. && pwd)/experiments/cinn/$RUN_ID"

GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model.sh
GPU_ID=0 bash tests/cinn/granitemoehybrid/run_model_cinn.sh

python tests/cinn/granitemoehybrid/compare_results.py \
    "$RESULTS_DIR" --convergence
```

Independent training and inference entry points are `train.sh` and
`infer.sh`, each accepting `MODE=dynamic|cinn`. Both modes must use
the same checkpoint, data, precision, and benchmark configuration.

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
