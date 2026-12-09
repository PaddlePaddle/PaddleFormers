# InternLM-7B: dynamic / CINN reproduction

This directory adds the two entry points used by the CINN examples in PRs [#5029](https://github.com/PaddlePaddle/PaddleFormers/pull/5029) and [#5030](https://github.com/PaddlePaddle/PaddleFormers/pull/5030). Both use the same pretrained InternLM-7B model, inputs and configuration. Training calls the official PaddleFormers SFT launcher; inference measures an independent model forward.

## Scope and configuration

| Item | Setting |
| --- | --- |
| Model | InternLM-7B, all 32 decoder layers, original hidden size and vocabulary |
| Training | FP32 LoRA + AdamW; batch size 1; no gradient accumulation |
| LoRA | Rank 8, alpha 16, dropout 0; attention q/k/v/o and MLP gate/up/down projections |
| Optimizer | Constant learning rate 1e-4; betas 0.9/0.999; epsilon 1e-8; weight decay 0; no gradient clipping |
| Data | First 10 examples from `tests/fixtures/dummy/sft/train.jsonl` (included as a pinned fixture), repeated by the Trainer until 500 steps; fixed sequence length 128; no shuffle |
| Reproducibility | Seed 23; identical deterministic LoRA A initialization and zero B; hashes of each training input and the initial adapters are checked |
| Inference | Base model, FP32, eval mode, no KV cache; included input of shape `[1, 31]` |
| CINN boundary | Each of the 32 decoder-layer forward methods is wrapped with `paddle.jit.to_static(full_graph=True, backend="CINN")` |
| Other operations | Outer model, embeddings, RoPE preparation, LM head, loss, Trainer and optimizer retain their eager implementation |
| Fusion policy | `FLAGS_enable_fuse_parallel_matmul_pass=false` in both modes |
| Precision policy | AMP and TF32 disabled in both modes |

The YAML intentionally sets `to_static: false`: this prevents the Trainer from compiling the whole model a second time. The CINN entry explicitly compiles the decoder blocks after the official LoRA model is created. It enables `FLAGS_use_cinn`, `FLAGS_prim_all` and `FLAGS_prim_enable_dynamic`; the dynamic entry disables all three. No operator blacklist or model implementation patch is applied.

This measures dynamic Paddle versus CINN Paddle with the same official training loop. It is a LoRA experiment, not full-parameter training, and is separate from the PyTorch / ms-swift accuracy alignment in the model PR. The small repeated fixture demonstrates reproducibility and decreasing loss; its final loss is not evidence of general-task convergence. Inference is a forward latency test, not autoregressive generation throughput.

## Environment and assets

The reference machine has one NVIDIA A100-SXM4-80GB. The validated software is Python 3.12.16, Paddle `3.4.0.post20260728`, commit `8a1040b3d08ef64fcf7aa8a41dad18cc861b7eb9`, CUDA 12.9 and cuDNN 9.9. Use the complete commit recorded in `run.json` when comparing environments. Install this PaddleFormers checkout and its SFT dependencies following the repository installation instructions. The comparison additionally needs NumPy; Matplotlib is optional for plots. A different Paddle build or accelerator requires a fresh measurement.

The exact converted InternLM-7B checkpoint used by this benchmark is published in the [AIStudio model repository](https://git.aistudio.baidu.com/MiniCPM/InternLM.git), at commit `9fdb60c6c3ba0df120ce208f17f90b17c67e0be3`. It contains all eight safetensors shards, `model.safetensors.index.json`, `config.json`, `generation_config.json`, `tokenizer.model`, `tokenizer_config.json` and `special_tokens_map.json`: 14 required model files totaling 14,645,652,384 bytes. These are the already converted reference weights; no .bin conversion is needed. The safetensors preserve Hugging Face tensor names and layouts. Both benchmark training and inference enable `convert_from_hf=True` when loading them into Paddle. The model originates from [internlm/internlm-7b](https://huggingface.co/internlm/internlm-7b); the model repository retains the upstream model description and licensing information.

Install Git LFS before downloading. From the PaddleFormers repository root, use a new destination directory and run:

```bash
git lfs install
export MODEL_PATH="$PWD/models/InternLM-7B"
GIT_LFS_SKIP_SMUDGE=1 git clone https://git.aistudio.baidu.com/MiniCPM/InternLM.git "$MODEL_PATH"
GIT_LFS_SKIP_SMUDGE=1 git -C "$MODEL_PATH" checkout --detach 9fdb60c6c3ba0df120ce208f17f90b17c67e0be3
git -C "$MODEL_PATH" lfs pull
```

The repository supports anonymous read access; no upload Access Token is needed for these commands. Keep the pinned commit when reproducing the reference numbers. If the exact checkpoint is already available locally, set `MODEL_PATH` to that directory instead. Do not replace LFS pointer files with renamed .bin files.

`asset_manifest.json` pins the byte size and SHA-256 of every model file used for this run and both included data files. The published checkpoint also includes a copy of this manifest. Each benchmark process verifies the manifest before importing Paddle or allocating GPU memory. The Git attributes preserve the fixture bytes, including recorded line endings, across checkouts. A differently serialized checkpoint can contain equivalent tensors but have different hashes: it is not the exact reference artifact. Do not edit the manifest merely to bypass a mismatch. Publish and record a separate manifest and new results when deliberately testing a different artifact.

Model weights are hosted in AIStudio rather than this GitHub repository. `MODEL_PATH`, `PYTHON_BIN`, `GPU_ID` and `RESULTS_DIR` are configurable; no server address, credentials or local Conda/CUDA path is embedded.

## Run

Run these commands from the PaddleFormers repository root, in the environment in which this checkout is installed. Ensure unrelated processes do not occupy the test GPU.

```bash
: "${MODEL_PATH:?Download the matching AIStudio checkpoint first}"
export PYTHON_BIN=python
export GPU_ID=0
export RESULTS_DIR="$PWD/tests/cinn/internlm/results/full-500"

# Each entry runs training, then independent inference, in separate processes.
bash tests/cinn/internlm/run_model.sh
bash tests/cinn/internlm/run_model_cinn.sh
"$PYTHON_BIN" tests/cinn/internlm/compare_results.py "$RESULTS_DIR"
```

The default run is 500 training steps per mode and 5 warmup plus 30 measured inference forwards per mode. For a short functional check, set `STEPS=20` and use a new `RESULTS_DIR` for both entries. That run only validates early loss, logits and compilation; it does not produce the 400-500-step statistic, and its training FPS is null because the default 20 warmup steps consume the whole run.

The individual task entries are also available, with the same environment variables:

```bash
MODE=dynamic bash tests/cinn/internlm/train.sh
MODE=cinn bash tests/cinn/internlm/train.sh
MODE=dynamic bash tests/cinn/internlm/infer.sh
MODE=cinn bash tests/cinn/internlm/infer.sh
"$PYTHON_BIN" tests/cinn/internlm/compare_results.py "$RESULTS_DIR"
```

Use either the combined entries or the individual entries for a given output directory. Existing run directories and logs are never overwritten; choose a new output directory for a rerun. `STEPS`, `WARMUP`, `INFER_WARMUP`, `ITERATIONS` and `DEVICE` can be overridden for experiments. Keep the values equal across the two modes and report any changes.

CPU-only checks, which neither load Paddle nor start training:

```bash
python -m unittest discover -s tests/cinn/internlm -p "test_*.py"
python tests/cinn/internlm/run_model.py --help
```

## Outputs and comparison

```text
RESULTS_DIR/
  scripts/train_log/dy.log
  scripts/train_log/cinn.log
  scripts/infer_log/dy.log
  scripts/infer_log/cinn.log
  dynamic-train/  cinn-train/  # run.json, losses.jsonl, timing.jsonl, initial_lora.json, completed.json
  dynamic-infer/  cinn-infer/  # run.json, logits.npy, timing.jsonl, result.json
  comparison.json
  loss-comparison.csv
  loss-comparison.png          # if Matplotlib is installed
  loss-diff.png                # if Matplotlib is installed
```

Each training log includes a full-precision `CINN_BENCH_LOSS <step> <loss>` record for every optimizer step, in addition to the standard Trainer output. No loss smoothing is applied. CINN must populate a program cache for all 32 decoder blocks and emit `CINN_COMPILE_EVIDENCE` at completion; otherwise the run fails. This proves the block compilation path was exercised; it does not claim whole-model compilation or that every operation is a CINN kernel.

`compare_results.py` checks matching model/data manifests, model-source hashes, repository commit, software versions, device, mode flags, initial adapters, training input hashes and complete ordered step records before reporting results. It rejects nonfinite losses/logits/timings. It checks FP32 logits max absolute difference <= 1e-2, early loss max absolute difference over the first 20 steps <= 1e-3, and mean absolute loss difference over steps 400-500 <= 1e-5. These are fixed tolerances for this specific reference workload, not universal accuracy requirements. No first-gradient or generation-equivalence check is claimed.

Timing uses GPU synchronization at both boundaries. Training FPS means samples/s, computed as total samples divided by total measured step time over steps 21-500, with one sample per step. It includes the input/loss observation and synchronization overhead inside the step; it excludes initial model loading, compilation warmup and data fetching before the step callback. Inference latency is the arithmetic mean of the 30 synchronized forwards, excluding model loading, warmup, input preparation, log writing and logits copying. The output also reports the median. No profiler is active inside the measured regions.

The latency reduction is `(dynamic_ms - cinn_ms) / dynamic_ms`; inference throughput gain is `dynamic_ms / cinn_ms - 1`; training gain is `cinn_fps / dynamic_fps - 1`. Loss means use steps 400 through 500 inclusive (101 observations); loss difference is computed from paired steps. Performance improvement is reported even if negative and is not an acceptance threshold.

## Packaged-entry validation: 2026-12-08

The commands above were rerun with both packaged entry points on the stated A100 environment, using 500 training steps per mode. The InternLM model source was based on `a7c34058128cc1786a77f2e89c0fe236aa6aa45d`; the new benchmark files were tested before their delivery commit. All four processes completed, and the comparison passed the fixed numerical checks, input/initial-adapter checks and runtime flag checks. Both CINN runs populated program caches for all 32 decoder blocks.

| Metric | Dynamic | CINN | Comparison |
| --- | ---: | ---: | ---: |
| Forward latency (ms) | 45.5333 | 36.4931 | Latency -19.85%; throughput +24.77% |
| Training FPS (samples/s) | 3.6973 | 3.9730 | +7.46% |
| Mean loss, steps 400-500 | 9.79801082367e-05 | 9.79653559265e-05 | Paired loss MAE 7.83327e-08 |

Across all 500 paired steps, loss MAE was 1.00066e-05 and max absolute difference was 0.000480182. FP32 forward logits MAE was 0.000219005, max absolute difference was 0.003753662109, and argmax agreement was 100%. The exact model/data manifest SHA-256 was `ba066b24f43c73b656ba559d68e04b3f292f3419fb5523d1b43a950223b7721c`. Raw per-step values, synchronized timings, flags and comparison plots are emitted in the output layout above; the numbers are not smoothed or substituted from the historical run.

## Historical expected effect

The earlier no-parallel-matmul-fusion measurement used the same 32-layer block boundary, data and LoRA setup on an A100 with PaddleFormers model code at `a7c34058128cc1786a77f2e89c0fe236aa6aa45d`. It used the previous test driver and is provided as a historical reference, not as a new result obtained with the entry points added here.

| Metric | Dynamic | CINN | Comparison |
| --- | ---: | ---: | ---: |
| Forward latency (ms) | 46.5279 | 37.5521 | Latency -19.29%; throughput +23.90% |
| Training FPS (samples/s) | 3.6658 | 3.9406 | +7.50% |
| Mean loss, steps 400-500 | 0.0000979801 | 0.0000979654 | Paired loss MAE 7.8333e-8 |

The historical FP32 logits max absolute difference was 0.0037536621, with identical argmax on the supplied forward input. These figures characterize this fixture and compiler build; rerun the packaged entry points to obtain the current result.

## Separate AIStudio delivery

This Git change supplies reproduction code, configuration, fixtures, asset checks and expected effects. AIStudio upload is a separate action: place the usage instructions at `script/readme.md`, upload both per-step training logs at `scripts/train_log/dy.log` and `scripts/train_log/cinn.log`, and put inference logs plus `comparison.json` and the relevant inference metadata at `scripts/infer_log/`. Keep the complete structured result directories and loss plots with the delivered logs for auditing. The exact checkpoint is published at the pinned AIStudio model commit documented above; keep model weights and runtime logs out of this GitHub repository.
