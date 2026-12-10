# Falcon-Perception CINN 推理运行说明

本模型只提供推理测试。环境安装、模型权重下载、输入图片及验收口径见
[README.md](README.md)。在包含本模型实现的 PaddleFormers 根目录运行。

```bash
python -m pip install -r tests/transformers/falcon_perception/requirements.txt
export MODEL_PATH=/path/to/Falcon-Perception
export RESULTS_DIR="$PWD/cinn-output/falcon_perception/run-001"
export TASK=infer
export GPU_ID=0
export PYTHON_BIN=python
export ITERATIONS=10
export WARMUP=3
bash tests/cinn/falcon_perception/run_model.sh
bash tests/cinn/falcon_perception/run_model_cinn.sh
```

`MODEL_PATH` 必须包含完整 Paddle 权重、转换清单、配置及 tokenizer 文件。
`IMAGE_PATH` 默认指向本目录 `assets/sample_four_cats.png`；`MAX_NEW_TOKENS` 默认 64。
默认 FP32、关闭 TF32、预热 3 次、稳态计时 10 次。`GPU_ID` 可选，未指定时沿用
当前 `CUDA_VISIBLE_DEVICES`。不缩层，不修改权重，首次编译和预热不计入稳态耗时。

| 输出 | 路径（相对 RESULTS_DIR） |
| --- | --- |
| 动态图日志 | `scripts/infer_log/dy.log` |
| CINN 日志 | `scripts/infer_log/cinn.log` |
| 动态图耗时、精度与预测 | `dynamic-infer/summary.json`、`dynamic-infer/*-predictions.json` |
| CINN 耗时、精度与预测 | `cinn-infer/summary.json`、`cinn-infer/*-predictions.json` |

两种模式使用同一优化实现，仅切换 `backend=None` / `CINN`。每次运行均将四组输入
与原始动态图比对，检查 logits、生成 token、实例几何、掩码及恢复操作；日志末尾
须出现 `FINAL_SUCCESS`，所有精度项及 `restore_passed` 须为 `true`。
CINN 入口还要求日志出现 `Compiling subgraph with CINN backend`；动态图入口禁止
出现该标记。进程、精度或编译检查失败时返回非零退出码。已有结果不覆盖，重跑请换目录。
`TASK` 仅支持 `infer`，`train` / `all` 会被拒绝。

推荐性能对比使用同进程交错计时入口，以减少进程和执行顺序带来的偏差：

```bash
mkdir -p "$RESULTS_DIR/scripts/infer_log"
bash tests/cinn/falcon_perception/run_compare.sh \
  --model-dir "$MODEL_PATH" \
  --image tests/cinn/falcon_perception/assets/sample_four_cats.png \
  --output-dir "$RESULTS_DIR/compare-infer" --runs 10 --warmup 3 \
  > "$RESULTS_DIR/scripts/infer_log/compare.log" 2>&1
```

正式开关收益取 `compare-infer/summary.json` 的 `compiler_comparison`：
耗时降低比例 = `(1 - cinn_ms / dynamic_ms) × 100%`。
相对 `original_eager` 的收益包含代码优化，不计为单独 CINN 开关收益。
历史结果与编译范围见 [README.md](README.md)。
