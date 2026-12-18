# SmolLM3 test fixtures

- `chat_template.jinja`: official template from `HuggingFaceTB/SmolLM3-3B`, revision `a07cc9a04f16550a088caea529712d1d335b0ac1` (Apache-2.0). Trailing whitespace on empty lines is normalized.
- `bf16_softmax.json`: fixed attention scores and expected BF16 probabilities for a softmax rounding boundary.
- `tiny_model_reference.json`: Transformers FP32/BF16 outputs for an eight-layer model with two NoPE layers. The tests check logits, incremental KV cache outputs and ten greedy tokens with and without caching. Forward inputs include non-contiguous position IDs.

The NumPy weight recipe in `tests/transformers/smollm3/reference.py` reconstructs the model weights and verifies their SHA256. The tests run offline with Paddle and NumPy; PyTorch is needed only to regenerate the reference. BF16 tests require CUDA and temporarily enable `FLAGS_use_accuracy_compatible_kernel`, restoring the previous setting afterward.

To regenerate `tiny_model_reference.json`, use an independent PyTorch environment with the versions recorded in the fixture, from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 PYTHONPATH="$PWD" \
python tests/transformers/smollm3/regenerate_reference.py --device cuda:0
```
