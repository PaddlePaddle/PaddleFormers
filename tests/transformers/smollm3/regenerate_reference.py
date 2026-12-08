# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regenerate offline golden outputs using ONLY the Transformers environment.

Run with PYTHONPATH pointing at this checkout. PyTorch + Transformers are needed
only for regeneration; the Paddle unit tests read the checked-in JSON directly.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import SmolLM3Config, SmolLM3ForCausalLM

from tests.transformers.smollm3.reference import reference_weights, weights_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "fixtures/smollm3/tiny_model_reference.json",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = dict(
        vocab_size=99,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rope_theta=5e6,
        rms_norm_eps=1e-6,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
        attention_bias=False,
        mlp_bias=False,
        attention_dropout=0.0,
    )
    seed = 23
    weights = reference_weights(config, seed)
    values = {
        "scope": "eight-layer model unit-test reference",
        "config": config,
        "weight_seed": seed,
        "weight_recipe": "tests.transformers.smollm3.reference.reference_weights",
        "weights_sha256": weights_sha256(weights),
        "input_ids": [[1, 5, 8, 12, 23, 9], [1, 4, 15, 6, 7, 13]],
        "position_ids": [[0, 1, 8, 21, 34, 55], [0, 2, 9, 22, 35, 56]],
        "generation_position_ids": "default contiguous positions",
        "prefill_length": 4,
        "provenance": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "device": str(torch.cuda.get_device_name(args.device)),
            "attention": "eager",
            "cuda_matmul_allow_tf32": False,
        },
        "reference": {},
    }
    for dtype in ("float32", "bfloat16"):
        model = SmolLM3ForCausalLM(SmolLM3Config(**config, _attn_implementation="eager")).eval()
        if set(dict(model.named_parameters())) != set(weights):
            raise AssertionError("Unexpected Transformers parameter names")
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(torch.from_numpy(weights[name]))
        model.to(device=args.device, dtype=getattr(torch, dtype))
        ids = torch.tensor(values["input_ids"], device=args.device)
        positions = torch.tensor(values["position_ids"], device=args.device)
        with torch.no_grad():
            full = model(ids, position_ids=positions, use_cache=False).logits.float().cpu().tolist()
            prefill = model(
                ids[:, : values["prefill_length"]],
                position_ids=positions[:, : values["prefill_length"]],
                use_cache=True,
            )
            cached = (
                model(
                    ids[:, values["prefill_length"] :],
                    position_ids=positions[:, values["prefill_length"] :],
                    past_key_values=prefill.past_key_values,
                    use_cache=True,
                )
                .logits.float()
                .cpu()
                .tolist()
            )
            generated = {}
            for cache in (False, True):
                result = (
                    model.generate(
                        ids,
                        attention_mask=torch.ones_like(ids),
                        max_new_tokens=10,
                        do_sample=False,
                        use_cache=cache,
                        eos_token_id=None,
                        pad_token_id=config["pad_token_id"],
                        temperature=1.0,
                        top_p=1.0,
                    )[:, ids.shape[1] :]
                    .cpu()
                    .tolist()
                )
                generated[str(cache)] = result
            if generated["False"] != generated["True"]:
                raise AssertionError("Reference cache changes greedy token IDs")
        values["reference"][dtype] = {"logits": full, "cached_logits": cached, "generated": generated}
        del model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(values, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "weights_sha256": values["weights_sha256"],
                "provenance": values["provenance"],
                "generated": {dtype: reference["generated"] for dtype, reference in values["reference"].items()},
            }
        )
    )


if __name__ == "__main__":
    main()
