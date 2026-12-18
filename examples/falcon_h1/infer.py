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

import argparse

import paddle

from paddleformers.transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate a continuation with Falcon-H1.")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--device", default="gpu:0")
    args = parser.parse_args()
    paddle.set_device(args.device)
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, config=config, dtype=args.dtype).eval()
    inputs = tokenizer(args.prompt, return_tensors="pd")
    with paddle.no_grad():
        generated = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, decode_strategy="greedy_search", use_cache=True
        )[0]
    print(tokenizer.decode(generated[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
