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

"""Full-model GSM8K 300-step dynamic/CINN comparison with Stage 3.

Run each mode in a separate distributed job.  Every rank uses the same
precomputed index schedule for reproducibility, but rank-specific samples.
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import paddle
import paddle.distributed as dist
import pyarrow.parquet as pq
from paddle.distributed.sharding import group_sharded_parallel
from transformers import AutoTokenizer

from paddleformers.transformers import MiniCPM3Config, MiniCPM3ForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--native-paddle", action="store_true", help="Load native pdparams with convert_from_hf=False")
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--mode", choices=["dynamic", "cinn"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--fast-exit-after-barrier", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.grad_accumulation, args.max_seq_len) < 1:
        parser.error("Step counts and sequence length must be positive")

    dist.init_parallel_env()
    rank, world_size = dist.get_rank(), dist.get_world_size()
    paddle.seed(args.seed)
    np.random.seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    rows = pq.read_table(args.parquet, columns=["question", "answer"]).to_pylist()
    examples = []
    for row in rows:
        source = tokenizer.encode("Question: " + row["question"] + "\nAnswer: ", add_special_tokens=True)
        target = tokenizer.encode(row["answer"] + tokenizer.eos_token, add_special_tokens=False)
        ids = (source + target)[: args.max_seq_len]
        labels = ([-100] * len(source) + target)[: args.max_seq_len]
        if len(ids) > 1 and any(x != -100 for x in labels[1:]):
            bucket = ((len(ids) + 127) // 128) * 128
            ids += [tokenizer.eos_token_id] * (bucket - len(ids))
            labels += [-100] * (bucket - len(labels))
            examples.append((ids, labels))
    schedule = np.random.default_rng(args.seed).integers(
        0, len(examples), size=(args.steps, args.grad_accumulation, world_size)
    )
    schedule_hash = hashlib.sha256(schedule.tobytes()).hexdigest()

    config = MiniCPM3Config.from_pretrained(args.model_dir)
    config._attn_implementation = "eager"
    config.use_cache = False
    model = MiniCPM3ForCausalLM.from_pretrained(
        args.model_dir,
        config=config,
        convert_from_hf=not args.native_paddle,
        load_checkpoint_format="legacy",
        dtype="bfloat16",
    )
    model.train()
    decay = paddle.optimizer.lr.PolynomialDecay(learning_rate=1e-5, decay_steps=args.steps, end_lr=0.0, power=1.0)
    scheduler = paddle.optimizer.lr.LinearWarmup(decay, warmup_steps=20, start_lr=0.0, end_lr=1e-5)
    optimizer = paddle.optimizer.AdamW(
        learning_rate=scheduler,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.0,
        parameters=model.parameters(),
        multi_precision=True,
    )
    if args.mode == "cinn":
        model = paddle.jit.to_static(model, backend="CINN")
    model, optimizer, _ = group_sharded_parallel(model, optimizer, level="p_g_os")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{args.mode}_rank{rank}.jsonl"
    durations, losses = [], []
    with path.open("w") as f:
        f.write(
            json.dumps(
                {
                    "kind": "metadata",
                    "mode": args.mode,
                    "rank": rank,
                    "world_size": world_size,
                    "model_layers": config.num_hidden_layers,
                    "steps": args.steps,
                    "grad_accumulation": args.grad_accumulation,
                    "per_device_batch_size": 1,
                    "global_batch_size": world_size * args.grad_accumulation,
                    "max_seq_len": args.max_seq_len,
                    "padding_bucket": 128,
                    "dtype": "bfloat16",
                    "seed": args.seed,
                    "dataset_rows": len(rows),
                    "sample_schedule_sha256": schedule_hash,
                }
            )
            + "\n"
        )
        f.flush()
        for step in range(args.steps):
            start = time.perf_counter()
            micro_losses = []
            for micro in range(args.grad_accumulation):
                ids, labels = examples[int(schedule[step, micro, rank])]
                input_ids = paddle.to_tensor([ids], dtype="int64")
                target_ids = paddle.to_tensor([labels], dtype="int64")
                loss = model(input_ids=input_ids, labels=target_ids, use_cache=False, return_dict=False)[0]
                (loss / args.grad_accumulation).backward()
                micro_losses.append(float(loss))
            optimizer.step()
            optimizer.clear_grad()
            scheduler.step()
            paddle.device.synchronize()
            elapsed = time.perf_counter() - start
            mean_loss = float(np.mean(micro_losses))
            durations.append(elapsed)
            losses.append(mean_loss)
            f.write(
                json.dumps(
                    {
                        "step": step + 1,
                        "loss": mean_loss,
                        "seconds": elapsed,
                        "micro_losses": micro_losses,
                        "learning_rate_after_step": float(scheduler.get_lr()),
                    }
                )
                + "\n"
            )
            f.flush()
            if rank == 0 and ((step + 1) % 10 == 0 or step == 0):
                print("TRAIN_PROGRESS", args.mode, step + 1, mean_loss, elapsed, flush=True)
    if rank == 0:
        steady = durations[20:]
        print(
            "TRAIN_SUMMARY",
            json.dumps(
                {
                    "mode": args.mode,
                    "steps": len(losses),
                    "all_finite": bool(np.isfinite(losses).all()),
                    "median_step_ms_after_20": statistics.median(steady) * 1000 if steady else None,
                    "global_fps_after_20": world_size * args.grad_accumulation / statistics.median(steady)
                    if steady
                    else None,
                    "last_30_mean_loss_rank0": float(np.mean(losses[-30:])),
                    "output_dir": str(output_dir),
                }
            ),
            flush=True,
        )
    dist.barrier()
    print("COMPUTE_COMPLETE", rank, args.mode, flush=True)
    if args.fast_exit_after_barrier:
        os._exit(0)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
