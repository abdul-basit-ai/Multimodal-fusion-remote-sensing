"""
Inference for LoRA-adapted InternVL3.5-8B checkpoints on EarthDial-Mini test sets.

Loads the base model plus a PEFT adapter directory, runs inference on a
Qwen-converter-format JSONL, and writes predictions with checkpointing.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from internvl_common import (
    MODEL_ID,
    SYSTEM_MESSAGE,
    build_multi_image_question,
    extract_images_and_question,
    load_image_tiles,
)


def load_model(adapter_path: str):
    adapter_config_path = Path(adapter_path) / "adapter_config.json"
    if not adapter_config_path.exists():
        raise FileNotFoundError(f"No adapter_config.json found in {adapter_path}")

    with open(adapter_config_path) as f:
        adapter_meta = json.load(f)
    base_model_name = adapter_meta["base_model_name_or_path"]

    print(f"  [MODEL] Loading base model: {base_model_name}")
    print(f"  [MODEL] Loading adapter: {adapter_path}")
    t0 = time.time()

    base_model = AutoModel.from_pretrained(
        base_model_name,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path).eval().cuda()
    model.system_message = SYSTEM_MESSAGE

    print(f"  [MODEL] Weights loaded in {time.time() - t0:.1f}s")
    print("  [MODEL] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True, use_fast=False)
    print(f"  [MODEL] Total load time: {time.time() - t0:.1f}s")
    return model, tokenizer, base_model_name


def load_records(path: str) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_checkpoint(checkpoint_path: str) -> int:
    if not os.path.exists(checkpoint_path):
        return 0
    count = 0
    with open(checkpoint_path) as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def run_inference(
    model,
    tokenizer,
    records: List[Dict],
    output_path: str,
    batch_size: int,
    checkpoint_every: int,
    max_tiles: int = 6,
):
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    done = load_checkpoint(output_path)
    if done > 0:
        print(f"Resuming from checkpoint: {done}/{len(records)} already done")
    records = records[done:]

    mode = "a" if done > 0 else "w"
    total = done + len(records)
    n_batches = (len(records) + batch_size - 1) // batch_size
    t0 = time.time()
    print(f"  [INFERENCE] Starting: {total} examples, {n_batches} batches of {batch_size}")
    print(f"  [INFERENCE] Checkpointing every {checkpoint_every} examples")
    print(f"  [INFERENCE] Output: {output_path}")
    print()

    generation_config = dict(max_new_tokens=512, do_sample=False)

    with open(output_path, mode) as fout:
        for batch_start in range(0, len(records), batch_size):
            batch_num = batch_start // batch_size + 1
            batch = records[batch_start : batch_start + batch_size]

            result = None
            for rec in batch:
                image_paths, question = extract_images_and_question(rec["messages"])
                tiles_list = [load_image_tiles(p, max_num=max_tiles) for p in image_paths]
                num_patches_list = [t.shape[0] for t in tiles_list]
                pixel_values = (
                    torch.cat(tiles_list, dim=0).to(torch.bfloat16).cuda() if tiles_list else None
                )
                prefixed_question = build_multi_image_question(question, num_patches_list)

                with torch.no_grad():
                    prediction = model.chat(
                        tokenizer,
                        pixel_values,
                        prefixed_question,
                        generation_config,
                        num_patches_list=num_patches_list or None,
                    )

                result = {
                    "prediction": prediction.strip(),
                    "reference_answer": rec.get("reference_answer", ""),
                    "source_modality_tag": rec.get("source_modality_tag", ""),
                    "n_images": rec.get("n_images", 0),
                }
                fout.write(json.dumps(result) + "\n")

            cur = done + batch_start + len(batch)
            elapsed = time.time() - t0
            rate = (batch_start + len(batch)) / elapsed if elapsed > 0 else 0
            remaining = (total - cur) / rate if rate > 0 else 0
            pct = cur / total * 100
            print(
                f"  [BATCH {batch_num}/{n_batches}] {cur}/{total} ({pct:.0f}%) | "
                f"{rate:.1f} ex/s | elapsed {elapsed/60:.1f}m | ETA {remaining/60:.1f}m"
            )
            if batch_num % 10 == 1 and result is not None:
                sample_pred = result.get("prediction", "")[:80]
                sample_ref = result.get("reference_answer", "")[:80]
                print(f"    sample pred: {sample_pred}")
                print(f"    sample ref:  {sample_ref}")

            if (batch_start + len(batch)) % checkpoint_every < batch_size:
                fout.flush()
                print(f"  [CHECKPOINT] Flushed at {cur} examples")

    elapsed = time.time() - t0
    print(f"\nInference done: {total} examples in {elapsed/60:.1f} minutes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--checkpoint_every", type=int, default=200)
    parser.add_argument("--max_tiles", type=int, default=6)
    args = parser.parse_args()

    print("=" * 60)
    print("  INTERNVL3.5-8B LORA INFERENCE")
    print("=" * 60)
    print(f"  Adapter:    {args.adapter}")
    print(f"  Input:      {args.input}")
    print(f"  Output:     {args.output}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Checkpoint: every {args.checkpoint_every} examples")
    print()

    print(f"[1/3] Loading adapter {args.adapter} ...")
    model, tokenizer, base_model_name = load_model(args.adapter)
    print(f"[1/3] ✅ Adapter ready on base model {base_model_name}")
    print(f"  Device={model.device}, dtype={model.dtype}")
    print(f"  GPUs in use: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.memory_allocated(i) / 1e9
        print(f"  GPU {i}: {mem:.1f} GB allocated")
    print()

    print(f"[2/3] Loading records from {args.input} ...")
    records = load_records(args.input)
    print(f"[2/3] ✅ Loaded {len(records)} records")
    from collections import Counter
    mod_counts = Counter(r.get("source_modality_tag", "unknown") for r in records)
    for mod, cnt in sorted(mod_counts.items()):
        print(f"  {mod}: {cnt}")
    print()

    print("[3/3] Starting inference...")
    run_inference(model, tokenizer, records, args.output, args.batch_size, args.checkpoint_every, args.max_tiles)


if __name__ == "__main__":
    main()
