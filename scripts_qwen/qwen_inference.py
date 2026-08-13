"""
Zero-shot inference with Qwen2.5-VL on EarthDial-Mini test set.

Loads the model with tensor parallelism across available GPUs,
runs inference on the Qwen-formatted test JSONL, and writes
predictions with checkpointing.

Usage:
    python scripts/qwen_inference.py \
        --input track_a_mini/test_qwen_eval.jsonl \
        --output outputs/qwen_eval/predictions.jsonl \
        --model Qwen/Qwen2.5-VL-7B-Instruct \
        --batch_size 4 \
        --checkpoint_every 200
"""

import argparse
import json
import os
import time
from typing import List, Dict, Optional

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


def load_model(model_name: str):
    print(f"  [MODEL] Downloading/loading weights for {model_name}...")
    print(f"  [MODEL] dtype=bfloat16, device_map=auto, attn=sdpa")
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    print(f"  [MODEL] Weights loaded in {time.time()-t0:.1f}s")
    print(f"  [MODEL] Loading processor...")
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"
    print(f"  [MODEL] Total load time: {time.time()-t0:.1f}s")
    print(f"  [MODEL] Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'N/A'}")
    return model, processor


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
    processor,
    records: List[Dict],
    output_path: str,
    batch_size: int,
    checkpoint_every: int,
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

    with open(output_path, mode) as fout:
        for batch_start in range(0, len(records), batch_size):
            batch_num = batch_start // batch_size + 1
            batch = records[batch_start : batch_start + batch_size]

            texts = []
            image_inputs_list = []
            video_inputs_list = []
            for rec in batch:
                messages = rec["messages"]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                texts.append(text)
                img_in, vid_in = process_vision_info(messages)
                image_inputs_list.append(img_in)
                video_inputs_list.append(vid_in)

            flat_images = []
            for imgs in image_inputs_list:
                if imgs:
                    flat_images.extend(imgs)

            flat_videos = []
            for vids in video_inputs_list:
                if vids:
                    flat_videos.extend(vids)

            inputs = processor(
                text=texts,
                images=flat_images if flat_images else None,
                videos=flat_videos if flat_videos else None,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=None,
                    do_sample=False,
                )

            input_lens = [ids.shape[0] for ids in inputs.input_ids]
            for i, rec in enumerate(batch):
                out_ids = generated_ids[i][input_lens[i] :]
                prediction = processor.decode(
                    out_ids, skip_special_tokens=True
                ).strip()

                result = {
                    "prediction": prediction,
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
            # Show a sample prediction every 10 batches
            if batch_num % 10 == 1:
                sample_pred = result.get('prediction', '')[:80]
                sample_ref = result.get('reference_answer', '')[:80]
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
    parser.add_argument(
        "--model", default="Qwen/Qwen2.5-VL-7B-Instruct"
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--checkpoint_every", type=int, default=200)
    args = parser.parse_args()

    print("="*60)
    print("  QWEN2.5-VL ZERO-SHOT INFERENCE")
    print("="*60)
    print(f"  Model:      {args.model}")
    print(f"  Input:      {args.input}")
    print(f"  Output:     {args.output}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Checkpoint: every {args.checkpoint_every} examples")
    print()

    print(f"[1/3] Loading model {args.model} ...")
    model, processor = load_model(args.model)
    print(f"[1/3] ✅ Model ready — device={model.device}, dtype={model.dtype}")
    print(f"  GPUs in use: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.memory_allocated(i) / 1e9
        print(f"  GPU {i}: {mem:.1f} GB allocated")
    print()

    print(f"[2/3] Loading records from {args.input} ...")
    records = load_records(args.input)
    print(f"[2/3] ✅ Loaded {len(records)} records")
    # Show modality distribution
    from collections import Counter
    mod_counts = Counter(r.get('source_modality_tag', 'unknown') for r in records)
    for mod, cnt in sorted(mod_counts.items()):
        print(f"  {mod}: {cnt}")
    print()

    print(f"[3/3] Starting inference...")
    run_inference(
        model,
        processor,
        records,
        args.output,
        args.batch_size,
        args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
