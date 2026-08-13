"""
Run inference for all ablation conditions across all checkpoints.

Loads a model once, then runs inference on each condition JSONL sequentially.
Supports both zero-shot (base model) and LoRA adapter checkpoints.

Usage:
    # Zero-shot
    python scripts_ablation_qwen/run_ablation_inference.py \
        --checkpoint_name zero_shot --input_dir outputs/ablation_qwen

    # LoRA
    python scripts_ablation_qwen/run_ablation_inference.py \
        --checkpoint_name v1 --adapter outputs/lora_v1/final_adapter \
        --input_dir outputs/ablation_qwen
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

CONDITIONS = ["full", "no_metadata", "no_image", "no_optical", "no_sar"]


def load_base_model(model_name: str):
    print(f"  Loading base model: {model_name}")
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"
    print(f"  Model loaded in {time.time() - t0:.1f}s")
    return model, processor


def load_lora_model(adapter_path: str):
    from peft import PeftModel
    config_path = Path(adapter_path) / "adapter_config.json"
    with open(config_path) as f:
        base_name = json.load(f)["base_model_name_or_path"]
    print(f"  Loading base: {base_name} + adapter: {adapter_path}")
    t0 = time.time()
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_name, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    processor = AutoProcessor.from_pretrained(adapter_path)
    processor.tokenizer.padding_side = "left"
    print(f"  Model loaded in {time.time() - t0:.1f}s")
    return model, processor


def run_inference_on_file(model, processor, input_path, output_path, batch_size=2):
    print(f"    Loading {input_path}...", flush=True)
    records = [json.loads(l) for l in open(input_path) if l.strip()]
    print(f"    {len(records)} records loaded.", flush=True)
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    if Path(output_path).exists():
        done = sum(1 for l in open(output_path) if l.strip())
    if done >= len(records):
        print(f"    Already complete: {done}/{len(records)}", flush=True)
        return
    if done > 0:
        print(f"    Resuming from {done}/{len(records)}", flush=True)
    records = records[done:]

    mode = "a" if done > 0 else "w"
    t0 = time.time()
    total = done + len(records)
    print(f"    Starting inference: {total} examples, batch_size={batch_size}", flush=True)

    with open(output_path, mode) as fout:
        for batch_start in range(0, len(records), batch_size):
            batch = records[batch_start:batch_start + batch_size]

            texts = []
            flat_images = []
            for rec in batch:
                msgs = rec["messages"]
                text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                texts.append(text)
                imgs, _ = process_vision_info(msgs)
                if imgs:
                    flat_images.extend(imgs)

            inputs = processor(
                text=texts,
                images=flat_images if flat_images else None,
                padding=True, return_tensors="pt",
            )
            device = next(model.parameters()).device
            inputs = inputs.to(device)

            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)

            input_lens = [ids.shape[0] for ids in inputs["input_ids"]]
            for i, rec in enumerate(batch):
                out_ids = gen_ids[i][input_lens[i]:]
                prediction = processor.decode(out_ids, skip_special_tokens=True).strip()
                result = {
                    "example_id": rec.get("example_id", ""),
                    "prediction": prediction,
                    "reference_answer": rec.get("reference_answer", ""),
                    "source_modality_tag": rec.get("source_modality_tag", ""),
                    "question": rec.get("question", ""),
                    "n_images": rec.get("n_images", 0),
                }
                fout.write(json.dumps(result) + "\n")

            cur = done + batch_start + len(batch)
            elapsed = time.time() - t0
            rate = (batch_start + len(batch)) / elapsed if elapsed > 0 else 0
            remaining = (total - cur) / rate / 60 if rate > 0 else 0
            if (batch_start // batch_size) % 10 == 0:
                print(f"    {cur}/{total} ({cur/total*100:.0f}%) | "
                      f"{rate:.1f} ex/s | ETA {remaining:.1f}m", flush=True)

            if (batch_start + len(batch)) % 100 < batch_size:
                fout.flush()

    print(f"    Done: {total} examples in {(time.time()-t0)/60:.1f}m", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_name", required=True,
                        help="Name for this checkpoint (zero_shot, v1, v2, v3, v4)")
    parser.add_argument("--adapter", default=None,
                        help="Path to LoRA adapter dir (omit for zero-shot)")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--input_dir", default="outputs/ablation_qwen")
    parser.add_argument("--output_dir", default="outputs/ablation_qwen")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--single_input", default=None,
                        help="Run on a single JSONL file instead of all conditions")
    parser.add_argument("--single_output", default=None,
                        help="Output path for --single_input mode")
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print(f"  ABLATION INFERENCE — {args.checkpoint_name}", flush=True)
    print("=" * 60, flush=True)

    print(f"  Loading model...", flush=True)
    if args.adapter:
        model, processor = load_lora_model(args.adapter)
    else:
        model, processor = load_base_model(args.base_model)
    print(f"  Model ready.", flush=True)

    if args.single_input:
        print(f"\n  [{args.checkpoint_name}] Single file: {args.single_input}", flush=True)
        print(f"    Output: {args.single_output}", flush=True)
        run_inference_on_file(model, processor, args.single_input, args.single_output, args.batch_size)
    else:
        for cond in CONDITIONS:
            input_path = Path(args.input_dir) / f"ablation_{cond}.jsonl"
            if not input_path.exists():
                print(f"  Skipping {cond}: {input_path} not found", flush=True)
                continue
            output_path = Path(args.output_dir) / args.checkpoint_name / f"preds_{cond}.jsonl"
            print(f"\n  [{args.checkpoint_name}] Condition: {cond}", flush=True)
            print(f"    Input:  {input_path}", flush=True)
            print(f"    Output: {output_path}", flush=True)
            run_inference_on_file(model, processor, str(input_path), str(output_path), args.batch_size)

    print(f"\nAll done for {args.checkpoint_name}.", flush=True)


if __name__ == "__main__":
    main()
