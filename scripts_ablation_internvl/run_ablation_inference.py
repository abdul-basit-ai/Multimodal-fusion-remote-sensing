"""
Run InternVL3.5-8B inference for all ablation conditions.

Loads model once, runs inference on each condition JSONL sequentially.
Supports both zero-shot (base model) and LoRA adapter checkpoints.

Uses model.chat() API — examples processed one at a time (InternVL's chat()
handles one multi-image prompt per call).

Usage:
    # Zero-shot
    python scripts_ablation_internvl/run_ablation_inference.py \
        --checkpoint_name zero_shot --input_dir outputs/ablation_internvl

    # LoRA
    python scripts_ablation_internvl/run_ablation_inference.py \
        --checkpoint_name v1 --adapter outputs/internvl_lora_v1/final_adapter \
        --input_dir outputs/ablation_internvl
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts_internvl"))
from internvl_common import (
    MODEL_ID,
    SYSTEM_MESSAGE,
    IMAGE_KEY_ORDER,
    build_multi_image_question,
    load_image_tiles,
)

CONDITIONS = ["full", "no_metadata", "no_image", "no_optical", "no_sar"]


def _metadata_prefix(metadata):
    if not metadata:
        return ""
    parts = []
    if metadata.get("sensor"):
        parts.append(f"Sensor: {metadata['sensor']}")
    if metadata.get("resolution_m") is not None:
        parts.append(f"Resolution: {metadata['resolution_m']}m/pixel")
    if metadata.get("location"):
        parts.append(f"Location: {metadata['location']}")
    if metadata.get("date"):
        parts.append(f"Date: {metadata['date']}")
    known = {"sensor", "resolution_m", "location", "date"}
    junk = {"tile", "naip_turn", "pair_index", "__key__", "origin"}
    for k, v in metadata.items():
        if k not in known and k not in junk and v is not None:
            parts.append(f"{k}: {v}")
    return (". ".join(parts) + ". ") if parts else ""


def load_base_model(model_name: str):
    print(f"  Loading base model: {model_name}")
    t0 = time.time()
    model = AutoModel.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval().cuda()
    model.system_message = SYSTEM_MESSAGE
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, use_fast=False,
    )
    print(f"  Model loaded in {time.time() - t0:.1f}s")
    return model, tokenizer


def load_lora_model(adapter_path: str):
    from peft import PeftModel
    config_path = Path(adapter_path) / "adapter_config.json"
    with open(config_path) as f:
        base_name = json.load(f)["base_model_name_or_path"]
    print(f"  Loading base: {base_name} + adapter: {adapter_path}")
    t0 = time.time()
    base = AutoModel.from_pretrained(
        base_name,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path).eval().cuda()
    model.system_message = SYSTEM_MESSAGE
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path, trust_remote_code=True, use_fast=False,
    )
    print(f"  Model loaded in {time.time() - t0:.1f}s")
    return model, tokenizer


def run_inference_on_file(model, tokenizer, input_path, output_path, max_tiles=6):
    records = [json.loads(l) for l in open(input_path) if l.strip()]
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    if Path(output_path).exists():
        done = sum(1 for l in open(output_path) if l.strip())
    if done >= len(records):
        print(f"    Already complete: {done}/{len(records)}")
        return
    if done > 0:
        print(f"    Resuming from {done}/{len(records)}")
    records = records[done:]

    mode = "a" if done > 0 else "w"
    t0 = time.time()
    total = done + len(records)

    generation_config = dict(max_new_tokens=512, do_sample=False)

    with open(output_path, mode) as fout:
        for i, rec in enumerate(records):
            image_paths = rec.get("image_paths", {})
            question = rec.get("question", "")
            metadata = rec.get("metadata", {})

            prefix = _metadata_prefix(metadata)
            full_question = f"{prefix}{question}".strip()

            tiles_list = []
            for key in IMAGE_KEY_ORDER:
                p = image_paths.get(key)
                if p:
                    tiles_list.append(load_image_tiles(p, max_num=max_tiles))

            num_patches_list = [t.shape[0] for t in tiles_list]
            pixel_values = (
                torch.cat(tiles_list, dim=0).to(torch.bfloat16).cuda() if tiles_list else None
            )
            prefixed_question = build_multi_image_question(full_question, num_patches_list)

            with torch.no_grad():
                prediction = model.chat(
                    tokenizer,
                    pixel_values,
                    prefixed_question,
                    generation_config,
                    num_patches_list=num_patches_list or None,
                )

            result = {
                "example_id": rec.get("example_id", ""),
                "prediction": prediction.strip(),
                "reference_answer": rec.get("reference_answer", rec.get("answer", "")),
                "source_modality_tag": rec.get("source_modality_tag", ""),
                "question": question,
                "n_images": rec.get("n_images", 0),
            }
            fout.write(json.dumps(result) + "\n")

            cur = done + i + 1
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            remaining = (total - cur) / rate / 60 if rate > 0 else 0
            if i % 10 == 0:
                print(f"    {cur}/{total} ({cur/total*100:.0f}%) | "
                      f"{rate:.1f} ex/s | ETA {remaining:.1f}m", flush=True)

            if (i + 1) % 100 == 0:
                fout.flush()

    print(f"    Done: {total} examples in {(time.time()-t0)/60:.1f}m", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_name", required=True,
                        help="Name for this checkpoint (zero_shot, v1, v2, v3)")
    parser.add_argument("--adapter", default=None,
                        help="Path to LoRA adapter dir (omit for zero-shot)")
    parser.add_argument("--base_model", default=MODEL_ID)
    parser.add_argument("--input_dir", default="outputs/ablation_internvl")
    parser.add_argument("--output_dir", default="outputs/ablation_internvl")
    parser.add_argument("--max_tiles", type=int, default=6)
    parser.add_argument("--single_input", default=None,
                        help="Run on a single JSONL file instead of all conditions")
    parser.add_argument("--single_output", default=None,
                        help="Output path for --single_input mode")
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print(f"  INTERNVL ABLATION INFERENCE — {args.checkpoint_name}", flush=True)
    print("=" * 60, flush=True)

    print(f"  Loading model...", flush=True)
    if args.adapter:
        model, tokenizer = load_lora_model(args.adapter)
    else:
        model, tokenizer = load_base_model(args.base_model)
    print(f"  Model ready.", flush=True)

    if args.single_input:
        print(f"\n  [{args.checkpoint_name}] Single file: {args.single_input}", flush=True)
        print(f"    Output: {args.single_output}", flush=True)
        run_inference_on_file(model, tokenizer, args.single_input, args.single_output, args.max_tiles)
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
            run_inference_on_file(model, tokenizer, str(input_path), str(output_path), args.max_tiles)

    print(f"\nAll done for {args.checkpoint_name}.", flush=True)


if __name__ == "__main__":
    main()
