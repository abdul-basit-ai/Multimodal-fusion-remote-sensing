"""
Test 3 — Attention flow tracing.

Logs attention mass from generated answer tokens back to each input token group:
optical image tokens, SAR image tokens, metadata text tokens, question text tokens.

Runs on paired examples only (where both image groups exist).
Capped at 300 examples total to keep runtime manageable.
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


def load_model(model_name=None, adapter=None):
    if adapter:
        from peft import PeftModel
        config_path = Path(adapter) / "adapter_config.json"
        with open(config_path) as f:
            base_name = json.load(f)["base_model_name_or_path"]
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_name, torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation="eager",
        )
        model = PeftModel.from_pretrained(base, adapter)
        processor = AutoProcessor.from_pretrained(adapter)
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation="eager",
        )
        processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"
    return model, processor


def get_token_group_ranges(input_ids, processor):
    tokens = processor.tokenizer.convert_ids_to_tokens(input_ids.tolist())
    groups = {"image_1": [], "image_2": [], "text": []}

    in_image = False
    image_count = 0
    for i, tok in enumerate(tokens):
        if "<|image_pad|>" in str(tok) or "<|vision_start|>" in str(tok):
            in_image = True
            if "<|vision_start|>" in str(tok):
                image_count += 1
        if in_image:
            key = f"image_{min(image_count, 2)}"
            groups[key].append(i)
        else:
            groups["text"].append(i)
        if "<|vision_end|>" in str(tok):
            in_image = False

    return groups


def compute_attention_mass(model, processor, record, device):
    msgs = record["messages"]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(msgs)

    inputs = processor(
        text=[text],
        images=imgs if imgs else None,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_attentions=True,
        )

    attentions = outputs.attentions
    last_layer_attn = attentions[-1]
    avg_heads = last_layer_attn.mean(dim=1)[0]

    input_ids = inputs["input_ids"][0]
    seq_len = input_ids.shape[0]
    groups = get_token_group_ranges(input_ids, processor)

    last_token_attn = avg_heads[-1, :seq_len]
    total = last_token_attn.sum().item()
    if total < 1e-10:
        return None

    result = {}
    for group_name, indices in groups.items():
        if indices:
            mass = last_token_attn[indices].sum().item() / total
            result[f"attn_{group_name}"] = round(mass, 6)
        else:
            result[f"attn_{group_name}"] = 0.0

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_name", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--input", default="outputs/ablation_qwen/ablation_full.jsonl")
    parser.add_argument("--output_dir", default="outputs/ablation_qwen")
    parser.add_argument("--cap", type=int, default=100)
    args = parser.parse_args()

    print(f"Test 3 — Attention tracing for {args.checkpoint_name}", flush=True)
    print(f"  Loading model...", flush=True)
    model, processor = load_model(args.base_model if not args.adapter else None, args.adapter)
    device = next(model.parameters()).device
    model.eval()

    records = [json.loads(l) for l in open(args.input) if l.strip()]
    paired = [r for r in records if r.get("source_modality_tag") == "rgb_sar_paired"]
    paired = paired[:args.cap]
    print(f"  Processing {len(paired)} paired examples (cap={args.cap})", flush=True)

    out_dir = Path(args.output_dir) / args.checkpoint_name
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    t0 = time.time()
    for i, rec in enumerate(paired):
        try:
            attn = compute_attention_mass(model, processor, rec, device)
        except Exception as e:
            print(f"    Error on {i}: {e}", flush=True)
            continue

        if attn is None:
            continue

        row = {
            "example_id": rec.get("example_id", ""),
            "checkpoint": args.checkpoint_name,
            **attn,
        }
        results.append(row)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"    {i+1}/{len(paired)} ({elapsed/60:.1f}m)", flush=True)

    with open(out_dir / "test3_attention.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    if results:
        avg_img1 = sum(r["attn_image_1"] for r in results) / len(results)
        avg_img2 = sum(r["attn_image_2"] for r in results) / len(results)
        avg_text = sum(r["attn_text"] for r in results) / len(results)

        bimodal_count = sum(
            1 for r in results
            if (r["attn_image_1"] > 0.6 and r["attn_image_2"] < 0.1) or
               (r["attn_image_2"] > 0.6 and r["attn_image_1"] < 0.1)
        )

        print(f"\n  {'='*50}")
        print(f"  TEST 3 — ATTENTION ({args.checkpoint_name})")
        print(f"  {'='*50}")
        print(f"  Avg attn image_1 (optical): {avg_img1:.4f}")
        print(f"  Avg attn image_2 (SAR):     {avg_img2:.4f}")
        print(f"  Avg attn text:              {avg_text:.4f}")
        print(f"  Bimodal collapse examples:  {bimodal_count}/{len(results)} "
              f"({bimodal_count/len(results)*100:.1f}%)")

        with open(out_dir / "test3_summary.json", "w") as f:
            json.dump({
                "checkpoint": args.checkpoint_name,
                "n": len(results),
                "avg_attn_image_1": avg_img1,
                "avg_attn_image_2": avg_img2,
                "avg_attn_text": avg_text,
                "bimodal_collapse_count": bimodal_count,
                "bimodal_collapse_rate": bimodal_count / len(results),
            }, f, indent=2)


if __name__ == "__main__":
    main()
