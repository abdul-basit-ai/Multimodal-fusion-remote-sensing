"""
Test 3 — Attention flow tracing (InternVL3.5-8B).

Logs attention mass from generated answer tokens back to each input token group:
optical image tokens, SAR image tokens, metadata text tokens, question text tokens.

Runs on paired examples only (where both image groups exist).
Capped at 300 examples total.

InternVL uses <img><IMG_CONTEXT>*N</img> token expansion for each image, so we
detect image token groups via those markers.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts_internvl"))
from internvl_common import (
    MODEL_ID,
    SYSTEM_MESSAGE,
    IMAGE_KEY_ORDER,
    IMG_START_TOKEN,
    IMG_END_TOKEN,
    IMG_CONTEXT_TOKEN,
    build_multi_image_question,
    build_prompt_texts,
    expand_image_tokens,
    load_image_tiles,
)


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


def load_model(model_name=None, adapter=None):
    if adapter:
        from peft import PeftModel
        config_path = Path(adapter) / "adapter_config.json"
        with open(config_path) as f:
            base_name = json.load(f)["base_model_name_or_path"]
        base = AutoModel.from_pretrained(
            base_name,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, adapter).eval().cuda()
        model.system_message = SYSTEM_MESSAGE
        tokenizer = AutoTokenizer.from_pretrained(
            adapter, trust_remote_code=True, use_fast=False,
        )
    else:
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
    return model, tokenizer


def get_token_group_ranges(input_ids, tokenizer):
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    groups = {"image_1": [], "image_2": [], "text": []}

    img_ctx_str = IMG_CONTEXT_TOKEN
    img_start_str = IMG_START_TOKEN
    img_end_str = IMG_END_TOKEN

    in_image = False
    image_count = 0
    for i, tok in enumerate(tokens):
        tok_str = str(tok)
        if img_start_str in tok_str:
            in_image = True
            image_count += 1
        if in_image:
            key = f"image_{min(image_count, 2)}"
            groups[key].append(i)
        else:
            groups["text"].append(i)
        if img_end_str in tok_str:
            in_image = False

    return groups


def compute_attention_mass(model, tokenizer, rec, device, num_image_token):
    image_paths = rec.get("image_paths", {})
    question = rec.get("question", "")
    metadata = rec.get("metadata", {})

    prefix = _metadata_prefix(metadata)
    full_question = f"{prefix}{question}".strip()

    tiles_list = []
    for key in IMAGE_KEY_ORDER:
        p = image_paths.get(key)
        if p:
            tiles_list.append(load_image_tiles(p, max_num=6))

    num_patches_list = [t.shape[0] for t in tiles_list]
    pixel_values = (
        torch.cat(tiles_list, dim=0).to(torch.bfloat16).to(device) if tiles_list else None
    )

    prefixed_question = build_multi_image_question(full_question, num_patches_list)
    expanded_question = expand_image_tokens(prefixed_question, num_patches_list, num_image_token)
    prompt_text = build_prompt_texts(expanded_question, answer=None)

    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

    img_flags = torch.tensor([1] * pixel_values.shape[0]).to(device) if pixel_values is not None else None

    with torch.no_grad():
        outputs = model.language_model(
            input_ids=input_ids,
            output_attentions=True,
        )

    attentions = outputs.attentions
    last_layer_attn = attentions[-1]
    avg_heads = last_layer_attn.mean(dim=1)[0]

    seq_len = input_ids.shape[1]
    groups = get_token_group_ranges(input_ids[0], tokenizer)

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
    parser.add_argument("--base_model", default=MODEL_ID)
    parser.add_argument("--input", default="outputs/ablation_internvl/ablation_full.jsonl")
    parser.add_argument("--output_dir", default="outputs/ablation_internvl")
    parser.add_argument("--cap", type=int, default=100)
    args = parser.parse_args()

    print(f"Test 3 — Attention tracing for {args.checkpoint_name} (InternVL)", flush=True)
    print(f"  Loading model...", flush=True)
    model, tokenizer = load_model(args.base_model if not args.adapter else None, args.adapter)
    device = next(model.parameters()).device

    num_image_token = getattr(model, "num_image_token", 256)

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
            attn = compute_attention_mass(model, tokenizer, rec, device, num_image_token)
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
