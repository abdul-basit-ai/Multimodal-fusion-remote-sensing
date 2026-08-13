"""
Test 2 — Counterfactual swap generation (Qwen).

Reads the already-prepared ablation_full.jsonl (messages format with resolved URIs).
For image swaps: swaps one image URI from a different example of the same modality.
For metadata swaps: corrupts one metadata field in the question text.

Caps at 150 examples per bucket-task combo.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def classify_task(q):
    q = q.lower()
    if "classify" in q or "classes:" in q:
        return "classification"
    if "where" in q or "location" in q or "located" in q or "lower/center/upper" in q:
        return "localization"
    if any(k in q for k in ["describe", "what can you tell", "caption", "summarize",
                             "what is shown", "what does this", "based on the satellite"]):
        return "captioning"
    return "vqa"


def get_image_uris(record):
    uris = []
    for msg in record.get("messages", []):
        if msg.get("role") != "user":
            continue
        for item in msg.get("content", []):
            if item.get("type") == "image":
                uris.append(item["image"])
    return uris


def set_image_uri(record, index, new_uri):
    img_idx = 0
    for msg in record.get("messages", []):
        if msg.get("role") != "user":
            continue
        for item in msg.get("content", []):
            if item.get("type") == "image":
                if img_idx == index:
                    item["image"] = new_uri
                    return
                img_idx += 1


def get_text_content(record):
    for msg in record.get("messages", []):
        if msg.get("role") != "user":
            continue
        for item in msg.get("content", []):
            if item.get("type") == "text":
                return item["text"]
    return ""


def set_text_content(record, new_text):
    for msg in record.get("messages", []):
        if msg.get("role") != "user":
            continue
        for item in msg.get("content", []):
            if item.get("type") == "text":
                item["text"] = new_text
                return


def corrupt_metadata_in_text(text, rng):
    corruptions = {
        "Sensor": ["Sentinel-1", "Sentinel-2", "Landsat-8", "NAIP", "WorldView-3"],
        "Date": ["2015-01-15", "2020-07-30", "2018-11-01", "2023-03-22"],
        "Location": ["Arctic tundra", "Sahara desert", "Amazon rainforest", "Tokyo urban"],
    }
    field = rng.choice(list(corruptions.keys()))
    pattern = rf"{field}: [^.]+\."
    match = re.search(pattern, text)
    if match:
        replacement = f"{field}: {rng.choice(corruptions[field])}."
        return re.sub(pattern, replacement, text, count=1)
    fake = f"{field}: {rng.choice(corruptions[field])}. "
    return fake + text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/ablation_qwen/ablation_full.jsonl",
                        help="Already-prepared ablation_full.jsonl with resolved URIs")
    parser.add_argument("--output_dir", default="outputs/ablation_qwen")
    parser.add_argument("--cap", type=int, default=150)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading records from {args.input}...", flush=True)
    records = [json.loads(l) for l in open(args.input) if l.strip()]
    print(f"  Loaded {len(records)} records", flush=True)

    bucket_task_counts = Counter()
    capped_records = []
    for r in records:
        key = (r.get("source_modality_tag", ""), classify_task(r.get("question", "")))
        if bucket_task_counts[key] < args.cap:
            capped_records.append(r)
            bucket_task_counts[key] += 1
    print(f"  Capped to {len(capped_records)} records (max {args.cap}/bucket-task)", flush=True)

    rng = random.Random(42)
    by_mod_idx = defaultdict(list)
    for idx, r in enumerate(capped_records):
        by_mod_idx[r.get("source_modality_tag", "")].append(idx)

    for swap_type in ["image", "metadata"]:
        print(f"\n  Building {swap_type} swaps...", flush=True)
        swapped = []
        for i, r in enumerate(capped_records):
            mod = r.get("source_modality_tag", "")
            pool_idx = by_mod_idx[mod]
            di = rng.choice(pool_idx)
            attempts = 0
            while di == i and len(pool_idx) > 1 and attempts < 20:
                di = rng.choice(pool_idx)
                attempts += 1
            donor = capped_records[di]

            rec_copy = json.loads(json.dumps(r))

            if swap_type == "image":
                donor_uris = get_image_uris(donor)
                my_uris = get_image_uris(rec_copy)
                if donor_uris and my_uris:
                    if mod == "rgb_sar_paired" and len(my_uris) >= 2 and len(donor_uris) >= 2:
                        idx = 0 if rng.random() < 0.5 else 1
                        set_image_uri(rec_copy, idx, donor_uris[idx])
                    else:
                        set_image_uri(rec_copy, 0, donor_uris[0])

            elif swap_type == "metadata":
                text = get_text_content(rec_copy)
                new_text = corrupt_metadata_in_text(text, rng)
                set_text_content(rec_copy, new_text)

            rec_copy["original_example_id"] = r.get("example_id", "")
            rec_copy["swap_type"] = swap_type
            swapped.append(rec_copy)

            if (i + 1) % 200 == 0:
                print(f"    {i+1}/{len(capped_records)} swaps built", flush=True)

        out_path = out / f"counterfactual_{swap_type}.jsonl"
        with open(out_path, "w") as f:
            for r in swapped:
                f.write(json.dumps(r) + "\n")
        print(f"  {swap_type}: {len(swapped)} examples -> {out_path}", flush=True)

    print("\nDone. Counterfactual files ready.", flush=True)


if __name__ == "__main__":
    main()
