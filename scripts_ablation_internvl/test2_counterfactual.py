"""
Test 2 — Counterfactual swap generation (InternVL).

Reads the already-prepared ablation_full.jsonl (with resolved image paths).
For image swaps: swaps one image path from a different example of the same modality.
For metadata swaps: corrupts one metadata field.

Caps at 150 examples per bucket-task combo.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_KEY_ORDER = ["optical", "sar", "optical_ms", "thermal", "temporal_before", "temporal_after"]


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


def build_swapped_records(records, swap_type="image"):
    rng = random.Random(42)
    by_mod_idx = defaultdict(list)
    for idx, r in enumerate(records):
        by_mod_idx[r.get("source_modality_tag", "")].append(idx)

    swapped = []
    for i, r in enumerate(records):
        mod = r.get("source_modality_tag", "")
        pool_idx = by_mod_idx[mod]
        di = rng.choice(pool_idx)
        attempts = 0
        while di == i and len(pool_idx) > 1 and attempts < 20:
            di = rng.choice(pool_idx)
            attempts += 1
        donor = records[di]

        rec_copy = json.loads(json.dumps(r))
        image_paths = rec_copy.get("image_paths", {})
        donor_paths = donor.get("image_paths", {})

        if swap_type == "image":
            if mod == "rgb_sar_paired":
                if rng.random() < 0.5:
                    if "optical" in donor_paths:
                        image_paths["optical"] = donor_paths["optical"]
                else:
                    if "sar" in donor_paths:
                        image_paths["sar"] = donor_paths["sar"]
            else:
                for key in IMAGE_KEY_ORDER:
                    if donor_paths.get(key):
                        image_paths[key] = donor_paths[key]
                        break

        elif swap_type == "metadata":
            meta = rec_copy.get("metadata") or {}
            meta_copy = dict(meta)
            corruptions = {
                "sensor": ["Sentinel-1", "Sentinel-2", "Landsat-8", "NAIP", "WorldView-3"],
                "date": ["2015-01-15", "2020-07-30", "2018-11-01", "2023-03-22"],
                "location": ["Arctic tundra", "Sahara desert", "Amazon rainforest", "Tokyo urban"],
            }
            field = rng.choice(list(corruptions.keys()))
            if field in meta_copy:
                original = meta_copy[field]
                options = [v for v in corruptions[field] if v != original]
                if options:
                    meta_copy[field] = rng.choice(options)
            else:
                meta_copy[field] = rng.choice(corruptions[field])
            rec_copy["metadata"] = meta_copy

        rec_copy["image_paths"] = image_paths
        rec_copy["original_example_id"] = r.get("example_id", "")
        rec_copy["swap_type"] = swap_type
        swapped.append(rec_copy)

        if (i + 1) % 200 == 0:
            print(f"    {i+1}/{len(records)} swaps built", flush=True)

    return swapped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/ablation_internvl/ablation_full.jsonl",
                        help="Already-prepared ablation_full.jsonl")
    parser.add_argument("--output_dir", default="outputs/ablation_internvl")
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

    for swap_type in ["image", "metadata"]:
        print(f"\n  Building {swap_type} swaps...", flush=True)
        swapped = build_swapped_records(capped_records, swap_type)
        out_path = out / f"counterfactual_{swap_type}.jsonl"
        with open(out_path, "w") as f:
            for r in swapped:
                f.write(json.dumps(r) + "\n")
        print(f"  {swap_type}: {len(swapped)} examples -> {out_path}", flush=True)

    print("\nDone. Counterfactual files ready.", flush=True)


if __name__ == "__main__":
    main()
