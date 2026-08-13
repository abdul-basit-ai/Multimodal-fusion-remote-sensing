"""
Test 2 analysis — Compute counterfactual flip rates (InternVL).

Compares predictions on original (full condition) vs counterfactual-swapped inputs.
A "flip" = the prediction changed after the swap.
"""

import argparse
import json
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


def normalize(s):
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_name", required=True)
    parser.add_argument("--results_dir", default="outputs/ablation_internvl")
    args = parser.parse_args()

    base = Path(args.results_dir) / args.checkpoint_name
    full_preds = {}
    full_path = base / "preds_full.jsonl"
    if full_path.exists():
        for line in open(full_path):
            r = json.loads(line)
            full_preds[r.get("example_id", "")] = r

    per_example = []
    for swap_type in ["image", "metadata"]:
        swap_path = base / f"preds_counterfactual_{swap_type}.jsonl"
        if not swap_path.exists():
            print(f"  Skipping {swap_type}: {swap_path} not found")
            continue

        for line in open(swap_path):
            r = json.loads(line)
            eid = r.get("original_example_id", r.get("example_id", ""))
            orig = full_preds.get(eid)
            if not orig:
                continue

            orig_pred = normalize(orig["prediction"])
            swap_pred = normalize(r["prediction"])
            flipped = orig_pred != swap_pred
            question = orig.get("question", r.get("question", ""))

            per_example.append({
                "example_id": eid,
                "checkpoint": args.checkpoint_name,
                "modality": orig["source_modality_tag"],
                "task_type": classify_task(question),
                "swap_type": swap_type,
                "pred_original": orig["prediction"],
                "pred_swapped": r["prediction"],
                "flipped": flipped,
                "reference": orig["reference_answer"],
            })

    out_dir = base
    with open(out_dir / "test2_per_example.jsonl", "w") as f:
        for r in per_example:
            f.write(json.dumps(r) + "\n")

    agg = defaultdict(lambda: {"total": 0, "flipped": 0})
    for r in per_example:
        key = (r["modality"], r["task_type"], r["swap_type"])
        agg[key]["total"] += 1
        if r["flipped"]:
            agg[key]["flipped"] += 1

    summary = []
    for (mod, task, swap), counts in sorted(agg.items()):
        rate = counts["flipped"] / counts["total"] if counts["total"] else 0
        summary.append({
            "modality": mod, "task_type": task, "swap_type": swap,
            "checkpoint": args.checkpoint_name,
            "n": counts["total"], "n_flipped": counts["flipped"],
            "flip_rate": round(rate, 4),
        })

    with open(out_dir / "test2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  TEST 2 — COUNTERFACTUAL FLIP RATES ({args.checkpoint_name})")
    print(f"{'='*70}")
    print(f"  {'Modality':<20} {'Task':<16} {'Swap':<12} {'N':>5} {'Flipped':>8} {'Rate':>7}")
    print(f"  {'-'*70}")
    for row in summary:
        print(f"  {row['modality']:<20} {row['task_type']:<16} {row['swap_type']:<12} "
              f"{row['n']:>5} {row['n_flipped']:>8} {row['flip_rate']:>7.3f}")

    img_flips = [r for r in per_example if r["swap_type"] == "image"]
    meta_flips = [r for r in per_example if r["swap_type"] == "metadata"]
    img_rate = sum(r["flipped"] for r in img_flips) / len(img_flips) if img_flips else 0
    meta_rate = sum(r["flipped"] for r in meta_flips) / len(meta_flips) if meta_flips else 0
    print(f"\n  Overall image-swap flip rate:    {img_rate:.3f}")
    print(f"  Overall metadata-swap flip rate: {meta_rate:.3f}")
    if meta_rate > img_rate:
        print("  WARNING: metadata flips answers more than image swaps -> text-dominant")


if __name__ == "__main__":
    main()
