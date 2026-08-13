"""
Test 4 — Structured breakdown across all axes.

Aggregates Test 1 and Test 2 results across:
  - Modality bucket
  - Checkpoint
  - Task type
  - Leakage flag (from ablation dataset)

Also computes:
  - Multimodal-underperforms-unimodal check (full vs ablated on paired)
  - Image-blindness rate (score_no_image close to score_full)

Writes a single combined CSV and JSON summary.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

CHECKPOINTS = ["zero_shot", "v1", "v2", "v3"]


def load_leakage_flags(ablation_path):
    flags = {}
    for line in open(ablation_path):
        r = json.loads(line)
        flags[r.get("example_id", "")] = r.get("label_leakage_flag", False)
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="outputs/ablation_qwen")
    parser.add_argument("--ablation_input", default="track_a_mini/ablation_dataset_final/ablation_final.jsonl")
    args = parser.parse_args()

    leakage = load_leakage_flags(args.ablation_input)
    base = Path(args.results_dir)
    all_rows = []

    for ckpt in CHECKPOINTS:
        t1_path = base / ckpt / "test1_per_example.jsonl"
        if not t1_path.exists():
            print(f"  Skipping {ckpt}: no test1 results")
            continue

        for line in open(t1_path):
            r = json.loads(line)
            eid = r.get("example_id", "")
            r["leakage"] = leakage.get(eid, False)
            all_rows.append(r)

    if not all_rows:
        print("No results found.")
        return

    out = base / "test4_breakdown.csv"
    fields = ["checkpoint", "modality", "task_type", "leakage", "example_id",
              "score_full", "score_no_image", "mis_optical", "mis_sar",
              "mis_metadata", "mis_image"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"  CSV: {out} ({len(all_rows)} rows)")

    agg = defaultdict(lambda: defaultdict(list))
    for r in all_rows:
        key = (r["checkpoint"], r["modality"], r["task_type"])
        agg[key]["score_full"].append(r.get("score_full", 0))
        if "score_no_image" in r:
            agg[key]["score_no_image"].append(r["score_no_image"])
        for f in ["mis_optical", "mis_sar", "mis_metadata", "mis_image"]:
            if f in r and r[f] is not None:
                agg[key][f].append(r[f])

    summary = []
    for (ckpt, mod, task), metrics in sorted(agg.items()):
        row = {"checkpoint": ckpt, "modality": mod, "task_type": task,
               "n": len(metrics["score_full"])}
        for k, vals in metrics.items():
            row[f"mean_{k}"] = round(sum(vals) / len(vals), 4) if vals else None
        summary.append(row)

    with open(base / "test4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    multimodal_worse = []
    for r in all_rows:
        if r["modality"] != "rgb_sar_paired":
            continue
        full = r.get("score_full", 0)
        for ablated_key in ["score_no_optical", "score_no_sar"]:
            ablated = r.get(ablated_key)
            if ablated is not None and ablated > full + 0.01:
                multimodal_worse.append({
                    "example_id": r["example_id"],
                    "checkpoint": r["checkpoint"],
                    "score_full": full,
                    "score_ablated": ablated,
                    "ablated_condition": ablated_key,
                })

    with open(base / "test4_multimodal_worse.json", "w") as f:
        json.dump(multimodal_worse, f, indent=2)

    image_blind = [r for r in all_rows
                   if "score_no_image" in r and "score_full" in r
                   and abs(r["score_full"] - r["score_no_image"]) < 0.05]
    image_blind_rate = len(image_blind) / len(all_rows) if all_rows else 0

    print(f"\n{'='*60}")
    print(f"  TEST 4 — STRUCTURED BREAKDOWN")
    print(f"{'='*60}")
    print(f"  Total per-example rows: {len(all_rows)}")
    print(f"  Multimodal-worse-than-unimodal cases: {len(multimodal_worse)}")
    print(f"  Image-blind rate (no_image ~= full): {image_blind_rate:.3f} "
          f"({len(image_blind)}/{len(all_rows)})")
    print(f"\n  Summaries: {base / 'test4_summary.json'}")
    print(f"  CSV: {out}")


if __name__ == "__main__":
    main()
