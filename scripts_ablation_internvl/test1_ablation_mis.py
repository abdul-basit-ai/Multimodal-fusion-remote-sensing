"""
Test 1 — Modality Importance Score (MIS) via leave-one-out ablation (InternVL).

Identical logic to Qwen version — reads prediction JSONLs from
outputs/ablation_internvl/{checkpoint_name}/.

For paired examples: MIS = accuracy(full) - accuracy(ablated_condition)
For single-modality: degraded-signal test (no_image vs full)

Caps at 300 per bucket-task combo.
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


def token_f1(pred, ref):
    p_tok = normalize(pred).split()
    r_tok = normalize(ref).split()
    if not p_tok or not r_tok:
        return 1.0 if p_tok == r_tok else 0.0
    common = Counter(p_tok) & Counter(r_tok)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec = n / len(p_tok)
    rec = n / len(r_tok)
    return 2 * prec * rec / (prec + rec)


def score(pred, ref, task):
    if task == "classification":
        p = normalize(pred).split(".")[0].split(",")[0].strip()
        r = normalize(ref).strip()
        return 1.0 if p == r else 0.0
    return token_f1(pred, ref)


def load_preds(path):
    if not Path(path).exists():
        return {}
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r.get("example_id", "")] = r
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_name", required=True)
    parser.add_argument("--results_dir", default="outputs/ablation_internvl")
    parser.add_argument("--cap", type=int, default=100)
    args = parser.parse_args()

    base = Path(args.results_dir) / args.checkpoint_name
    preds_full = load_preds(base / "preds_full.jsonl")
    preds_no_optical = load_preds(base / "preds_no_optical.jsonl")
    preds_no_sar = load_preds(base / "preds_no_sar.jsonl")
    preds_no_metadata = load_preds(base / "preds_no_metadata.jsonl")
    preds_no_image = load_preds(base / "preds_no_image.jsonl")

    print(f"Loaded predictions for {args.checkpoint_name}:")
    print(f"  full={len(preds_full)} no_optical={len(preds_no_optical)} "
          f"no_sar={len(preds_no_sar)} no_metadata={len(preds_no_metadata)} "
          f"no_image={len(preds_no_image)}")

    per_example = []
    bucket_task_counts = Counter()

    for eid, full_rec in preds_full.items():
        mod = full_rec["source_modality_tag"]
        question = full_rec.get("question", "")
        ref = full_rec["reference_answer"]
        task = classify_task(question)

        key = (mod, task)
        if bucket_task_counts[key] >= args.cap:
            continue
        bucket_task_counts[key] += 1

        full_score = score(full_rec["prediction"], ref, task)

        row = {
            "example_id": eid,
            "checkpoint": args.checkpoint_name,
            "modality": mod,
            "task_type": task,
            "reference": ref,
            "pred_full": full_rec["prediction"],
            "score_full": full_score,
        }

        if mod == "rgb_sar_paired":
            no_opt = preds_no_optical.get(eid)
            no_sar = preds_no_sar.get(eid)
            if no_opt:
                s = score(no_opt["prediction"], ref, task)
                row["pred_no_optical"] = no_opt["prediction"]
                row["score_no_optical"] = s
                row["mis_optical"] = full_score - s
            if no_sar:
                s = score(no_sar["prediction"], ref, task)
                row["pred_no_sar"] = no_sar["prediction"]
                row["score_no_sar"] = s
                row["mis_sar"] = full_score - s

        no_meta = preds_no_metadata.get(eid)
        if no_meta:
            s = score(no_meta["prediction"], ref, task)
            row["pred_no_metadata"] = no_meta["prediction"]
            row["score_no_metadata"] = s
            row["mis_metadata"] = full_score - s

        no_img = preds_no_image.get(eid)
        if no_img:
            s = score(no_img["prediction"], ref, task)
            row["pred_no_image"] = no_img["prediction"]
            row["score_no_image"] = s
            row["mis_image"] = full_score - s

        per_example.append(row)

    out_dir = base
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "test1_per_example.jsonl", "w") as f:
        for r in per_example:
            f.write(json.dumps(r) + "\n")

    agg = defaultdict(lambda: defaultdict(list))
    for r in per_example:
        key = (r["modality"], r["task_type"])
        agg[key]["score_full"].append(r["score_full"])
        for field in ["mis_optical", "mis_sar", "mis_metadata", "mis_image"]:
            if field in r:
                agg[key][field].append(r[field])
        if "score_no_image" in r:
            agg[key]["score_no_image"].append(r["score_no_image"])

    summary_rows = []
    for (mod, task), metrics in sorted(agg.items()):
        row = {"modality": mod, "task_type": task, "checkpoint": args.checkpoint_name,
               "n": len(metrics["score_full"])}
        for k, vals in metrics.items():
            row[f"mean_{k}"] = sum(vals) / len(vals) if vals else None
        summary_rows.append(row)

    with open(out_dir / "test1_summary.json", "w") as f:
        json.dump(summary_rows, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  TEST 1 — MIS RESULTS ({args.checkpoint_name})")
    print(f"{'='*70}")
    print(f"  Per-example: {len(per_example)} rows -> {out_dir / 'test1_per_example.jsonl'}")
    print(f"\n  {'Modality':<20} {'Task':<16} {'N':>5} {'Full':>7} {'MIS_opt':>8} "
          f"{'MIS_sar':>8} {'MIS_meta':>9} {'MIS_img':>8}")
    print(f"  {'-'*92}")
    for row in summary_rows:
        def fmt(val, spec=".3f"):
            return f"{val:{spec}}" if val is not None else "    N/A"
        print(f"  {row['modality']:<20} {row['task_type']:<16} {row['n']:>5} "
              f"{fmt(row.get('mean_score_full', 0))}   "
              f"{fmt(row.get('mean_mis_optical'))}  "
              f"{fmt(row.get('mean_mis_sar'))}  "
              f"{fmt(row.get('mean_mis_metadata'))}     "
              f"{fmt(row.get('mean_mis_image'))}")


if __name__ == "__main__":
    main()
