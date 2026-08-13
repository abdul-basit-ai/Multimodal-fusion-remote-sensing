"""
Evaluate InternVL3.5-8B predictions against ground truth.

Task-type-aware metrics:
  - Classification: exact match / accuracy (questions containing "Classify")
  - VQA: token-level F1 + exact match (short-answer questions)
  - Captioning/Description: BLEU-4, ROUGE-L (long-form answers)
  - Localization: exact match (questions about spatial location)

Aggregates by modality, task type, and overall.
Generates JSON + CSV summaries and an HTML report with example predictions.

Usage:
    python scripts_internvl/internvl_evaluate.py \
        --predictions outputs/internvl_eval/predictions.jsonl \
        --test_input track_a_mini/test.jsonl \
        --output_dir outputs/internvl_eval/
"""

import argparse
import base64
import json
import os
import re
import string
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Tuple, Optional


def classify_task_type(question: str) -> str:
    q = question.lower()
    if "classify" in q or "classes:" in q:
        return "classification"
    if "where" in q or "location" in q or "located" in q or "lower/center/upper" in q:
        return "localization"
    if any(
        kw in q
        for kw in [
            "describe",
            "what can you tell",
            "caption",
            "summarize",
            "what is shown",
            "what does this",
            "based on the satellite",
        ]
    ):
        return "captioning"
    return "vqa"


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if normalize_text(pred) == normalize_text(ref) else 0.0


def token_f1(pred: str, ref: str) -> float:
    pred_tokens = normalize_text(pred).split()
    ref_tokens = normalize_text(ref).split()
    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    precision = n_common / len(pred_tokens)
    recall = n_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu4(pred: str, ref: str) -> float:
    pred_tokens = normalize_text(pred).split()
    ref_tokens = normalize_text(ref).split()
    if len(pred_tokens) < 4 or len(ref_tokens) < 4:
        return exact_match(pred, ref)

    import math

    score = 0.0
    for n in range(1, 5):
        pred_ngrams = Counter(
            tuple(pred_tokens[i : i + n]) for i in range(len(pred_tokens) - n + 1)
        )
        ref_ngrams = Counter(
            tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1)
        )
        clipped = sum(
            min(pred_ngrams[ng], ref_ngrams[ng]) for ng in pred_ngrams
        )
        total = sum(pred_ngrams.values())
        if total == 0:
            return 0.0
        score += math.log(max(clipped / total, 1e-10))

    score = math.exp(score / 4)

    bp = min(1.0, len(pred_tokens) / max(len(ref_tokens), 1))
    if bp < 1.0:
        bp = math.exp(1 - 1.0 / bp) if bp > 0 else 0.0
    return score * bp


def rouge_l(pred: str, ref: str) -> float:
    pred_tokens = normalize_text(pred).split()
    ref_tokens = normalize_text(ref).split()
    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    m, n = len(ref_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == pred_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    precision = lcs / n
    recall = lcs / m
    return 2 * precision * recall / (precision + recall)


def compute_metrics(pred: str, ref: str, task_type: str) -> Dict[str, float]:
    em = exact_match(pred, ref)
    if task_type == "classification":
        pred_label = normalize_text(pred).split(".")[0].split(",")[0].strip()
        ref_label = normalize_text(ref).strip()
        return {"accuracy": 1.0 if pred_label == ref_label else 0.0, "exact_match": em}
    elif task_type == "localization":
        return {"exact_match": em, "token_f1": token_f1(pred, ref)}
    elif task_type == "captioning":
        return {"bleu4": bleu4(pred, ref), "rouge_l": rouge_l(pred, ref)}
    else:
        return {"token_f1": token_f1(pred, ref), "exact_match": em}


def load_test_records(path: str) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_predictions(path: str) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def aggregate_metrics(
    results: List[Dict],
) -> Tuple[Dict, Dict[str, Dict], Dict[str, Dict]]:
    by_modality = defaultdict(list)
    by_task = defaultdict(list)
    all_metrics = defaultdict(list)

    for r in results:
        mod = r["source_modality_tag"]
        task = r["task_type"]
        metrics = r["metrics"]

        for k, v in metrics.items():
            all_metrics[k].append(v)
            by_modality[mod].append((k, v))
            by_task[task].append((k, v))

    overall = {k: sum(vs) / len(vs) for k, vs in all_metrics.items()}

    mod_agg = {}
    for mod, pairs in by_modality.items():
        bucket = defaultdict(list)
        for k, v in pairs:
            bucket[k].append(v)
        mod_agg[mod] = {k: sum(vs) / len(vs) for k, vs in bucket.items()}
        mod_agg[mod]["count"] = len(
            [r for r in results if r["source_modality_tag"] == mod]
        )

    task_agg = {}
    for task, pairs in by_task.items():
        bucket = defaultdict(list)
        for k, v in pairs:
            bucket[k].append(v)
        task_agg[task] = {k: sum(vs) / len(vs) for k, vs in bucket.items()}
        task_agg[task]["count"] = len(
            [r for r in results if r["task_type"] == task]
        )

    return overall, mod_agg, task_agg


def generate_html_report(
    results: List[Dict],
    overall: Dict,
    mod_agg: Dict,
    task_agg: Dict,
    test_records: List[Dict],
    output_path: str,
):
    sorted_results = sorted(results, key=lambda r: sum(r["metrics"].values()))
    worst_10 = sorted_results[:10]
    best_10 = sorted_results[-10:][::-1]

    def metrics_row(name, m):
        cells = "".join(f"<td>{v:.3f}</td>" for k, v in sorted(m.items()) if k != "count")
        count = m.get("count", "")
        return f"<tr><td><strong>{name}</strong></td>{cells}<td>{count}</td></tr>"

    def example_row(r, test_rec, idx):
        img_html = ""
        paths = test_rec.get("image_paths", {})
        for slot in ["optical", "sar"]:
            p = paths.get(slot)
            if p and Path(p).exists():
                with open(p, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()
                img_html += (
                    f'<img src="data:image/png;base64,{b64}" '
                    f'style="max-width:120px;max-height:120px;margin:2px;">'
                )
        metrics_str = ", ".join(f"{k}={v:.2f}" for k, v in r["metrics"].items())
        return f"""<tr>
            <td>{idx}</td>
            <td>{img_html or '<em>none</em>'}</td>
            <td><code>{r['source_modality_tag']}</code> / <code>{r['task_type']}</code></td>
            <td style="max-width:250px;font-size:12px;">{test_rec.get('question','')[:200]}</td>
            <td style="max-width:250px;font-size:12px;">{r['reference'][:200]}</td>
            <td style="max-width:250px;font-size:12px;">{r['prediction'][:200]}</td>
            <td><small>{metrics_str}</small></td>
        </tr>"""

    all_metric_keys = sorted(
        set(k for m in [overall] for k in m.keys() if k != "count")
    )
    header_cells = "".join(f"<th>{k}</th>" for k in all_metric_keys)

    mod_rows = "\n".join(
        metrics_row(mod, m) for mod, m in sorted(mod_agg.items())
    )
    task_rows = "\n".join(
        metrics_row(task, m) for task, m in sorted(task_agg.items())
    )
    overall_row = metrics_row("OVERALL", {**overall, "count": len(results)})

    worst_rows = ""
    best_rows = ""
    for i, r in enumerate(worst_10):
        idx = r.get("_idx", i)
        if idx < len(test_records):
            worst_rows += example_row(r, test_records[idx], i + 1)
    for i, r in enumerate(best_10):
        idx = r.get("_idx", i)
        if idx < len(test_records):
            best_rows += example_row(r, test_records[idx], i + 1)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>InternVL3.5-8B Zero-Shot Evaluation — EarthDial-Mini</title>
<style>
  body {{ font-family: -apple-system, sans-serif; margin: 20px; background: #fafafa; }}
  h1 {{ color: #1a1a2e; }}
  h2 {{ color: #16213e; margin-top: 30px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; background: white; }}
  td, th {{ border: 1px solid #ddd; padding: 8px; vertical-align: top; font-size: 13px; }}
  th {{ background: #16213e; color: white; }}
  tr:nth-child(even) {{ background: #f9f9f9; }}
  .summary {{ display: flex; gap: 20px; flex-wrap: wrap; margin: 15px 0; }}
  .card {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 15px;
           min-width: 150px; text-align: center; }}
  .card .value {{ font-size: 28px; font-weight: bold; color: #0f3460; }}
  .card .label {{ font-size: 12px; color: #666; margin-top: 4px; }}
  img {{ border: 1px solid #ccc; border-radius: 4px; }}
</style></head><body>
<h1>InternVL3.5-8B Zero-Shot Evaluation</h1>
<p>EarthDial-Mini test set — {len(results)} examples</p>

<div class="summary">
  <div class="card"><div class="value">{len(results)}</div><div class="label">Examples</div></div>
  {"".join(f'<div class="card"><div class="value">{v:.3f}</div><div class="label">{k}</div></div>' for k, v in sorted(overall.items()))}
</div>

<h2>By Modality</h2>
<table><tr><th>Modality</th>{header_cells}<th>Count</th></tr>
{mod_rows}
</table>

<h2>By Task Type</h2>
<table><tr><th>Task</th>{header_cells}<th>Count</th></tr>
{task_rows}
</table>

<h2>Overall</h2>
<table><tr><th>Scope</th>{header_cells}<th>Count</th></tr>
{overall_row}
</table>

<h2>Worst 10 Predictions</h2>
<table><tr><th>#</th><th>Image</th><th>Modality/Task</th><th>Question</th>
<th>Reference</th><th>Prediction</th><th>Metrics</th></tr>
{worst_rows}
</table>

<h2>Best 10 Predictions</h2>
<table><tr><th>#</th><th>Image</th><th>Modality/Task</th><th>Question</th>
<th>Reference</th><th>Prediction</th><th>Metrics</th></tr>
{best_rows}
</table>

</body></html>"""

    Path(output_path).write_text(html)
    print(f"HTML report: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--test_input", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("  INTERNVL3.5-8B ZERO-SHOT EVALUATION")
    print("="*60)
    print(f"  Predictions: {args.predictions}")
    print(f"  Test input:  {args.test_input}")
    print(f"  Output dir:  {args.output_dir}")
    print()

    print("[1/6] Loading predictions...")
    preds = load_predictions(args.predictions)
    print(f"  ✅ {len(preds)} predictions loaded")

    print("[2/6] Loading test records...")
    test_records = load_test_records(args.test_input)
    print(f"  ✅ {len(test_records)} test records loaded")
    print(f"Predictions: {len(preds)}, Test records: {len(test_records)}")

    if len(preds) != len(test_records):
        print(
            f"WARNING: prediction count ({len(preds)}) != test count ({len(test_records)}). "
            f"Evaluating first {min(len(preds), len(test_records))} aligned pairs."
        )

    n = min(len(preds), len(test_records))
    print(f"\n[3/6] Computing per-example metrics for {n} examples...")
    results = []
    for i in range(n):
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  Processing example {i+1}/{n}...")
        pred = preds[i]
        test_rec = test_records[i]
        question = test_rec.get("question", "")
        reference = pred.get("reference_answer", "") or test_rec.get("answer", "")
        prediction = pred.get("prediction", "")
        task_type = classify_task_type(question)
        metrics = compute_metrics(prediction, reference, task_type)

        results.append(
            {
                "_idx": i,
                "prediction": prediction,
                "reference": reference,
                "source_modality_tag": pred.get(
                    "source_modality_tag",
                    test_rec.get("source_modality_tag", ""),
                ),
                "task_type": task_type,
                "metrics": metrics,
            }
        )

    print(f"  ✅ {len(results)} examples scored")

    print("\n[4/6] Aggregating metrics...")
    overall, mod_agg, task_agg = aggregate_metrics(results)
    print(f"  Modalities: {list(mod_agg.keys())}")
    print(f"  Task types: {list(task_agg.keys())}")

    print("\n[5/6] Writing output files...")
    summary = {
        "n_examples": len(results),
        "overall": overall,
        "by_modality": mod_agg,
        "by_task_type": task_agg,
    }
    with open(out / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Metrics JSON: {out / 'metrics_summary.json'}")

    import csv

    with open(out / "metrics_by_modality.csv", "w", newline="") as f:
        w = csv.writer(f)
        all_keys = sorted(
            set(k for m in mod_agg.values() for k in m.keys())
        )
        w.writerow(["modality"] + all_keys)
        for mod, m in sorted(mod_agg.items()):
            w.writerow([mod] + [m.get(k, "") for k in all_keys])

    with open(out / "metrics_by_task.csv", "w", newline="") as f:
        w = csv.writer(f)
        all_keys = sorted(
            set(k for m in task_agg.values() for k in m.keys())
        )
        w.writerow(["task_type"] + all_keys)
        for task, m in sorted(task_agg.items()):
            w.writerow([task] + [m.get(k, "") for k in all_keys])

    with open(out / "per_example.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"CSV: {out / 'metrics_by_modality.csv'}, {out / 'metrics_by_task.csv'}")
    print(f"Per-example: {out / 'per_example.jsonl'}")

    print("\n[6/6] Generating HTML report...")
    generate_html_report(
        results, overall, mod_agg, task_agg, test_records, str(out / "report.html")
    )
    print(f"  ✅ HTML report: {out / 'report.html'}")

    print("\n" + "="*60)
    print("  RESULTS SUMMARY")
    print("="*60)
    print("\n=== Overall Metrics ===")
    for k, v in sorted(overall.items()):
        print(f"  {k}: {v:.4f}")

    print("\n=== By Modality ===")
    for mod, m in sorted(mod_agg.items()):
        metrics_str = ", ".join(
            f"{k}={v:.3f}" for k, v in sorted(m.items()) if k != "count"
        )
        print(f"  {mod} (n={m.get('count', '?')}): {metrics_str}")

    print("\n=== By Task Type ===")
    for task, m in sorted(task_agg.items()):
        metrics_str = ", ".join(
            f"{k}={v:.3f}" for k, v in sorted(m.items()) if k != "count"
        )
        print(f"  {task} (n={m.get('count', '?')}): {metrics_str}")


if __name__ == "__main__":
    main()
