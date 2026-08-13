"""
Test 5 — Probing (decodability vs. behavioral reliance).

Extract pooled hidden states from optical-token and SAR-token positions
(mid-layer and last-layer), train a linear probe to predict task-appropriate
proxy targets.  Compare probe accuracy (what's decodable) against Test 1 MIS
(what's causally used).

Runs on paired examples only (where both image groups exist).
Cap default = 100 per task type.
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

CAPTION_KEYWORDS = [
    "water", "flood", "vegetation", "urban", "road",
    "building", "forest", "agricultural", "residential", "industrial",
]

SPATIAL_PHRASES = [
    ("upper left", 0), ("top left", 0),
    ("upper center", 1), ("top center", 1), ("upper middle", 1),
    ("upper right", 2), ("top right", 2),
    ("center left", 3), ("middle left", 3),
    ("center right", 5), ("middle right", 5),
    ("lower left", 6), ("bottom left", 6),
    ("lower center", 7), ("bottom center", 7), ("lower middle", 7),
    ("lower right", 8), ("bottom right", 8),
    ("center", 4), ("middle", 4),
]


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


def extract_spatial_bucket(answer):
    a = answer.lower()
    for phrase, bucket in SPATIAL_PHRASES:
        if phrase in a:
            return bucket
    return None


def extract_vqa_label(answer):
    ans = answer.lower().strip()
    ans = re.sub(r"[^\w\s]", "", ans)
    ans = re.sub(r"\s+", " ", ans).strip()
    ans = ans.split(".")[0].strip()
    if len(ans.split()) > 10:
        return None
    return ans if ans else None


def extract_caption_keywords(answer):
    a = answer.lower()
    return tuple(1 if kw in a else 0 for kw in CAPTION_KEYWORDS)


def load_model(model_name=None, adapter=None):
    if adapter:
        from peft import PeftModel
        config_path = Path(adapter) / "adapter_config.json"
        with open(config_path) as f:
            base_name = json.load(f)["base_model_name_or_path"]
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_name, torch_dtype=torch.bfloat16, device_map="auto",
        )
        model = PeftModel.from_pretrained(base, adapter)
        processor = AutoProcessor.from_pretrained(adapter)
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto",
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


def extract_hidden_states(model, processor, record, device):
    msgs = record["messages"]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(msgs)

    inputs = processor(
        text=[text],
        images=imgs if imgs else None,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states
    n_layers = len(hidden_states) - 1
    mid_idx = n_layers // 2
    input_ids = inputs["input_ids"][0]
    groups = get_token_group_ranges(input_ids, processor)

    result = {}
    for layer_name, layer_idx in [("mid", mid_idx), ("last", -1)]:
        hs = hidden_states[layer_idx][0]
        for gname in ["image_1", "image_2"]:
            indices = groups[gname]
            if indices:
                result[f"{gname}_{layer_name}"] = hs[indices].float().mean(0).cpu().numpy()
            else:
                result[f"{gname}_{layer_name}"] = None
    return result


def get_proxy_label(task_type, answer):
    if task_type == "classification":
        return answer.strip().lower(), "direct_class_label"
    if task_type == "localization":
        lb = extract_spatial_bucket(answer)
        return lb, "spatial_bucket_3x3"
    if task_type == "vqa":
        lb = extract_vqa_label(answer)
        return lb, "normalized_short_answer"
    if task_type == "captioning":
        return extract_caption_keywords(answer), "keyword_checklist"
    return None, "unknown"


def train_probe(X_train, y_train, X_test, y_test):
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    return accuracy_score(y_test, clf.predict(X_test))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_name", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--input", default="outputs/ablation_qwen/ablation_full.jsonl")
    parser.add_argument("--output_dir", default="outputs/ablation_qwen")
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--test_ratio", type=float, default=0.3)
    args = parser.parse_args()

    print(f"Test 5 — Probing for {args.checkpoint_name}", flush=True)
    print(f"  Loading model...", flush=True)
    model, processor = load_model(
        args.base_model if not args.adapter else None, args.adapter)
    device = next(model.parameters()).device
    model.eval()

    records = [json.loads(l) for l in open(args.input) if l.strip()]
    paired = [r for r in records if r.get("source_modality_tag") == "rgb_sar_paired"]

    by_task = defaultdict(list)
    for r in paired:
        by_task[classify_task(r.get("question", ""))].append(r)

    all_feats = []
    per_example = []
    t0 = time.time()

    for task_type, task_recs in sorted(by_task.items()):
        capped = task_recs[:args.cap]
        print(f"\n  Task: {task_type} — {len(capped)}/{len(task_recs)} examples", flush=True)

        for i, rec in enumerate(capped):
            answer = rec.get("reference_answer", rec.get("answer", ""))
            proxy_label, proxy_method = get_proxy_label(task_type, answer)
            if proxy_label is None:
                continue
            try:
                hs = extract_hidden_states(model, processor, rec, device)
            except Exception as e:
                print(f"    Error on {i}: {e}", flush=True)
                continue
            if hs.get("image_1_mid") is None or hs.get("image_2_mid") is None:
                continue

            all_feats.append({
                "example_id": rec.get("example_id", ""),
                "task_type": task_type,
                "proxy_label": proxy_label,
                "hs": hs,
            })
            per_example.append({
                "example_id": rec.get("example_id", ""),
                "task_type": task_type,
                "proxy_label": str(proxy_label),
                "proxy_method": proxy_method,
                "answer": answer,
            })
            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                print(f"    {i+1}/{len(capped)} ({elapsed/60:.1f}m)", flush=True)

    print(f"\n  Total valid examples: {len(all_feats)}", flush=True)

    out_dir = Path(args.output_dir) / args.checkpoint_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "test5_per_example.jsonl", "w") as f:
        for r in per_example:
            f.write(json.dumps(r) + "\n")

    rng = np.random.RandomState(42)
    probe_results = []

    for task_type in sorted(set(f["task_type"] for f in all_feats)):
        task_f = [f for f in all_feats if f["task_type"] == task_type]
        labels = [f["proxy_label"] for f in task_f]
        unique = set(labels)
        low_conf = False

        if task_type == "vqa" and len(unique) > len(task_f) * 0.7:
            low_conf = True
            print(f"  WARNING: {task_type} — {len(unique)} unique labels "
                  f"in {len(task_f)} examples → low-confidence", flush=True)

        if task_type == "captioning":
            if len(task_f) < 10:
                print(f"  Skipping {task_type}: {len(task_f)} < 10 examples", flush=True)
                continue
            for kw_i, kw in enumerate(CAPTION_KEYWORDS):
                kw_y = np.array([f["proxy_label"][kw_i] for f in task_f])
                if len(set(kw_y)) < 2:
                    continue
                n_test = max(2, int(len(kw_y) * args.test_ratio))
                idx = rng.permutation(len(kw_y))
                tr, te = idx[:-n_test], idx[-n_test:]
                for src in ["image_1", "image_2"]:
                    for layer in ["mid", "last"]:
                        X = np.stack([f["hs"][f"{src}_{layer}"] for f in task_f])
                        try:
                            acc = train_probe(X[tr], kw_y[tr], X[te], kw_y[te])
                        except Exception:
                            acc = None
                        probe_results.append({
                            "task_type": f"captioning_{kw}",
                            "source": "optical" if src == "image_1" else "sar",
                            "layer": layer,
                            "checkpoint": args.checkpoint_name,
                            "n_train": len(tr), "n_test": len(te),
                            "n_classes": int(len(set(kw_y))),
                            "probe_accuracy": round(acc, 4) if acc is not None else None,
                            "low_confidence": low_conf,
                        })
            continue

        if len(unique) < 2:
            print(f"  Skipping {task_type}: only {len(unique)} class(es)", flush=True)
            continue

        label_set = sorted(unique, key=str)
        l2i = {l: i for i, l in enumerate(label_set)}
        y = np.array([l2i[l] for l in labels])

        n_test = max(2, int(len(y) * args.test_ratio))
        idx = rng.permutation(len(y))
        tr, te = idx[:-n_test], idx[-n_test:]

        for src in ["image_1", "image_2"]:
            for layer in ["mid", "last"]:
                X = np.stack([f["hs"][f"{src}_{layer}"] for f in task_f])
                try:
                    acc = train_probe(X[tr], y[tr], X[te], y[te])
                except Exception as e:
                    print(f"    Probe failed {src}/{layer}/{task_type}: {e}", flush=True)
                    acc = None
                probe_results.append({
                    "task_type": task_type,
                    "source": "optical" if src == "image_1" else "sar",
                    "layer": layer,
                    "checkpoint": args.checkpoint_name,
                    "n_train": len(tr), "n_test": len(te),
                    "n_classes": len(label_set),
                    "probe_accuracy": round(acc, 4) if acc is not None else None,
                    "low_confidence": low_conf,
                })

    with open(out_dir / "test5_summary.json", "w") as f:
        json.dump(probe_results, f, indent=2)

    # Compare with Test 1 MIS
    t1_path = out_dir / "test1_summary.json"
    probe_vs_mis = []
    if t1_path.exists():
        t1 = json.load(open(t1_path))
        t1_by_task = {r["task_type"]: r for r in t1 if r["modality"] == "rgb_sar_paired"}
        for pr in probe_results:
            if pr["probe_accuracy"] is None:
                continue
            base_task = pr["task_type"].split("_")[0] if "captioning_" in pr["task_type"] else pr["task_type"]
            t1r = t1_by_task.get(base_task)
            if not t1r:
                continue
            mis_key = f"mean_mis_{'optical' if pr['source'] == 'optical' else 'sar'}"
            mis_val = t1r.get(mis_key)
            encodes_not_uses = (
                pr["probe_accuracy"] is not None and pr["probe_accuracy"] > 0.5
                and mis_val is not None and abs(mis_val) < 0.05
            )
            probe_vs_mis.append({**pr, "mis": mis_val, "encodes_but_not_uses": encodes_not_uses})

        with open(out_dir / "test5_probe_vs_mis.json", "w") as f:
            json.dump(probe_vs_mis, f, indent=2)
        n_enc = sum(1 for r in probe_vs_mis if r["encodes_but_not_uses"])
        print(f"\n  'Encodes but doesn't use' cases: {n_enc}/{len(probe_vs_mis)}", flush=True)

    print(f"\n  {'='*70}", flush=True)
    print(f"  TEST 5 — PROBING ({args.checkpoint_name})", flush=True)
    print(f"  {'='*70}", flush=True)
    print(f"  {'Task':<20} {'Source':<10} {'Layer':<6} {'Train':>6} {'Test':>5} "
          f"{'Cls':>4} {'Acc':>7} {'LowC':>5}", flush=True)
    print(f"  {'-'*65}", flush=True)
    for pr in probe_results:
        a = f"{pr['probe_accuracy']:.4f}" if pr['probe_accuracy'] is not None else " FAIL"
        lc = "Y" if pr.get("low_confidence") else ""
        print(f"  {pr['task_type']:<20} {pr['source']:<10} {pr['layer']:<6} "
              f"{pr['n_train']:>6} {pr['n_test']:>5} {pr['n_classes']:>4} "
              f"{a:>7} {lc:>5}", flush=True)

    print(f"\n  Done in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
