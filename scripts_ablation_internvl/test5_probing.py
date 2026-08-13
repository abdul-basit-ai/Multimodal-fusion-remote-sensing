"""
Test 5 — Probing (decodability vs. behavioral reliance) — InternVL.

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
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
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
    expand_image_tokens,
    build_prompt_texts,
    load_image_tiles,
)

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
            base_name, dtype=torch.bfloat16,
            low_cpu_mem_usage=True, trust_remote_code=True,
        ).eval().cuda()
        base.system_message = SYSTEM_MESSAGE
        model = PeftModel.from_pretrained(base, adapter)
        tokenizer = AutoTokenizer.from_pretrained(
            adapter, trust_remote_code=True, use_fast=False)
    else:
        model = AutoModel.from_pretrained(
            model_name, dtype=torch.bfloat16,
            low_cpu_mem_usage=True, trust_remote_code=True,
        ).eval().cuda()
        model.system_message = SYSTEM_MESSAGE
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, use_fast=False)
    return model, tokenizer


def get_token_group_ranges(input_ids, tokenizer):
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    groups = {"image_1": [], "image_2": [], "text": []}
    in_image = False
    image_count = 0
    for i, tok in enumerate(tokens):
        tok_str = str(tok)
        if IMG_START_TOKEN in tok_str:
            in_image = True
            image_count += 1
        if in_image:
            key = f"image_{min(image_count, 2)}"
            groups[key].append(i)
        else:
            groups["text"].append(i)
        if IMG_END_TOKEN in tok_str:
            in_image = False
    return groups


def extract_hidden_states(model, tokenizer, rec, device, num_image_token):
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

    if not tiles_list:
        return None

    num_patches_list = [t.shape[0] for t in tiles_list]
    pixel_values = torch.cat(tiles_list, dim=0).to(torch.bfloat16).to(device)

    chat_question = build_multi_image_question(full_question, num_patches_list)

    # Get language model layers for hooks (handle PeftModel)
    base_model = model.base_model.model if hasattr(model, "peft_config") else model
    lang_model = base_model.language_model
    layers = lang_model.model.layers
    n_layers = len(layers)
    mid_idx = n_layers // 2

    captured = {}
    done = [False]

    def make_hook(name):
        def hook_fn(module, inp, out):
            if not done[0]:
                if isinstance(out, tuple):
                    captured[name] = out[0].detach()
                else:
                    captured[name] = out.detach()
                if name == "last":
                    done[0] = True
        return hook_fn

    hooks = []
    hooks.append(layers[mid_idx].register_forward_hook(make_hook("mid")))
    hooks.append(layers[n_layers - 1].register_forward_hook(make_hook("last")))

    with torch.no_grad():
        model.chat(tokenizer, pixel_values, chat_question,
                   dict(max_new_tokens=1, do_sample=False),
                   num_patches_list=num_patches_list)

    for h in hooks:
        h.remove()

    if "mid" not in captured or "last" not in captured:
        return None

    # Reconstruct token groups from the same expanded prompt
    expanded_q = expand_image_tokens(chat_question, num_patches_list, num_image_token)
    prompt_text = build_prompt_texts(expanded_q, answer=None)
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids[0]
    groups = get_token_group_ranges(input_ids, tokenizer)

    result = {}
    for layer_name in ["mid", "last"]:
        hs = captured[layer_name][0]  # (seq_len, hidden_dim)
        hs_len = hs.shape[0]
        for gname in ["image_1", "image_2"]:
            indices = [i for i in groups[gname] if i < hs_len]
            if indices:
                result[f"{gname}_{layer_name}"] = hs[indices].float().mean(0).cpu().numpy()
            else:
                result[f"{gname}_{layer_name}"] = None
    return result


def get_proxy_label(task_type, answer):
    if task_type == "classification":
        return answer.strip().lower(), "direct_class_label"
    if task_type == "localization":
        return extract_spatial_bucket(answer), "spatial_bucket_3x3"
    if task_type == "vqa":
        return extract_vqa_label(answer), "normalized_short_answer"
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
    parser.add_argument("--base_model", default=MODEL_ID)
    parser.add_argument("--input", default="outputs/ablation_internvl/ablation_full.jsonl")
    parser.add_argument("--output_dir", default="outputs/ablation_internvl")
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--test_ratio", type=float, default=0.3)
    args = parser.parse_args()

    print(f"Test 5 — Probing for {args.checkpoint_name} (InternVL)", flush=True)
    print(f"  Loading model...", flush=True)
    model, tokenizer = load_model(
        args.base_model if not args.adapter else None, args.adapter)
    device = next(model.parameters()).device
    num_image_token = getattr(model, "num_image_token", 256)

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
                hs = extract_hidden_states(model, tokenizer, rec, device, num_image_token)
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
