"""
Prepare ablation conditions for Phase 4 modality-attribution evaluation (InternVL).

Reads ablation_final.jsonl and produces multiple messages-format JSONL files,
one per ablation condition:

  full          — all images + metadata (baseline)
  no_optical    — optical image blanked (paired only)
  no_sar        — SAR image blanked (paired only)
  no_metadata   — metadata stripped, images kept
  no_image      — all images blanked (single-modality degraded-signal test)

"Blanked" means the image path is replaced with a 448x448 solid-grey PNG.

Output format matches what run_ablation_inference.py expects: each record has
image_paths dict, question, answer, metadata, source_modality_tag, example_id.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_KEY_ORDER = ["optical", "sar", "optical_ms", "thermal", "temporal_before", "temporal_after"]


def create_blank_image(output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    blank_path = output_dir / "blank_448.png"
    if not blank_path.exists():
        img = Image.fromarray(np.full((448, 448, 3), 128, dtype=np.uint8))
        img.save(str(blank_path))
    return str(blank_path.resolve())


def prepare_record(record, image_root, include_metadata=True,
                   blank_slots=None, blank_path=None):
    image_paths = dict(record.get("image_paths", {}))
    metadata = record.get("metadata", {})
    question = record.get("question", "")
    answer = record.get("answer", "")

    question = question.replace("<image>", "")
    question = re.sub(r"\[[\w._]+\]\s*", "", question).strip()

    n_images = 0
    resolved_paths = {}
    for key in IMAGE_KEY_ORDER:
        path = image_paths.get(key)
        if path:
            if blank_slots and key in blank_slots and blank_path:
                resolved_paths[key] = blank_path
            else:
                p = Path(path)
                if not p.is_absolute():
                    p = Path(image_root) / p
                resolved_paths[key] = str(p.resolve())
            n_images += 1

    if n_images == 0:
        return None

    meta_to_use = metadata if include_metadata else {}

    return {
        "image_paths": resolved_paths,
        "question": question,
        "answer": answer,
        "metadata": meta_to_use,
        "source_modality_tag": record.get("source_modality_tag"),
        "n_images": n_images,
        "reference_answer": answer,
        "example_id": record.get("example_id", ""),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="track_a_mini/ablation_dataset_final/ablation_final.jsonl")
    parser.add_argument("--output_dir", default="outputs/ablation_internvl")
    parser.add_argument("--image_root", default=".")
    parser.add_argument("--max_examples", type=int, default=1200,
                        help="Max total examples (stratified by modality). 0=all.")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    blank_path = create_blank_image(out)

    records = [json.loads(l) for l in open(args.input)]
    print(f"Loaded {len(records)} records from {args.input}")

    if args.max_examples > 0 and len(records) > args.max_examples:
        by_mod = defaultdict(list)
        for r in records:
            by_mod[r["source_modality_tag"]].append(r)
        per_mod = max(1, args.max_examples // len(by_mod))
        sampled = []
        rng = random.Random(42)
        for mod, recs in sorted(by_mod.items()):
            rng.shuffle(recs)
            sampled.extend(recs[:per_mod])
        records = sampled
        print(f"Stratified sample: {len(records)} examples (max {per_mod}/modality)")

    mod_counts = Counter(r["source_modality_tag"] for r in records)
    for m, c in sorted(mod_counts.items()):
        print(f"  {m}: {c}")

    conditions = {
        "full": dict(include_metadata=True, blank_slots=None),
        "no_metadata": dict(include_metadata=False, blank_slots=None),
        "no_image": dict(include_metadata=True, blank_slots={"optical", "sar", "optical_ms", "thermal", "temporal_before", "temporal_after"}),
        "no_optical": dict(include_metadata=True, blank_slots={"optical"}),
        "no_sar": dict(include_metadata=True, blank_slots={"sar"}),
    }

    for cond_name, cond_kwargs in conditions.items():
        out_path = out / f"ablation_{cond_name}.jsonl"
        n_written = 0
        with open(out_path, "w") as f:
            for rec in records:
                mod = rec["source_modality_tag"]
                if cond_name in ("no_optical", "no_sar") and mod != "rgb_sar_paired":
                    continue
                converted = prepare_record(
                    rec, args.image_root,
                    include_metadata=cond_kwargs["include_metadata"],
                    blank_slots=cond_kwargs["blank_slots"],
                    blank_path=blank_path,
                )
                if converted:
                    f.write(json.dumps(converted) + "\n")
                    n_written += 1
        print(f"  {cond_name}: {n_written} examples -> {out_path}")

    print("\nDone. All conditions prepared.")


if __name__ == "__main__":
    main()
