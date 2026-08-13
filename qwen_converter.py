"""
Convert EarthDial-Mini common-schema JSONL into multi-model messages format.

Reads the original common-schema records (image paths + metadata + text)
and outputs a standard messages format with file:// URIs that works with
both Qwen2.5-VL and InternVL3.5-8B inference/training pipelines.

Input record format (what your build script produces):
{
  "image_paths": {"optical": "<path or null>", "sar": "<path or null>",
                   "optical_ms": "<path or null>", ...},
  "metadata": {"resolution_m": ..., "sensor": ..., "date": ..., "location": ..., ...},
  "question": "<str>",
  "answer": "<str>",
  "source_modality_tag": "rgb" | "sar" | "optical_ms" | "rgb_sar_paired"
}

Output: Multi-model messages format (read by both Qwen and InternVL scripts).
- Zero-shot / eval mode: user turn only (no answer) -> for generation
- SFT mode: user + assistant turns -> for LoRA training

Usage:
    python qwen_converter.py --input track_a_mini/test.jsonl \
        --output track_a_mini/test_qwen_eval.jsonl --mode eval --image_root .

    python qwen_converter.py --input track_a_mini/train.jsonl \
        --output track_a_mini/train_qwen_sft.jsonl --mode sft --image_root .
"""

import argparse
import json
import os
from pathlib import Path


def _resolve_image_uri(path, image_root):
    """Turn a relative/bare path into an absolute file:// URI Qwen2.5-VL expects."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = Path(image_root) / p
    return f"file://{p.resolve()}"


def _metadata_prefix(metadata):
    """Serialize metadata dict into the same text-prefix format used throughout the project."""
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
    # include any other metadata fields generically
    known = {"sensor", "resolution_m", "location", "date"}
    junk = {"tile", "naip_turn", "pair_index", "__key__", "origin"}
    for k, v in metadata.items():
        if k not in known and k not in junk and v is not None:
            parts.append(f"{k}: {v}")
    return (". ".join(parts) + ". ") if parts else ""


# Fixed, stable order so image position is consistent across examples —
# matters if you later inspect attention/cross-modal flow per image slot.
IMAGE_KEY_ORDER = ["optical", "sar", "optical_ms", "thermal", "temporal_before", "temporal_after"]


def record_to_qwen(record, image_root, mode, strip_internvl_tags=True, include_metadata=True):
    """Convert one common-schema record into a Qwen2.5-VL messages dict.

    mode: "eval" -> user-only (for zero-shot / generation)
          "sft"  -> user + assistant (for LoRA training)
    """
    image_paths = record.get("image_paths", {})
    metadata = record.get("metadata", {})
    question = record.get("question", "")
    answer = record.get("answer", "")

    if strip_internvl_tags:
        import re
        question = question.replace("<image>", "")
        question = re.sub(r"\[[\w._]+\]\s*", "", question).strip()

    content = []
    n_images = 0
    for key in IMAGE_KEY_ORDER:
        path = image_paths.get(key)
        if path:
            uri = _resolve_image_uri(path, image_root)
            content.append({"type": "image", "image": uri})
            n_images += 1

    if n_images == 0:
        return None  # skip records with no usable image — shouldn't happen, but don't silently emit garbage

    prefix = _metadata_prefix(metadata) if include_metadata else ""
    content.append({"type": "text", "text": f"{prefix}{question}".strip()})

    messages = [{"role": "user", "content": content}]

    if mode == "sft":
        if not answer:
            return None  # can't train on an example with no answer
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})

    out = {
        "messages": messages,
        "source_modality_tag": record.get("source_modality_tag"),
        "n_images": n_images,
    }
    if mode == "eval":
        # keep the ground-truth answer alongside for scoring, just not inside the
        # messages the model is prompted with
        out["reference_answer"] = answer
    return out


def convert_file(input_path, output_path, image_root, mode, include_metadata=True):
    n_in, n_out, n_skipped = 0, 0, 0
    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            record = json.loads(line)
            converted = record_to_qwen(record, image_root, mode, include_metadata=include_metadata)
            if converted is None:
                n_skipped += 1
                continue
            fout.write(json.dumps(converted) + "\n")
            n_out += 1

    print(f"{input_path} -> {output_path}")
    print(f"  read: {n_in}  written: {n_out}  skipped (no image/answer): {n_skipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to common-schema jsonl (train/val/test)")
    parser.add_argument("--output", required=True, help="Path to write Qwen2.5-VL formatted jsonl")
    parser.add_argument("--mode", choices=["eval", "sft"], required=True,
                         help="eval = user-only for zero-shot/generation, sft = user+assistant for training")
    parser.add_argument("--image_root", default=".",
                         help="Root directory to resolve relative image paths against")
    parser.add_argument("--no_metadata", action="store_true",
                         help="Do not prepend metadata fields to the text prompt")
    args = parser.parse_args()

    convert_file(args.input, args.output, args.image_root, args.mode, include_metadata=not args.no_metadata)