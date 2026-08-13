"""
Build a larger paired-only dataset (V4) from the 9,071-key ceiling.
Pulls ~7,000 paired examples, saves images, writes train/val/test JSONLs.

Usage:
    python scripts/build_paired_v4.py --quota 7000
"""

import argparse
import base64
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pyarrow as pa
import pyarrow.ipc as ipc

SEED = 42
LOCAL_DATA_DIR = Path("./earthdial_data")
OUTPUT_DIR = Path("./track_a_mini_paired_v4")

S1_SHARDS = [
    "stage1/sentinel1_final/data-00000-of-00030.arrow",
    "stage1/sentinel1_final/data-00001-of-00030.arrow",
    "stage1/sentinel1_final/data-00002-of-00030.arrow",
    "stage1/sentinel1_final/data-00003-of-00030.arrow",
    "stage1/sentinel1_final/data-00004-of-00030.arrow",
]

S2_SHARDS = [
    "stage1/sentinel2_final/data-00000-of-00040.arrow",
    "stage1/sentinel2_final/data-00001-of-00040.arrow",
    "stage1/sentinel2_final/data-00002-of-00040.arrow",
    "stage1/sentinel2_final/data-00003-of-00040.arrow",
    "stage1/sentinel2_final/data-00004-of-00040.arrow",
]

TILE_KEY = "tile"


def _read_arrow(path: Path) -> pa.Table:
    with pa.memory_map(str(path), "r") as source:
        return ipc.open_stream(source).read_all()


def _image_to_path(image_bytes, output_dir: Path, name: str) -> Optional[str]:
    if image_bytes is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{name}.png"
    if isinstance(image_bytes, dict) and "bytes" in image_bytes:
        raw = image_bytes["bytes"]
        if isinstance(raw, str):
            raw = base64.b64decode(raw)
        out_path.write_bytes(raw)
    elif isinstance(image_bytes, bytes):
        out_path.write_bytes(image_bytes)
    else:
        return None
    return str(out_path)


def _extract_metadata(row: Dict) -> Dict:
    meta = {}
    for key in ("resolution_m", "resolution", "gsd"):
        if key in row and row[key] is not None:
            meta["resolution_m"] = row[key]
            break
    for key in ("sensor", "satellite", "source"):
        if key in row and row[key] is not None:
            meta["sensor"] = row[key]
            break
    for key in ("date", "timestamp", "acquisition_date"):
        if key in row and row[key] is not None:
            meta["date"] = str(row[key])
            break
    for key in ("location", "region", "coords", "lat", "lon"):
        if key in row and row[key] is not None:
            meta["location"] = row[key]
            break
    return meta


def _parse_conversations(conv_field) -> Tuple[str, str]:
    if isinstance(conv_field, str):
        try:
            conv_field = json.loads(conv_field)
        except json.JSONDecodeError:
            return ("", conv_field)
    if isinstance(conv_field, list):
        question, answer = "", ""
        for turn in conv_field:
            role = turn.get("from", turn.get("role", ""))
            text = turn.get("value", turn.get("content", ""))
            text_clean = re.sub(r"<image\s*/?>", "", text).strip()
            if role in ("human", "user"):
                question = text_clean
            elif role in ("gpt", "assistant"):
                answer = text_clean
        return (question, answer)
    return ("", "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quota", type=int, default=7000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    img_dir = OUTPUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load paired keys
    paired_keys_file = Path("./track_a_mini/paired_keys.json")
    if not paired_keys_file.exists():
        print("ERROR: track_a_mini/paired_keys.json not found. Run pair_index first.")
        sys.exit(1)
    paired_keys = set(json.loads(paired_keys_file.read_text()))
    print(f"Paired key ceiling: {len(paired_keys)}")
    print(f"Target quota: {args.quota}")
    print()

    # Index S1 (SAR) rows by tile
    print("[1/4] Indexing S1 (SAR) rows by tile...")
    s1_by_tile: Dict[str, Dict] = {}
    for shard_path in S1_SHARDS:
        full_path = LOCAL_DATA_DIR / shard_path
        if not full_path.exists():
            print(f"  SKIP (not found): {shard_path}")
            continue
        table = _read_arrow(full_path)
        print(f"  {shard_path}: {len(table)} rows, cols={table.column_names}")
        rows = table.to_pylist()
        for row in rows:
            tile = str(row.get(TILE_KEY, ""))
            if tile in paired_keys and tile not in s1_by_tile:
                s1_by_tile[tile] = row
    print(f"  S1 rows indexed: {len(s1_by_tile)}")
    print()

    # Walk S2 (optical) shards and match
    print("[2/4] Matching S2 (optical) rows to S1 by tile...")
    examples = []
    seen_tiles: Set[str] = set()
    idx = 0

    for shard_path in S2_SHARDS:
        full_path = LOCAL_DATA_DIR / shard_path
        if not full_path.exists():
            print(f"  SKIP (not found): {shard_path}")
            continue
        table = _read_arrow(full_path)
        print(f"  {shard_path}: {len(table)} rows")

        rows = table.to_pylist()
        indices = list(range(len(rows)))
        random.shuffle(indices)

        for i in indices:
            if len(examples) >= args.quota:
                break
            row = rows[i]
            tile = str(row.get(TILE_KEY, ""))
            if tile not in s1_by_tile or tile in seen_tiles:
                continue
            seen_tiles.add(tile)

            s1_row = s1_by_tile[tile]
            eid = f"paired_{idx:06d}"

            optical_path = _image_to_path(row.get("png") or row.get("image"), img_dir, f"{eid}_rgb")
            sar_path = _image_to_path(s1_row.get("png") or s1_row.get("image"), img_dir, f"{eid}_sar")

            conv = row.get("conversations") or row.get("conversation") or row.get("conversations_internlm")
            if conv:
                question, answer = _parse_conversations(conv)
            else:
                question = row.get("question", row.get("instruction", ""))
                answer = row.get("groundtruth", row.get("answer", row.get("output", row.get("label", ""))))
                if isinstance(question, str):
                    question = re.sub(r"<image\s*/?>", "", question).strip()

            meta = _extract_metadata(row)
            meta["tile"] = tile

            rec = {
                "image_paths": {"optical": optical_path, "sar": sar_path},
                "metadata": meta,
                "question": question,
                "answer": str(answer),
                "source_modality_tag": "rgb_sar_paired",
                "source_folder": shard_path,
            }
            examples.append(rec)
            idx += 1

            if idx % 500 == 0:
                print(f"    {idx}/{args.quota} paired examples built...")

        if len(examples) >= args.quota:
            break

    print(f"  Total paired examples: {len(examples)}")
    print()

    # Verify no missing images
    print("[3/4] Verifying images...")
    missing = 0
    for rec in examples:
        for slot in ["optical", "sar"]:
            p = rec["image_paths"].get(slot)
            if p is None or not Path(p).exists():
                missing += 1
    if missing > 0:
        print(f"  WARNING: {missing} missing image files")
    else:
        print(f"  All images present ({len(examples) * 2} files)")
    print()

    # Split 70/15/15
    print("[4/4] Splitting 70/15/15...")
    random.shuffle(examples)
    n = len(examples)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    splits = {
        "train": examples[:train_end],
        "val": examples[train_end:val_end],
        "test": examples[val_end:],
    }

    for split_name, items in splits.items():
        out_path = OUTPUT_DIR / f"{split_name}.jsonl"
        with open(out_path, "w") as f:
            for item in items:
                f.write(json.dumps(item, default=str) + "\n")
        print(f"  {split_name}: {len(items)} examples -> {out_path}")

    print()
    print("=" * 60)
    print(f"  V4 Paired Dataset Built")
    print(f"  Total: {n} examples")
    print(f"  Train: {len(splits['train'])}")
    print(f"  Val:   {len(splits['val'])}")
    print(f"  Test:  {len(splits['test'])}")
    print(f"  Output: {OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
