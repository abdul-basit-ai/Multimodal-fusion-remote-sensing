"""
Build a 20K-example modality-balanced multimodal remote sensing instruction dataset
from akshaydudhane/EarthDial-Dataset (Version B: broad modality coverage, NOT forced
N-way alignment).

Stages (run sequentially, inspect between each):
    python build_dataset.py explore            # Step 1 — STOP & review bucketing
    python build_dataset.py plan               # Step 2 — review quota allocation
    python build_dataset.py download           # Step 3 — selective pull
    python build_dataset.py pair_index         # Step 4 — STOP & review ceiling
    python build_dataset.py temporal_audit     # Step 5 — overlap report
    python build_dataset.py build --target 20000  # Step 6 — schema map + split
    python build_dataset.py validate           # Step 7 — spot_check.html
"""

import argparse
import base64
import json
import os
import random
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Optional, Dict, Set, List, Tuple

import pyarrow as pa
import pyarrow.ipc as ipc

from huggingface_hub import HfApi, snapshot_download

REPO_ID = "akshaydudhane/EarthDial-Dataset"
REPO_TYPE = "dataset"
LOCAL_DATA_DIR = Path("./earthdial_data")
OUTPUT_DIR = Path("./track_a_mini")

# ---------------------------------------------------------------------------
# Modality keyword buckets (expanded for thermal + temporal)
# ---------------------------------------------------------------------------
MODALITY_KEYWORDS = {
    "rgb": ["nwpu", "ucm", "aid", "treesat", "rgb"],
    "sar": ["sentinel1", "sar_", "sar-", "s1_", "s1/"],
    "optical_ms": ["sentinel2", "s2_", "eurosat", "bigearthnet"],
    "thermal": ["thermal", "uhi", "heat", "lst_"],
    "temporal_pair": ["xbd", "change", "cd_", "temporal", "disaster", "bi-temporal",
                      "before_after", "levircd", "levir"],
}

# ---------------------------------------------------------------------------
# EDIT AFTER `explore`: actual folder paths per modality bucket
# (Verified against real row counts — do not change without re-running ceilings)
# ---------------------------------------------------------------------------
SELECTED_FOLDERS: Dict[str, List[str]] = {
    "rgb": [
        "training_set/Classification_Shards_corrected/NWPU_RESISC45_shards",
        "training_set/Classification_Shards_corrected/UCM_shards",
        "training_set/Caption_shards/NWPU_RESISC45_Captions",
        "training_set/Caption_shards/UCM_Captions",
        "training_set/VQA_shards/UCM_VQA",
        # NAIP aerial RGB (sensor tag: hr_rgb_0.5)
        # 5 real shard folders from distinct geographic areas (file_N values)
        # Verified: 4,139 raw images → 11,227 splits @ avg 2.71 turns/image
        "stage1/naip_vlm/file_0_of_431_shard_0_of_10",
        "stage1/naip_vlm/file_1_of_431_shard_1_of_10",
        "stage1/naip_vlm/file_2_of_431_shard_1_of_10",
        "stage1/naip_vlm/file_3_of_431_shard_0_of_10",
        "stage1/naip_vlm/file_4_of_431_shard_0_of_10",
        # GeoChat_part2 only — part1 is 100% NWPU images (same as NWPU_shards/Captions)
        "training_set/Geochat_train_instructs/GeoChat_TrainFinal_part2",
    ],
    "sar": [
        # stage1/sentinel1_final: 30 shards × ~14,500 tiles = ~435K rows
        # Use 5 shards (already cached) to stay within quota
        "stage1/sentinel1_final/data-00000-of-00030.arrow",
        "stage1/sentinel1_final/data-00001-of-00030.arrow",
        "stage1/sentinel1_final/data-00002-of-00030.arrow",
        "stage1/sentinel1_final/data-00003-of-00030.arrow",
        "stage1/sentinel1_final/data-00004-of-00030.arrow",
    ],
    "optical_ms": [
        # stage1/sentinel2_final: 40 shards × ~13,500 tiles = ~540K rows
        # Use 5 shards (already cached)
        "stage1/sentinel2_final/data-00000-of-00040.arrow",
        "stage1/sentinel2_final/data-00001-of-00040.arrow",
        "stage1/sentinel2_final/data-00002-of-00040.arrow",
        "stage1/sentinel2_final/data-00003-of-00040.arrow",
        "stage1/sentinel2_final/data-00004-of-00040.arrow",
        "training_set/Classification_Shards_corrected/EuroSAT_Updated_shards/EuroSAT_rgb_train_shards",
    ],
    "rgb_sar_paired": [
        # Populated automatically by pair_index() using tile-key intersection.
        # Verified ceiling: 9,071 matched pairs from 5 S1 × 5 S2 shards (tile field).
        # quota=2,000 is 22% of the real ceiling.
    ],
}

# 4-bucket quotas (thermal + temporal_pair dropped; Quakeset dropped from sar).
QUOTAS: Dict[str, int] = {
    "rgb":           8000,
    "sar":           6000,  # sentinel1_final only (5 shards × ~14,500 rows available)
    "optical_ms":    4000,
    "rgb_sar_paired": 2000,  # ceiling 9,071 verified — quota is 22% of ceiling
}

# Pairing: tile-field intersection of 5 S1 shards vs 5 S2 shards.
# Verified ceiling: 9,071 matched tile pairs (12.5% match rate across those 10 shards).
BIGEARTHNET_RGB_FOLDER = "stage1/sentinel2_final"  # S2 optical source for pairing
BIGEARTHNET_S2_FOLDER  = "stage1/sentinel1_final"  # S1 SAR source for pairing
PAIRING_KEY_FIELD = "tile"

# Set to 2 after diagnostic: 53% of images have exactly 2 turns; cap limits
# image-repetition while retaining both questions per image.
NAIP_MAX_TURNS_PER_IMAGE: Optional[int] = 2

# NAIP sub-quota within the rgb bucket (Option B).
# 5 NAIP shards share this pool (400 each); remaining 6,000 goes to NWPU/UCM/GeoChat.
NAIP_RGB_QUOTA: int = 2000

# Per-folder rgb overrides: GeoChat_part2 absorbs the 857 freed by dropping part1.
# All other non-NAIP folders split (6000 - sum(overrides)) / remaining_count.
RGB_FOLDER_QUOTA_OVERRIDES: Dict[str, int] = {
    "training_set/Geochat_train_instructs/GeoChat_TrainFinal_part2": 1714,
}

RANDOM_SEED: int = 42  # fixed seed for reproducible per-folder row sampling

# ---------------------------------------------------------------------------
# Step 1 — EXPLORE
# ---------------------------------------------------------------------------
def explore():
    """List repo tree under ALL data folders (training_set/, stage1/, Eardial_downstream_task_datasets/), bucket by modality."""
    api = HfApi()
    all_files = list(api.list_repo_files(REPO_ID, repo_type=REPO_TYPE))
    training_files = [
        f for f in all_files
        if f.startswith("training_set/") or f.startswith("stage1/") 
        or f.startswith("Eardial_downstream_task_datasets/")
    ]

    print(f"Total files in repo: {len(all_files)}")
    print(f"Files under training_set/ + stage1/ + Eardial_downstream_task_datasets/: {len(training_files)}\n")

    # Group by shard folder (3 path segments deep)
    folders: Dict[str, int] = defaultdict(int)
    for f in training_files:
        parts = f.split("/")
        key = "/".join(parts[:3]) if len(parts) >= 3 else f
        folders[key] += 1

    print("=== All shard folders ===")
    for k, count in sorted(folders.items()):
        print(f"  {k}  ({count} files)")

    # Bucket by modality keywords
    buckets: Dict[str, List[str]] = defaultdict(list)
    for folder in folders:
        matched = False
        for modality, keywords in MODALITY_KEYWORDS.items():
            if any(kw in folder.lower() for kw in keywords):
                buckets[modality].append(folder)
                matched = True
                break
        if not matched:
            buckets["unclassified"].append(folder)

    print("\n=== Modality bucketing (heuristic — VERIFY before proceeding) ===")
    for modality in list(MODALITY_KEYWORDS.keys()) + ["unclassified"]:
        folder_list = buckets.get(modality, [])
        print(f"\n[{modality}] {len(folder_list)} folders")
        for f in sorted(folder_list):
            print(f"    {f}  ({folders[f]} files)")

    # Persist file list for later stages
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "repo_file_list.json", "w") as fh:
        json.dump(training_files, fh)
    with open(OUTPUT_DIR / "folder_buckets.json", "w") as fh:
        json.dump(dict(buckets), fh, indent=2)

    print(f"\nSaved file list  → {OUTPUT_DIR / 'repo_file_list.json'}")
    print(f"Saved buckets    → {OUTPUT_DIR / 'folder_buckets.json'}")
    print("\n>>> STOP: Review the bucketing above.")
    print(">>> Edit SELECTED_FOLDERS and QUOTAS in this script, then run `plan`.")


# ---------------------------------------------------------------------------
# Step 2 — QUOTA PLAN
# ---------------------------------------------------------------------------
def plan():
    """Print the proposed download folders and quota allocation for review."""
    print("=== Proposed download plan ===\n")
    total = 0
    for modality, folders in SELECTED_FOLDERS.items():
        q = QUOTAS.get(modality, 0)
        total += q
        status = "OK" if folders else "!! EMPTY — fill SELECTED_FOLDERS first"
        print(f"  [{modality}]  quota={q}  folders={len(folders)}  {status}")
        for f in folders:
            print(f"      {f}")

    print(f"\n  Total target: {total}")
    note = QUOTAS.get("rgb_sar_paired", 0)
    print(f"\n  Note: rgb_sar_paired quota ({note}) will be capped by the real")
    print(f"        ceiling computed in `pair_index`. Surplus redistributed to rgb/sar.")
    print("\n>>> If this looks right, run `download`.")


# ---------------------------------------------------------------------------
# Step 3 — SELECTIVE DOWNLOAD
# ---------------------------------------------------------------------------
def download():
    """Download only the folders listed in SELECTED_FOLDERS."""
    all_entries = [f for lst in SELECTED_FOLDERS.values() for f in lst]

    if not all_entries:
        print("SELECTED_FOLDERS is empty — edit the script after running `explore`.")
        return

    patterns = []
    for entry in all_entries:
        if entry.endswith(".arrow"):
            patterns.append(entry)
        else:
            patterns.append(f"{entry}/**")

    print(f"Downloading {len(patterns)} patterns …")
    for p in patterns:
        print(f"  {p}")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        allow_patterns=patterns,
        local_dir=str(LOCAL_DATA_DIR),
    )
    print(f"\nDone. Data in {LOCAL_DATA_DIR}")


# ---------------------------------------------------------------------------
# Step 4 — INDEXED PAIRING (rgb_sar_paired)
# ---------------------------------------------------------------------------
def _extract_tile_keys_from_shard(folder_path: str) -> Set[str]:
    """Read Arrow shard(s) and collect tile-field values for S1/S2 pairing."""
    local = LOCAL_DATA_DIR / folder_path
    table = _load_shard_raw(local)
    if PAIRING_KEY_FIELD not in table.column_names:
        print(f"  WARNING: '{PAIRING_KEY_FIELD}' column not found in {folder_path}, "
              f"columns: {table.column_names}")
        return set()
    col = table.column(PAIRING_KEY_FIELD)
    keys = set()
    for val in col:
        v = val.as_py()
        if v is None:
            continue
        k_str = str(v)
        if "\x00" in k_str:
            continue
        keys.add(k_str)
    return keys


def pair_index():
    """Build tile-key index for S2 (optical) vs S1 (SAR) and report real pairing ceiling."""
    print("Indexing S2 (optical_ms) tile keys …")
    rgb_keys = set()
    for shard in SELECTED_FOLDERS.get("optical_ms", []):
        if shard.endswith(".arrow"):
            rgb_keys |= _extract_tile_keys_from_shard(shard)
    print(f"  S2 tile keys: {len(rgb_keys)}")

    print("Indexing S1 (SAR) tile keys …")
    s2_keys = set()
    for shard in SELECTED_FOLDERS.get("sar", []):
        if shard.endswith(".arrow"):
            s2_keys |= _extract_tile_keys_from_shard(shard)
    print(f"  S1 tile keys: {len(s2_keys)}")

    matched = rgb_keys & s2_keys
    print(f"\n  Intersection (rgb_sar_paired ceiling): {len(matched)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "paired_keys.json", "w") as fh:
        json.dump(sorted(matched), fh)
    print(f"  Saved matched keys → {OUTPUT_DIR / 'paired_keys.json'}")

    if len(matched) < QUOTAS.get("rgb_sar_paired", 0):
        print(f"\n  ⚠ Real ceiling ({len(matched)}) is below quota "
              f"({QUOTAS['rgb_sar_paired']}). Update QUOTAS['rgb_sar_paired'] to "
              f"{len(matched)} and redistribute the remainder.")
    else:
        print(f"\n  Ceiling {len(matched)} >= quota {QUOTAS['rgb_sar_paired']}. OK.")

    print("\n>>> STOP: Review the ceiling above before running `build`.")


# ---------------------------------------------------------------------------
# Step 5 — TEMPORAL PAIR OVERLAP AUDIT
# ---------------------------------------------------------------------------
def temporal_audit():
    """Check whether temporal/change-detection shards share locations with rgb/sar pool."""
    temporal_folders = SELECTED_FOLDERS.get("temporal_pair", [])
    if not temporal_folders:
        print("No temporal_pair folders configured. Skip or add some first.")
        return

    # Collect location-like keys from rgb + sar + optical_ms pools
    pool_keys: Set[str] = set()
    for modality in ["rgb", "sar", "optical_ms"]:
        for folder in SELECTED_FOLDERS.get(modality, []):
            local = LOCAL_DATA_DIR / folder
            if not local.exists():
                continue
            try:
                table = _load_shard_raw(local)
                for row in table.to_pylist():
                    k = row.get("__key__") or row.get("key") or row.get("id") or ""
                    if k:
                        pool_keys.add(str(k))
            except Exception as e:
                print(f"  Could not load {folder}: {e}")

    print(f"Existing pool keys (rgb/sar/optical_ms): {len(pool_keys)}\n")

    for folder in temporal_folders:
        local = LOCAL_DATA_DIR / folder
        if not local.exists():
            print(f"  {folder} — not downloaded yet, skipping.")
            continue
        try:
            table = _load_shard_raw(local)
            temporal_keys = set()
            for row in table.to_pylist():
                k = row.get("__key__") or row.get("key") or row.get("id") or ""
                if k:
                    temporal_keys.add(str(k))
            overlap = temporal_keys & pool_keys
            print(f"  {folder}")
            print(f"    keys: {len(temporal_keys)}, overlap with pool: {len(overlap)}")
            if len(overlap) == 0:
                print(f"    → Independent source (no overlap). Treat as standalone bucket.")
            else:
                pct = 100 * len(overlap) / len(temporal_keys)
                print(f"    → {pct:.1f}% overlap. Could cross-reference if desired.")
        except Exception as e:
            print(f"  {folder} — FAILED: {e}")

    print("\nMost temporal/change-detection datasets are independent sources with their")
    print("own before/after pairs. Unless overlap > 50%, treat as standalone bucket.")


# ---------------------------------------------------------------------------
# Shared shard loader
# ---------------------------------------------------------------------------
def _read_arrow_file(path: Path) -> pa.Table:
    """Read a single Arrow IPC stream file."""
    with pa.memory_map(str(path), 'r') as src:
        return ipc.open_stream(src).read_all()


def _load_shard_raw(local_path: Path) -> pa.Table:
    """Load Arrow IPC shard(s) — handles single .arrow files and directories."""
    local_path = Path(local_path)

    if local_path.is_file() and local_path.suffix == ".arrow":
        return _read_arrow_file(local_path)

    arrow_files = sorted(local_path.glob("data-*.arrow"))
    if not arrow_files:
        arrow_files = sorted(local_path.glob("*.arrow"))
    if not arrow_files:
        for sub in sorted(local_path.iterdir()):
            if sub.is_dir():
                arrow_files.extend(sorted(sub.glob("data-*.arrow")))
                if not arrow_files:
                    arrow_files.extend(sorted(sub.glob("*.arrow")))

    if not arrow_files:
        raise FileNotFoundError(f"No .arrow files found in {local_path}")

    tables = [_read_arrow_file(f) for f in arrow_files]
    if len(tables) == 1:
        return tables[0]
    try:
        return pa.concat_tables(tables)
    except pa.lib.ArrowInvalid:
        # Mixed schemas (e.g. EuroSAT jpg vs tif_ms shards) — keep only files matching
        # the first schema so the jpg-bearing shards are still usable.
        ref = tables[0].schema
        compat = [t for t in tables if t.schema.equals(ref)]
        return pa.concat_tables(compat) if len(compat) > 1 else compat[0]


# ---------------------------------------------------------------------------
# Step 6 — BUILD & MAP TO SCHEMA
# ---------------------------------------------------------------------------
def _parse_conversations(conv_field) -> Tuple[str, str]:
    """Extract (question, answer) from InternVL-style conversations field.
    Returns only the LAST human/gpt pair — for multi-turn, use _parse_naip_turns."""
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


# Sensor tag pattern in naip_vlm human turns: " [hr_rgb_0.5] <image>\n"
_NAIP_SENSOR_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:<image\s*/?>)?\s*\n?")


def _parse_naip_turns(conv_field) -> List[Tuple[str, str, str]]:
    """Parse naip_vlm conversations_internlm into (sensor_tag, question, answer) triples.

    naip_vlm format: JSON string wrapping {"conversations": [{"from": "human",
    "value": " [hr_rgb_0.5] <image>\\nWhat is..."}, {"from": "gpt", "value": "..."}]}
    Returns one triple per human/gpt pair; returns [("hr_rgb_0.5", "", "")] on failure.
    """
    if isinstance(conv_field, str):
        try:
            outer = json.loads(conv_field)
        except json.JSONDecodeError:
            return [("hr_rgb_0.5", "", conv_field)]
    else:
        outer = conv_field

    # Unwrap {"conversations": [...]} wrapper if present
    if isinstance(outer, dict):
        convs = outer.get("conversations", [])
    elif isinstance(outer, list):
        convs = outer
    else:
        return [("hr_rgb_0.5", "", "")]

    results: List[Tuple[str, str, str]] = []
    pending_human: Optional[str] = None
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        role = turn.get("from", "")
        val  = turn.get("value", "")
        if role in ("human", "user"):
            pending_human = val
        elif role in ("gpt", "assistant") and pending_human is not None:
            # Extract sensor tag from human turn
            m = _NAIP_SENSOR_RE.match(pending_human)
            sensor_tag = m.group(1) if m else "hr_rgb_0.5"
            # Strip tag + <image> token; preserve remaining question text
            question = _NAIP_SENSOR_RE.sub("", pending_human).strip()
            results.append((sensor_tag, question, val.strip()))
            pending_human = None

    return results if results else [("hr_rgb_0.5", "", "")]


def _extract_metadata(row: Dict) -> Dict:
    """Pull sensor/resolution/date/location hints from raw fields."""
    meta: dict = {}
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


def _image_to_path(image_field, output_subdir: Path, name: str) -> Optional[str]:
    """Save an image field (PIL, bytes dict, or raw bytes) to disk, return path."""
    if image_field is None:
        return None

    output_subdir.mkdir(parents=True, exist_ok=True)
    out_path = output_subdir / f"{name}.png"

    if isinstance(image_field, dict) and "bytes" in image_field:
        raw = image_field["bytes"]
        if isinstance(raw, str):
            raw = base64.b64decode(raw)
        out_path.write_bytes(raw)
        return str(out_path)

    if isinstance(image_field, bytes):
        out_path.write_bytes(image_field)
        return str(out_path)

    # PIL Image
    try:
        image_field.save(str(out_path))
        return str(out_path)
    except Exception:
        return None


def _build_image_paths(row: Dict, modality: str, img_dir: Path,
                       example_id: str) -> Dict:
    """Map raw image fields to the target schema's image_paths dict."""
    paths = {"optical": None, "sar": None}

    img = (row.get("image") or row.get("img") or row.get("pixel_values")
            or row.get("jpg") or row.get("png"))

    if modality == "rgb":
        paths["optical"] = _image_to_path(img, img_dir, example_id)
    elif modality == "sar":
        # S1 shards use 'png' field
        paths["sar"] = _image_to_path(row.get("png") or img, img_dir, example_id)
    elif modality == "optical_ms":
        # S2 shards use 'png' field
        paths["optical"] = _image_to_path(row.get("png") or img, img_dir, example_id)
    elif modality == "rgb_sar_paired":
        paths["optical"] = _image_to_path(
            row.get("image_rgb") or row.get("image") or row.get("optical"),
            img_dir, f"{example_id}_rgb")
        paths["sar"] = _image_to_path(
            row.get("image_sar") or row.get("sar"),
            img_dir, f"{example_id}_sar")

    return paths


def _raw_to_common_schema(row: Dict, modality: str, folder: str,
                          img_dir: Path, idx: int) -> Dict:
    """Convert one raw example to the target schema."""
    example_id = f"{modality}_{idx:06d}"

    # Extract question/answer — UHI uses 'question'/'groundtruth'; others use conversations
    conv = row.get("conversations") or row.get("conversation") or row.get("conversations_internlm") or row.get("conversations_about_localization")
    if conv:
        question, answer = _parse_conversations(conv)
    else:
        question = row.get("question", row.get("instruction", ""))
        answer = row.get("groundtruth", row.get("answer", row.get("output", row.get("label", ""))))
        if isinstance(question, str):
            question = re.sub(r"<image\s*/?>", "", question).strip()

    source_tag = folder.split("/")[-2] if "/" in folder else folder

    return {
        "image_paths": _build_image_paths(row, modality, img_dir, example_id),
        "metadata": _extract_metadata(row),
        "question": question,
        "answer": str(answer),
        "source_modality_tag": modality,
        "source_folder": folder,
        "source_tag": source_tag,
    }


def _expand_naip_record(row: Dict, folder: str, img_dir: Path,
                        base_idx: int) -> List[Dict]:
    """Expand one naip_vlm raw record into N schema records, one per QA turn pair.

    All output records share the same image (saved once under base_idx).
    Sensor tag is extracted from the human turn and written to metadata.
    NAIP_MAX_TURNS_PER_IMAGE caps the number of turns used (None = no cap).
    """
    turns = _parse_naip_turns(row.get("conversations_internlm", ""))
    if NAIP_MAX_TURNS_PER_IMAGE is not None:
        turns = turns[:NAIP_MAX_TURNS_PER_IMAGE]

    # Save the image once using the base index id
    image_id = f"rgb_{base_idx:06d}"
    img_field = row.get("png") or row.get("image")
    img_path  = _image_to_path(img_field, img_dir, image_id)

    records: List[Dict] = []
    for turn_i, (sensor_tag, question, answer) in enumerate(turns):
        meta = _extract_metadata(row)
        # Move sensor tag into metadata (resolution from tag, e.g. "hr_rgb_0.5" → 0.5 m)
        meta["sensor"] = sensor_tag
        m = re.search(r"([\d.]+)$", sensor_tag)  # last numeric part = GSD in metres
        if m:
            meta["resolution_m"] = float(m.group(1))
        meta["tile"] = row.get("tile", "")
        meta["naip_turn"] = turn_i  # which QA pair within this image

        records.append({
            "image_paths": {"optical": img_path, "sar": None},
            "metadata": meta,
            "question": question,
            "answer": answer,
            "source_modality_tag": "rgb",
            "source_folder": folder,
            "source_tag": "naip_vlm",
        })
    return records


def _table_to_shuffled_rows(table: pa.Table, seed: int,
                             limit: Optional[int] = None) -> List[Dict]:
    """Shuffle row indices, optionally cap at limit, then convert only those rows.

    Uses slice(i,1) instead of take() to avoid int32 offset overflow on large binary columns.
    """
    indices = list(range(len(table)))
    random.Random(seed).shuffle(indices)
    if limit is not None:
        indices = indices[:limit]
    return [table.slice(i, 1).to_pylist()[0] for i in indices]


def _inspect_shard(table: pa.Table, folder: str, n: int = 2):
    """Print full raw examples from a shard for schema discovery."""
    cols = table.column_names
    print(f"\n--- Inspecting {folder} (columns: {cols}) ---")
    rows = table.slice(0, min(n, len(table))).to_pylist()
    for i, row in enumerate(rows):
        print(f"\n  Example {i}:")
        for col in cols:
            val = row.get(col)
            if isinstance(val, (bytes, bytearray)):
                print(f"    {col}: <{len(val)} bytes>")
            elif isinstance(val, dict) and "bytes" in val:
                print(f"    {col}: <image dict, {len(val.get('bytes', b''))} bytes>")
            elif isinstance(val, str) and len(val) > 500:
                print(f"    {col}: {val[:500]}…")
            else:
                if col in ("conversations", "conversation"):
                    if isinstance(val, str):
                        try:
                            val = json.loads(val)
                        except json.JSONDecodeError:
                            pass
                    print(f"    {col}: {json.dumps(val, indent=6, default=str)}")
                else:
                    print(f"    {col}: {val}")


def build(target_total: int = 20000):
    """Step 6: load shards, inspect, map to schema, sample, split."""
    # Load paired keys if available
    paired_keys: Set[str] = set()
    paired_keys_file = OUTPUT_DIR / "paired_keys.json"
    if paired_keys_file.exists():
        paired_keys = set(json.loads(paired_keys_file.read_text()))
        print(f"Loaded {len(paired_keys)} paired keys for rgb_sar_paired")

    img_dir = OUTPUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_examples: Dict[str, List[Dict]] = defaultdict(list)
    global_idx = 0

    # Process standard modality buckets
    for modality in ["rgb", "sar", "optical_ms"]:
        folders = SELECTED_FOLDERS.get(modality, [])
        if not folders:
            print(f"[{modality}] No folders configured, skipping.")
            continue

        for folder in folders:
            local = LOCAL_DATA_DIR / folder
            if not local.exists():
                print(f"  {folder} not downloaded, skipping.")
                continue
            try:
                table = _load_shard_raw(local)
            except Exception as e:
                print(f"  FAILED to load {folder}: {e}")
                continue

            _inspect_shard(table, folder)

            is_naip = "naip_vlm" in folder
            if folder in RGB_FOLDER_QUOTA_OVERRIDES:
                quota_per_folder = RGB_FOLDER_QUOTA_OVERRIDES[folder]
            elif modality == "rgb":
                if is_naip:
                    n_naip = sum(1 for f in folders if "naip_vlm" in f)
                    quota_per_folder = max(1, NAIP_RGB_QUOTA // n_naip)
                else:
                    n_non_naip = sum(1 for f in folders if "naip_vlm" not in f)
                    override_total = sum(v for k, v in RGB_FOLDER_QUOTA_OVERRIDES.items() if k in folders)
                    n_override     = sum(1 for k in RGB_FOLDER_QUOTA_OVERRIDES if k in folders)
                    remaining_budget  = QUOTAS["rgb"] - NAIP_RGB_QUOTA - override_total
                    remaining_folders = n_non_naip - n_override
                    quota_per_folder  = max(1, remaining_budget // remaining_folders) if remaining_folders else 0
            else:
                quota_per_folder = max(1, QUOTAS.get(modality, 0) // len(folders))

            # Pass quota as limit so we only deserialise the rows we actually need.
            rows = _table_to_shuffled_rows(table, RANDOM_SEED, limit=quota_per_folder * 2)
            count = 0
            for row in rows:
                if count >= quota_per_folder:
                    break
                if is_naip:
                    expanded = _expand_naip_record(row, folder, img_dir, global_idx)
                    for rec in expanded:
                        all_examples[modality].append(rec)
                        count += 1
                        if count >= quota_per_folder:
                            break
                    global_idx += 1
                else:
                    rec = _raw_to_common_schema(row, modality, folder,
                                                img_dir, global_idx)
                    all_examples[modality].append(rec)
                    global_idx += 1
                    count += 1

            print(f"  [{modality}] {folder}: kept {count} examples"
                  + (f" (naip multi-turn, NAIP_MAX_TURNS_PER_IMAGE={NAIP_MAX_TURNS_PER_IMAGE})"
                     if is_naip else ""))

    # Process rgb_sar_paired from tile-key intersection
    if paired_keys:
        print(f"\nBuilding rgb_sar_paired from {len(paired_keys)} matched tile keys …")

        # Index S1 (SAR) rows by tile key from the selected shards
        s1_by_tile: Dict[str, Dict] = {}
        for shard in SELECTED_FOLDERS.get("sar", []):
            if not shard.endswith(".arrow"):
                continue
            shard_path = LOCAL_DATA_DIR / shard
            if not shard_path.exists():
                continue
            table = _load_shard_raw(shard_path)
            for row in table.to_pylist():
                tile = str(row.get(PAIRING_KEY_FIELD, ""))
                if tile in paired_keys:
                    s1_by_tile[tile] = row
        print(f"  S1 rows indexed by tile: {len(s1_by_tile)}")

        # Walk S2 (optical) shards and match
        paired_quota = min(QUOTAS.get("rgb_sar_paired", 2000), len(paired_keys))
        count = 0
        for shard in SELECTED_FOLDERS.get("optical_ms", []):
            if not shard.endswith(".arrow"):
                continue
            shard_path = LOCAL_DATA_DIR / shard
            if not shard_path.exists():
                continue
            table = _load_shard_raw(shard_path)
            s2_rows = _table_to_shuffled_rows(table, RANDOM_SEED, limit=paired_quota * 4)
            for row in s2_rows:
                if count >= paired_quota:
                    break
                tile = str(row.get(PAIRING_KEY_FIELD, ""))
                if tile not in s1_by_tile:
                    continue
                s1_row = s1_by_tile[tile]
                merged = dict(row)
                merged["image_rgb"] = merged.get("png") or merged.get("image")
                merged["image_sar"] = s1_row.get("png") or s1_row.get("image")
                rec = _raw_to_common_schema(merged, "rgb_sar_paired",
                                            BIGEARTHNET_RGB_FOLDER, img_dir,
                                            global_idx)
                all_examples["rgb_sar_paired"].append(rec)
                global_idx += 1
                count += 1
            if count >= paired_quota:
                break

        print(f"  [rgb_sar_paired] kept {count} examples")

    # Enforce per-modality quotas
    combined: List[Dict] = []
    for modality, examples in all_examples.items():
        quota = QUOTAS.get(modality, len(examples))
        random.shuffle(examples)
        take = examples[:quota]
        print(f"[{modality}] final: {len(take)} / {len(examples)} available (quota {quota})")
        combined.extend(take)

    random.shuffle(combined)

    # 70/15/15 split
    n = len(combined)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    splits = {
        "train": combined[:train_end],
        "val": combined[train_end:val_end],
        "test": combined[val_end:],
    }

    for split_name, items in splits.items():
        out_path = OUTPUT_DIR / f"{split_name}.jsonl"
        with open(out_path, "w") as fh:
            for item in items:
                fh.write(json.dumps(item, default=str) + "\n")
        print(f"Wrote {len(items)} → {out_path}")

    print(f"\nTotal dataset: {n} examples (target was {target_total})")


# ---------------------------------------------------------------------------
# Step 7 — VALIDATE (spot_check.html)
# ---------------------------------------------------------------------------
def validate():
    """Generate spot_check.html with 25 random examples across all modality tags."""
    train_file = OUTPUT_DIR / "train.jsonl"
    if not train_file.exists():
        print("No train.jsonl found — run `build` first.")
        return

    records: List[Dict] = []
    for split in ["train", "val", "test"]:
        p = OUTPUT_DIR / f"{split}.jsonl"
        if p.exists():
            with open(p) as fh:
                for line in fh:
                    records.append(json.loads(line))

    # Sample up to 25, ensuring each modality tag is represented
    by_mod: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_mod[r["source_modality_tag"]].append(r)

    sampled: List[Dict] = []
    n_mods = len(by_mod)
    per_mod = max(1, 25 // n_mods) if n_mods else 25
    for mod, recs in by_mod.items():
        random.shuffle(recs)
        sampled.extend(recs[:per_mod])

    random.shuffle(sampled)
    sampled = sampled[:25]

    # Build HTML
    rows_html: List[str] = []
    for i, rec in enumerate(sampled):
        img_cells = []
        for slot in ["optical", "sar"]:
            img_path = (rec.get("image_paths") or {}).get(slot)
            if img_path and Path(img_path).exists():
                with open(img_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()
                img_cells.append(
                    f'<td><strong>{slot}</strong><br>'
                    f'<img src="data:image/png;base64,{b64}" '
                    f'style="max-width:180px;max-height:180px;"></td>'
                )
            else:
                img_cells.append(f'<td><strong>{slot}</strong><br><em>null</em></td>')

        rows_html.append(f"""
        <tr>
          <td>{i+1}</td>
          <td><code>{rec['source_modality_tag']}</code></td>
          {''.join(img_cells)}
          <td style="max-width:300px;">{rec.get('question','')[:300]}</td>
          <td style="max-width:300px;">{rec.get('answer','')[:300]}</td>
          <td><small>{rec.get('source_folder','')}</small></td>
        </tr>""")

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Spot Check — EarthDial Mini Dataset</title>
<style>
  body {{ font-family: sans-serif; margin: 20px; }}
  table {{ border-collapse: collapse; width: 100%; }}
  td, th {{ border: 1px solid #ccc; padding: 6px; vertical-align: top;
            font-size: 13px; }}
  img {{ border: 1px solid #999; }}
</style></head><body>
<h1>Spot Check — 25 Samples</h1>
<table>
<tr><th>#</th><th>Modality</th><th>Optical</th><th>SAR</th>
    <th>Question</th><th>Answer</th><th>Source</th></tr>
{''.join(rows_html)}
</table></body></html>"""

    out = OUTPUT_DIR / "spot_check.html"
    out.write_text(html)
    print(f"Wrote {out} with {len(sampled)} examples.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build 20K modality-balanced EarthDial subset (Version B)")
    parser.add_argument(
        "stage",
        choices=["explore", "plan", "download", "pair_index",
                 "temporal_audit", "build", "validate"],
    )
    parser.add_argument("--target", type=int, default=20000)
    args = parser.parse_args()

    dispatch = {
        "explore": explore,
        "plan": plan,
        "download": download,
        "pair_index": pair_index,
        "temporal_audit": temporal_audit,
        "build": lambda: build(target_total=args.target),
        "validate": validate,
    }
    dispatch[args.stage]()
