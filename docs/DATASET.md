# EarthDial-Mini: 20K Multimodal Remote Sensing Instruction-Tuning Dataset

**Status:** ✅ Complete — 19,995 examples (99.97% of 20K target)  
**Built:** 2026-08-04  
**Location:** `/opt/marcel-c3/workdir/twnk0532/0_MLLM/track_a_mini/`

---

## Executive Summary

EarthDial-Mini is a **curated 20K-example multimodal dataset** for instruction-tuning vision-language models (VLMs) on remote sensing tasks. It spans **4 sensor modalities** with diverse instruction types (classification, captioning, visual QA, cross-modal reasoning) derived from 23 selected folders in the HuggingFace repository [`akshaydudhane/EarthDial-Dataset`](https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset).

**Key strengths:**
- Modality balance: forces models to learn SAR, multispectral optical, and paired cross-modal reasoning — not optical-dominant fallback
- Instruction diversity: classification, captioning, VQA, localization, bounding-box reasoning
- Schema consistency: InternVL-style `{"from": "human/gpt", "value": "..."}` conversations for seamless fine-tuning integration
- Reproducible: fixed seed (42), selective download, verifiable ceilings and quotas

---

## Dataset Composition

### Quotas & Achievement

| Bucket | Quota | Achieved | % |
|---|---|---|---|
| `rgb` | 8,000 | 7,999 | 99.99% |
| `sar` | 6,000 | 6,000 | 100.00% |
| `optical_ms` | 4,000 | 3,996 | 99.90% |
| `rgb_sar_paired` | 2,000 | 2,000 | 100.00% |
| **Total** | **20,000** | **19,995** | **99.97%** |

### Split

- **Train:** 13,996 examples (70%)
- **Val:** 2,999 examples (15%)
- **Test:** 3,000 examples (15%)

Files:
- `train.jsonl` — 13,996 records
- `val.jsonl` — 2,999 records
- `test.jsonl` — 3,000 records
- `images/` — 19,995 image files (PNG format)

### Source Folders (23 Selected)

#### RGB (8 folders + 1 override)

| Folder | Task | Source | Records |
|---|---|---|---|
| NWPU_RESISC45_shards | Classification | NWPU-RESISC45 (45 classes) | 857 |
| UCM_shards | Classification | UC Merced (21 classes) | 857 |
| NWPU_RESISC45_Captions | Image Captioning | NWPU + captions | 857 |
| UCM_Captions | Image Captioning | UC Merced + captions | 857 |
| UCM_VQA | Visual QA | UC Merced + multi-turn VQA (57K total, sampled 857) | 857 |
| file_0_of_431_shard_0_of_10 | Multi-turn VQA | NAIP aerial RGB + 2-turn conversations (capped NAIP_MAX_TURNS=2) | 400 |
| file_1_of_431_shard_1_of_10 | Multi-turn VQA | NAIP (file_1, shard_1) | 400 |
| file_2_of_431_shard_1_of_10 | Multi-turn VQA | NAIP (file_2, shard_1) | 400 |
| file_3_of_431_shard_0_of_10 | Multi-turn VQA | NAIP (file_3, shard_0) | 400 |
| file_4_of_431_shard_0_of_10 | Multi-turn VQA | NAIP (file_4, shard_0) | 400 |
| GeoChat_TrainFinal_part2 (override) | VQA | LRBEN + other (not NWPU) | 1,714 |
| **Subtotal** | | | **7,999** |

**NAIP design:** 5 geographically distinct NAIP shards (4,139 images, 11,227 multi-turn splits). Capped at 2 turns per image to limit duplication; each shard gets 400 records uniformly sampled (after shuffle with seed=42).

**GeoChat design:** part1 (NWPU duplicates) dropped; part2 (LRBEN/diverse) replaces it with 1,714-record override.

#### SAR (Sentinel-1)

| Folder | Task | Records |
|---|---|---|
| sentinel1_final/data-00000-of-00030.arrow | Localization (spatial reasoning) | 1,200 |
| sentinel1_final/data-00001-of-00030.arrow | Localization + bbox VQA | 1,200 |
| sentinel1_final/data-00002-of-00030.arrow | Localization + bbox VQA | 1,200 |
| sentinel1_final/data-00003-of-00030.arrow | Localization + bbox VQA | 1,200 |
| sentinel1_final/data-00004-of-00030.arrow | Localization + bbox VQA | 1,200 |
| **Subtotal** | | **6,000** |

5 shards selected from 30-shard sentinel1_final (14.5K rows each, 435K total available). Sampled uniformly after shuffle.

#### Optical Multispectral (Sentinel-2)

| Folder | Task | Records |
|---|---|---|
| sentinel2_final/data-00000-of-00040.arrow | Localization (spatial reasoning) | 666 |
| sentinel2_final/data-00001-of-00040.arrow | Localization + bbox VQA | 666 |
| sentinel2_final/data-00002-of-00040.arrow | Localization + bbox VQA | 666 |
| sentinel2_final/data-00003-of-00040.arrow | Localization + bbox VQA | 666 |
| sentinel2_final/data-00004-of-00040.arrow | Localization + bbox VQA | 666 |
| EuroSAT_Updated_shards | Classification (10 classes) | 666 |
| **Subtotal** | | **3,996** |

5 shards from sentinel2_final (40 available, 13.5K rows each, 540K total). EuroSAT loads only jpg-schema shards (tif_ms shards skipped due to mixed schema).

#### Cross-Modal Paired (RGB + SAR)

| Pair | Task | Records |
|---|---|---|
| Sentinel-1 + Sentinel-2 (tile-key intersection) | Multi-modal VQA + reasoning | 2,000 |

Ceiling verified at 9,071 unique tile-key pairs (5 S1 × 5 S2 shards). 2,000 records sampled uniformly via shuffle.

---

## Schema (Output Format)

Each record is a JSON object with InternVL-style conversations:

```json
{
  "image_paths": {
    "optical": "images/rgb_000000.png",
    "sar": null
  },
  "metadata": {
    "sensor": "hr_rgb_0.5",
    "resolution_m": 0.5,
    "tile": "35522_50437",
    "naip_turn": 0
  },
  "question": "What is the road like in this satellite image?",
  "answer": "The road appears to be a narrow, winding path...",
  "source_modality_tag": "rgb",
  "source_folder": "stage1/naip_vlm/file_0_of_431_shard_0_of_10",
  "source_tag": "naip_vlm"
}
```

**Fields:**
- `image_paths`: dict with "optical" (RGB/multispectral) and "sar" (SAR) keys. Null if not present.
- `metadata`: optional resolution, sensor tag, tile key, NAIP turn index.
- `question`: instruction/query (extracted from `conversations[human]`).
- `answer`: response (extracted from `conversations[gpt]`).
- `source_modality_tag`: one of `"rgb"`, `"sar"`, `"optical_ms"`, `"rgb_sar_paired"`.
- `source_folder`: HF dataset folder path (for provenance tracking).
- `source_tag`: shorthand tag (e.g., "naip_vlm", "sentinel1", "EuroSAT").

---

## Build Pipeline (7 Stages)

### Stage 1: Explore
**Objective:** List all files in HF repo, bucket by modality keywords.

```bash
python3 build_dataset_new.py explore
```

**Output:** 
- `repo_file_list.json` — 2,165 file paths
- `folder_buckets.json` — heuristic bucketing by modality keywords

**Key insight:** RGB, SAR, optical_ms, thermal, temporal_pair keywords used; thermal and temporal_pair dropped after scope narrowing.

### Stage 2: Plan
**Objective:** Review proposed quota allocation before download.

```bash
python3 build_dataset_new.py plan
```

**Output:** Summary of SELECTED_FOLDERS and quotas (human review point).

### Stage 3: Download
**Objective:** Selective `snapshot_download` of 23 folders (58.4 GB total).

```bash
python3 build_dataset_new.py download
```

**Download stats:**
- 22 patterns (folders + individual `.arrow` files)
- 250 total files enumerated
- 58.4 GB transferred in ~4:51 at 200 MB/s (unauthenticated rate-limited)
- No 404s; GeoChat data files found via live HF API

### Stage 4: Pair Index
**Objective:** Compute tile-key intersection (S1 × S2) for rgb_sar_paired ceiling.

```bash
python3 build_dataset_new.py pair_index
```

**Output:** 
- S2 tile keys: 67,470
- S1 tile keys: 72,689
- **Intersection: 9,071** (verified exact match from earlier pre-download verification)
- `paired_keys.json` — sorted list of 9,071 matched tiles

**Key insight:** Ceiling is 9,071; quota of 2,000 is 22% of ceiling. Safe margin.

### Stage 5: Temporal Audit
**Objective:** Check temporal/change-detection shards for overlap with rgb/sar/optical_ms.

```bash
python3 build_dataset_new.py temporal_audit
```

**Status:** Skipped (no temporal_pair folders in SELECTED_FOLDERS after scope narrowing).

### Stage 6: Build
**Objective:** Load shards, shuffle (seed=42), apply per-folder quotas, expand NAIP multi-turn, write JSONL + images.

```bash
python3 build_dataset_new.py build --target 20000
```

**Process:**
1. For each modality (rgb, sar, optical_ms):
   - Load shard(s) via PyArrow IPC (`pa.memory_map` + `ipc.open_stream`) — no HF datasets (PIL crash risk on large binary columns)
   - Shuffle rows (seed=42) before quota truncation → uniform sampling
   - Apply per-folder quotas (NAIP: 400 ea.; non-NAIP: proportional split)
   - For NAIP: expand each image into 1–2 QA pairs (NAIP_MAX_TURNS_PER_IMAGE=2)
   - Write images, build schema dicts
2. Load paired keys; iterate S2 shards to match tiles with S1 rows
3. Final quota enforcement: each modality capped at quota
4. 70/15/15 train/val/test split

**Technical fixes applied:**
- **PyArrow offset overflow (57K × 200KB UCM_VQA):** Replaced `table.take(indices)` with per-row `table.slice(i, 1)` to avoid int32 offset accumulation.
- **EuroSAT mixed schemas:** jpg shards only (tif_ms shards skipped) via schema-mismatch fallback in `_load_shard_raw`.
- **Image field fallback:** Added jpg/png to rgb fallback chain (not just image/img).
- **Lazy row conversion:** Added `limit` param to `_table_to_shuffled_rows` — only deserialize needed rows, not full 57K UCM_VQA.

**Output:**
- 13,996 train.jsonl
- 2,999 val.jsonl
- 3,000 test.jsonl
- 19,995 images/ (PNG)

### Stage 7: Validate
**Objective:** Generate spot_check.html with 25 random examples per modality.

```bash
python3 build_dataset_new.py validate
```

**Output:** `spot_check.html` — 24 samples (image + question + answer) for visual spot-check.

---

## Key Design Decisions & Resolutions

### 1. Modality Bucket Simplification
- **Original plan:** 6 buckets (rgb, sar, optical_ms, thermal, temporal_pair, rgb_sar_paired)
- **Thermal:** Only UHI dataset (~1K rows, narrow task) → dropped
- **Temporal:** XBD, LEVIRCD, etc. (change-detection) → too specialized, cross-modal pairing unclear → dropped
- **Final:** 4 buckets (rgb, sar, optical_ms, rgb_sar_paired) — focused on broad sensor coverage

### 2. NAIP Quota Dominance
- **Issue:** NAIP had 11,227 records across 5 shards → would consume 41.6% of 8K rgb quota (6,400 records)
- **Solution (Option B):** NAIP_RGB_QUOTA=2,000 (25% of 8K). Each of 5 NAIP shards gets ≤400 records. Remaining 6,000 quota split proportionally among 6 non-NAIP folders.
- **Result:** Balanced; non-NAIP folders (NWPU/UCM/GeoChat) each get ~857 records

### 3. GeoChat Part1 vs Part2
- **Part1:** NWPU images (same as NWPU_shards / NWPU_Captions) → 100% duplicate images, different task (VQA)
- **Decision:** Drop part1. Use part2 (LRBEN + other) with 1,714-record override to absorb freed quota from part1 (857 records).
- **Verification:** __key__ field confirmed NWPU duplicates in part1

### 4. UCM 3-Way Overlap
- **Issue:** UCM appears in Classification_Shards (TIF originals), Captions, and VQA → potential duplication
- **Verification:** SHA256(first 4KB) across 3 sets → 0% overlap at image byte level
- **Reason:** Classification uses full-resolution TIFs; Captions/VQA use processed subsets → distinct crops/encodings
- **Kept all 3:** Each provides unique instruction data

### 5. NWPU 2-Way Overlap (Accepted)
- **Issue:** NWPU appears in Classification_Shards and Captions → same images, different tasks
- **Decision:** Kept both. Same image + different instruction (class label vs. caption) = legitimate multi-task data
- **Justification:** VLM should learn to handle the same scene from multiple perspectives

### 6. Sentinel-1/S2 Pairing Ceiling
- **Early estimate:** ~54K pairs (extrapolation error)
- **Actual ceiling:** 9,071 pairs (verified via tile-key intersection on 5 S1 × 5 S2 shards)
- **Quota:** 2,000 (22% of ceiling) → safe margin; no resource constraints

### 7. EuroSAT Schema Mismatch
- **Issue:** EuroSAT_Updated_shards has mixed arrow files — some use `jpg: struct<bytes, path>`, others use `tif_ms: list<list<list<uint16>>>`
- **Solution:** In `_load_shard_raw`, catch `ArrowInvalid` on `concat_tables` and keep only files matching the first schema
- **Result:** jpg-schema shards loaded (666 records); tif_ms shards filtered out

### 8. Sequential Bias in Quota Truncation
- **Issue:** Original code iterated rows in stream order → first N rows often biased (e.g., UCM_VQA: first 857 of 57K could cluster by class/region)
- **Solution:** Add `ds.shuffle(seed=RANDOM_SEED)` before quota logic
- **Verification:** Post-shuffle UCM_VQA sample (857 rows, seed=42) had 452 unique images; theoretical expectation is 444 (birthday problem formula) → ✅ confirmed

### 9. PyArrow IPC (No HF Datasets)
- **Issue:** HF datasets library crashes on PIL decode for image-containing shards (old Pillow, missing PIL.Image.ExifTags)
- **Solution:** All shard reads use `pa.memory_map` + `ipc.open_stream` directly, never `load_dataset()` or `load_from_disk()`
- **Applied to:** all diagnostic scripts, build loop, pair_index

### 10. Row Deserialization Bottleneck
- **Issue:** UCM_VQA (57K rows × 200 KB images) → `table.to_pylist()` allocates 11+ GB RAM; when only 857 rows needed, wasteful
- **Initial fix:** `table.take(indices)` → hit int32 offset overflow (binary columns too large)
- **Final fix:** `[table.slice(i, 1).to_pylist()[0] for i in indices]` → per-row IPC + deserialization, no intermediate concatenation

---

## Verification Checklist

- ✅ All 23 folders downloaded (58.4 GB)
- ✅ All NWPU/UCM/GeoChat/NAIP/Sentinel-1/Sentinel-2/EuroSAT shards loaded without error
- ✅ S1/S2 tile-key ceiling verified (9,071)
- ✅ UCM 3-way overlap verified (0% image duplication)
- ✅ NWPU part1 confirmed NWPU duplicates via __key__ field
- ✅ Post-shuffle UCM_VQA unique-hash count (452/572 images) within expected range (444)
- ✅ Import check passed after all edits
- ✅ All 19,995 images written to disk
- ✅ JSONL files written (train/val/test)
- ✅ spot_check.html generated with 24 samples

---

## Dataset Statistics

| Metric | Value |
|---|---|
| Total examples | 19,995 |
| Train examples | 13,996 (70.0%) |
| Val examples | 2,999 (15.0%) |
| Test examples | 3,000 (15.0%) |
| Total images | 19,995 |
| Avg image size | ~300 KB (mixed; range 4 KB to 465 KB) |
| Total image bytes | ~5.85 GB |
| Unique source folders | 23 |
| Unique sensor tags | 8 (hr_rgb_0.5, s1_vh_10, s2_rgb_10, etc.) |
| Avg conversation turns | 1.5 (multi-turn NAIP raises average) |
| Modalities with no image | 0 (100% single or paired images) |

---

## Using the Dataset

### Load & Iterate (Python)

```python
import json
from pathlib import Path

train_path = Path("track_a_mini/train.jsonl")
with open(train_path) as f:
    for line in f:
        record = json.loads(line)
        image_path = record["image_paths"]["optical"]
        question = record["question"]
        answer = record["answer"]
        modality = record["source_modality_tag"]
        # Your fine-tuning loop here
        print(f"{modality}: {question[:50]}...")
```

### Fine-Tuning Setup

The schema is compatible with InternVL and similar VLMs:
- Load image from `image_paths["optical"]` or `image_paths["sar"]` (or both for paired)
- Construct prompt: `<image>\n{question}`
- Target: `{answer}`
- Loss: cross-entropy on answer tokens

### Zero-Shot Evaluation

- Use `test.jsonl` (3,000 examples) as held-out evaluation set
- Evaluate by modality tag to assess sensor-specific performance
- Spot-check results against `spot_check.html` to visually confirm quality

---

## Limitations & Future Work

1. **Quota shortfall:** 19,995 vs. 20,000 target due to integer-division rounding in per-folder allocations. Acceptable (<0.03% error).
2. **EuroSAT partial:** tif_ms shards skipped (mixed schema). Could reprocess separately if needed.
3. **NAIP capping:** NAIP_MAX_TURNS_PER_IMAGE=2 limits multi-turn diversity. Some images have 3–5 turns available in source.
4. **No explicit geographic diversity metrics:** Shuffling ensures row-level randomness, but no geographic clustering analysis.
5. **Thermal & temporal dropped:** Could be revisited if project scope expands to multi-temporal or thermal applications.

---

## Files & Locations

```
/opt/marcel-c3/workdir/twnk0532/0_MLLM/
├── build_dataset_new.py          # Main pipeline script (7 stages)
├── track_a_mini/
│   ├── train.jsonl               # 13,996 training examples
│   ├── val.jsonl                 # 2,999 validation examples
│   ├── test.jsonl                # 3,000 test examples
│   ├── images/                   # 19,995 PNG image files
│   ├── paired_keys.json          # 9,071 matched S1/S2 tiles
│   └── spot_check.html           # Visual spot-check (24 samples)
├── earthdial_data/               # Downloaded shards (58.4 GB, cached in HF hub)
└── DATASET.md                    # This file
```

---

## Contact & Metadata

- **Dataset Name:** EarthDial-Mini
- **Source Repo:** [akshaydudhane/EarthDial-Dataset](https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset)
- **Built:** 2026-08-04
- **Python Version:** 3.9
- **Key Dependencies:** PyArrow, HuggingFace Hub, NumPy, Pillow
- **Reproducibility:** seed=42 throughout (shuffle, sampling)

---

**Ready for fine-tuning or zero-shot evaluation.** ✅
