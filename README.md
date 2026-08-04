# Multimodal Fusion for Remote Sensing

A comprehensive framework for building, processing, and fine-tuning multimodal vision-language models on remote sensing datasets.

**Status:** ✅ Active development | Latest: EarthDial-Mini (19,995 examples, 4 modalities)

---

## Overview

This repository contains tools and workflows for:
- **Selective data curation** from large remote sensing datasets (HuggingFace hub)
- **Multimodal dataset assembly** (RGB, SAR, optical multispectral, paired cross-modal)
- **Schema standardization** (InternVL-style conversation format for VLM fine-tuning)
- **Reproducible pipelines** with fixed seeds and verifiable quotas
- **Quality assurance** (overlap detection, ceiling validation, spot-checking)

**Current focus:** Building instruction-tuning datasets that force models to learn true multimodal reasoning (SAR, optical, paired) rather than falling back to RGB-dominant patterns.

---

## Quick Start

### Prerequisites
- Python 3.9+
- PyArrow, HuggingFace Hub, Pillow, NumPy
- ~100 GB disk space (for downloads + outputs)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/multimodal-fusion-remote-sensing.git
cd multimodal-fusion-remote-sensing
pip install -r requirements.txt
```

### Build EarthDial-Mini Dataset (7 stages)

```bash
cd scripts/

# 1. Explore repo structure & bucket by modality
python3 build_dataset_new.py explore

# 2. Review proposed quota allocation
python3 build_dataset_new.py plan

# 3. Download selected folders (~58 GB)
python3 build_dataset_new.py download

# 4. Compute S1/S2 pairing ceiling
python3 build_dataset_new.py pair_index

# 5. (Optional) Check temporal overlap
python3 build_dataset_new.py temporal_audit

# 6. Build dataset: load → shuffle → quota → schema → split
python3 build_dataset_new.py build --target 20000

# 7. Generate spot-check HTML (visual validation)
python3 build_dataset_new.py validate
```

### Output
```
track_a_mini/
├── train.jsonl      (13,996 examples)
├── val.jsonl        (2,999 examples)
├── test.jsonl       (3,000 examples)
├── images/          (19,995 PNG files)
├── paired_keys.json (9,071 S1/S2 tile pairs)
└── spot_check.html  (24-sample visual review)
```

---

## Dataset Specifications

| Bucket | Quota | Achieved | Task Types |
|---|---|---|---|
| RGB | 8,000 | 7,999 | Classification, captioning, VQA, multi-turn dialog |
| SAR (Sentinel-1) | 6,000 | 6,000 | Localization, bbox reasoning, spatial VQA |
| Optical MS (Sentinel-2) | 4,000 | 3,996 | Localization, multispectral VQA, EuroSAT classification |
| RGB+SAR Paired | 2,000 | 2,000 | Cross-modal reasoning, tile matching |
| **Total** | **20,000** | **19,995** | Multi-task instruction-following |

**Schema:** InternVL-style JSON conversations
```json
{
  "image_paths": {"optical": "path.png", "sar": null},
  "metadata": {"sensor": "hr_rgb_0.5", "resolution_m": 0.5},
  "question": "What is the road like...",
  "answer": "The road appears to be...",
  "source_modality_tag": "rgb",
  "source_folder": "stage1/naip_vlm/..."
}
```

---

## Key Features

### ✅ Modality Diversity
- **RGB:** NWPU-RESISC45, UC Merced, NAIP aerial imagery
- **SAR:** Sentinel-1 VH-polarization with localization & VQA
- **Optical MS:** Sentinel-2 RGB + EuroSAT 10-class classification
- **Paired:** 9,071 verified S1/S2 tile intersections

### ✅ Instruction Diversity
- Classification (45 NWPU, 21 UC Merced, 10 EuroSAT classes)
- Image captioning (NWPU, UC Merced captions)
- Visual QA (UC Merced: 57K → 857 sampled with uniform shuffle)
- Multi-turn dialog (NAIP: 4,139 images → 11,227 splits, capped at 2 turns/image)
- Spatial localization & bounding-box reasoning (Sentinel-1/2)

### ✅ Quality Assurance
- **Overlap detection:** 0% image duplication across UCM 3-way (Classification, Captions, VQA)
- **Ceiling verification:** 9,071 S1/S2 pairs (vs. 2,000 quota, 22% utilization)
- **Shuffle validation:** Post-shuffle unique-image count matches theoretical expectation (birthday problem)
- **Schema mismatch fallback:** EuroSAT mixed schemas handled gracefully (jpg shards only)
- **Spot-check HTML:** 24 random samples for visual validation

### ✅ Reproducibility
- **Fixed seed:** 42 throughout (shuffle, sampling)
- **Verifiable quotas:** All 23 folders have explicit row counts pre-download
- **PyArrow IPC:** No HF datasets (PIL crash risk) — pure Arrow binary reading
- **Lazy deserialization:** Only needed rows loaded (57K UCM_VQA example: ×100 memory savings)

### ✅ Robustness
- **PyArrow offset overflow fix:** slice-per-row instead of take() for large binary columns
- **EuroSAT schema mismatch fix:** concat fallback on mixed schemas
- **Row-level quota:** No folder-size assumptions; works for 857 or 57K rows
- **Escape hatch:** GeoChat part1 dropped, part2 override absorbs quota

---

## Technical Pipeline

### Stage 1: Explore
List HF repo files, bucket by modality keywords. Output: file list + folder heuristics.

### Stage 2: Plan
Print selected folders & quotas for human review.

### Stage 3: Download
Selective `snapshot_download` of 23 folders (58.4 GB via HF API).

### Stage 4: Pair Index
Compute tile-key intersection (S1 × S2) for cross-modal pairing. Verified ceiling: 9,071 pairs.

### Stage 5: Temporal Audit
(Optional) Check temporal/change-detection shards for overlap. Skipped if no temporal folders selected.

### Stage 6: Build
- Load shards (PyArrow IPC)
- **Shuffle rows** (seed=42) before quota → uniform sampling
- Apply per-folder quotas
- Expand NAIP multi-turn (cap at 2 QA per image)
- Write images + JSONL
- 70/15/15 train/val/test split

**Key fixes:**
- Lazy row deserialization (limit param)
- PyArrow offset overflow workaround
- EuroSAT schema mismatch fallback
- Image field fallback chain

### Stage 7: Validate
Generate spot_check.html with 25 random samples per modality tag.

---

## Design Decisions

| Challenge | Solution |
|---|---|
| NAIP dominance (41.6% of rgb) | NAIP_RGB_QUOTA=2,000 (25% cap); split remaining 6K among 6 non-NAIP folders |
| GeoChat duplicates | Drop part1 (NWPU); use part2 (LRBEN) with 1,714-record override |
| UCM 3-way overlap risk | Verified 0% image duplication via sha256; kept all 3 for diverse instructions |
| Sequential sampling bias | Shuffle with seed=42 before quota truncation |
| PyArrow int32 offset overflow | Use per-row slice() instead of take() for large binary columns |
| EuroSAT mixed schemas | Fallback: concat only jpg-schema shards; skip tif_ms |
| HF datasets PIL crash | Pure PyArrow IPC (pa.memory_map + ipc.open_stream) |
| 57K row deserialization | Lazy limit param in _table_to_shuffled_rows (~100× memory savings) |

---

## File Structure

```
multimodal-fusion-remote-sensing/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore patterns
├── LICENSE                            # MIT License
│
├── scripts/
│   └── build_dataset_new.py           # Main pipeline (7 stages)
│
├── docs/
│   ├── DATASET.md                     # Detailed dataset documentation
│   └── ARCHITECTURE.md                # (Planned) Technical architecture guide
│
├── outputs/
│   ├── track_a_mini/
│   │   ├── train.jsonl                # Training data (13,996 ex)
│   │   ├── val.jsonl                  # Validation data (2,999 ex)
│   │   ├── test.jsonl                 # Test data (3,000 ex)
│   │   ├── images/                    # 19,995 PNG images
│   │   ├── paired_keys.json           # S1/S2 tile pairs
│   │   └── spot_check.html            # Visual validation (24 samples)
│   └── (future versions: track_a_v2, track_b_thermal, etc.)
│
└── .git/                              # Git repository
```

---

## Usage Examples

### Load & Iterate Dataset

```python
import json
from pathlib import Path
from PIL import Image

dataset_root = Path("outputs/track_a_mini")

# Load training examples
with open(dataset_root / "train.jsonl") as f:
    for line in f:
        record = json.loads(line)
        
        # Load image
        img_path = dataset_root / record["image_paths"]["optical"]
        img = Image.open(img_path)
        
        # Extract instruction
        question = record["question"]
        answer = record["answer"]
        modality = record["source_modality_tag"]
        
        print(f"[{modality}] Q: {question[:60]}...\nA: {answer[:60]}...\n")
```

### Fine-Tune with InternVL / LLaVA

```python
# Pseudocode: load dataset, format for trainer
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer

model = AutoModelForCausalLM.from_pretrained("OpenGVLab/InternVL-Chat-V1-5")
train_dataset = load_multimodal_dataset("outputs/track_a_mini/train.jsonl")

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    num_train_epochs=3,
    learning_rate=2e-5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)

trainer.train()
```

### Zero-Shot Evaluation

```python
# Evaluate on test set by modality
from collections import defaultdict

test_by_modality = defaultdict(list)
with open("outputs/track_a_mini/test.jsonl") as f:
    for line in f:
        record = json.loads(line)
        modality = record["source_modality_tag"]
        test_by_modality[modality].append(record)

# Per-modality metrics
for modality, examples in test_by_modality.items():
    print(f"\n{modality}: {len(examples)} test examples")
    # Your evaluation logic here
```

---

## Roadmap

- [ ] **v2.0:** Expand to 50K examples (add thermal, temporal_pair buckets)
- [ ] **v2.0:** Add GeoChat all-parts (cross-validate all 4 parts)
- [ ] **v2.1:** Multi-turn dialog expansion (NAIP: remove 2-turn cap)
- [ ] **v2.1:** In-domain evaluation: classification accuracy per dataset
- [ ] **v3.0:** Cross-modal contrastive pairs (S1/S2 without instruction)
- [ ] **Documentation:** Architecture guide, fine-tuning recipes, evaluation benchmarks
- [ ] **Tools:** JSONL validation, image integrity check, metadata analyzer

---

## Contributing

This is an active research project. To contribute:

1. Fork the repository
2. Create a branch (`git checkout -b feature/new-modality`)
3. Add dataset improvements, fixes, or new stages
4. Update `DATASET.md` with any changes
5. Submit a pull request

---

## License

MIT License — see [LICENSE](LICENSE) file.

---

## Citation

If you use EarthDial-Mini in your research, please cite:

```bibtex
@dataset{earthdial_mini_2026,
  title={EarthDial-Mini: Curated 20K Multimodal Remote Sensing Instruction Dataset},
  author={[Your Name]},
  year={2026},
  url={https://github.com/YOUR_USERNAME/multimodal-fusion-remote-sensing},
  note={Built from akshaydudhane/EarthDial-Dataset}
}
```

Also cite the original EarthDial:

```bibtex
@dataset{akshaydudhane_earthdial,
  title={EarthDial-Dataset},
  author={Dudhane, Akshay and others},
  url={https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset}
}
```

---

## Support

For issues or questions:
- Open a GitHub issue
- Check [DATASET.md](docs/DATASET.md) for detailed pipeline documentation
- Review [spot_check.html](outputs/track_a_mini/spot_check.html) for data quality samples

---

**Last updated:** 2026-08-04  
**Maintainer:** [Your Name]
