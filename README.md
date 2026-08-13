# Multimodal Fusion for Remote Sensing

A complete pipeline for curating multimodal remote sensing datasets, fine-tuning vision-language models (Qwen2.5-VL-7B and InternVL3.5-8B) with LoRA, and rigorously evaluating whether these models actually use visual information through a five-test ablation study.

**Key finding:** Both models overwhelmingly ignore images for paired optical+SAR data — producing nearly identical outputs with and without visual input. Fine-tuning makes this worse, not better.

---

## Table of Contents

- [Overview](#overview)
- [Dataset: EarthDial-Mini](#dataset-earthdial-mini)
- [Models and Fine-Tuning](#models-and-fine-tuning)
- [Evaluation Results](#evaluation-results)
- [Phase 4: Ablation Study](#phase-4-ablation-study)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
- [Citation](#citation)

---

## Overview

This project investigates whether multimodal vision-language models genuinely learn cross-modal reasoning from remote sensing data, or simply rely on text. The pipeline consists of four phases:

1. **Dataset curation** — Build a 20K-example multimodal instruction-tuning dataset from EarthDial (RGB, SAR, optical multispectral, paired cross-modal)
2. **LoRA fine-tuning** — Three progressive training configurations per model (image-only, image+metadata, full fusion with oversampling)
3. **Evaluation** — Automated metrics across modalities and task types
4. **Ablation study** — Five diagnostic tests that decompose whether models encode, attend to, and causally use image information

---

## Dataset: EarthDial-Mini

Built from [akshaydudhane/EarthDial-Dataset](https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset) via a 7-stage pipeline (`scripts/build_dataset_new.py`).

| Modality | Quota | Achieved | Task Types |
|---|---|---|---|
| RGB | 8,000 | 7,999 | Classification, captioning, VQA, multi-turn dialog |
| SAR (Sentinel-1) | 6,000 | 6,000 | Localization, bbox reasoning, spatial VQA |
| Optical MS (Sentinel-2) | 4,000 | 3,996 | Localization, multispectral VQA, EuroSAT classification |
| RGB+SAR Paired | 2,000 | 2,000 | Cross-modal reasoning, tile matching |
| **Total** | **20,000** | **19,995** | |

Split: 70/15/15 train/val/test (13,996 / 2,999 / 3,000 examples).

A v4 paired-only dataset (`track_a_mini_paired_v4/`) was also built with ~1,200 examples for targeted cross-modal training.

---

## Models and Fine-Tuning

### Models

| Model | Architecture | Parameters | Image Processing |
|---|---|---|---|
| **Qwen2.5-VL-7B-Instruct** | Qwen2.5-VL | 7B | `AutoProcessor` + `process_vision_info` |
| **InternVL3.5-8B** | InternVL3 | 8B | Dynamic 448x448 tiling + `model.chat()` API |

### LoRA Training Configurations

| Version | Input Configuration | Details |
|---|---|---|
| **v1** | Images only | Metadata stripped from questions — tests pure visual understanding |
| **v2** | Images + metadata | Full question with sensor/resolution/location prefix |
| **v3** | Images + metadata + paired oversampling | Paired examples drawn ~3x more often via `WeightedRandomSampler` |
| **v4** | Paired-only dataset | Trained exclusively on `track_a_mini_paired_v4` (~1,200 paired examples) |

All training uses LoRA (rank 64, alpha 128) on the language model layers, with the vision encoder frozen.

---

## Evaluation Results

Evaluated on the 3,000-example test split across all modalities and task types.

### Qwen2.5-VL

| Version | Classification Acc | Token F1 | Exact Match | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---|
| v1 (image only) | 85.0% | 0.657 | 0.247 | 0.187 | 0.434 |
| v2 (+ metadata) | **87.7%** | 0.654 | 0.252 | 0.167 | 0.414 |
| v3 (+ oversample) | 84.5% | 0.652 | 0.253 | 0.181 | 0.427 |
| v4 (paired only) | 36.2% | 0.569 | 0.077 | 0.022 | 0.182 |

### InternVL3.5-8B

| Version | Classification Acc | Token F1 | Exact Match | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---|
| v1 (image only) | 88.2% | 0.680 | 0.290 | 0.212 | 0.451 |
| v2 (+ metadata) | **89.8%** | 0.680 | 0.289 | 0.204 | 0.447 |
| v3 (+ oversample) | 84.2% | 0.670 | 0.281 | 0.173 | 0.415 |

**Observations:**
- InternVL consistently outperforms Qwen across all metrics
- v2 (adding metadata) yields the best classification accuracy for both models
- v3 oversampling does not improve overall metrics and slightly hurts performance
- v4 (paired-only training with ~1,200 examples) causes catastrophic degradation for Qwen — the small dataset size is insufficient

### Performance by Modality (best checkpoint per model)

| Modality | Qwen v2 F1 | InternVL v2 F1 |
|---|---|---|
| SAR | 0.863 | 0.879 |
| RGB | 0.596 | 0.643 |
| Paired | 0.496 | 0.518 |
| Optical MS | 0.489 | 0.506 |

Paired data consistently has the lowest performance — an early signal that cross-modal fusion is not working well.

---

## Phase 4: Ablation Study

The core contribution. Five diagnostic tests evaluate whether models genuinely use visual information on paired optical+SAR data, run across all checkpoints (zero-shot, v1, v2, v3) for both models.

### Test 1: Modality Importance Scores (MIS)

Measures the causal contribution of each input modality by comparing model output with vs. without each component. MIS near 0 means the modality has no causal effect on the output.

**Average MIS on paired localization data (n=100):**

| Checkpoint | Qwen MIS_image | InternVL MIS_image |
|---|---|---|
| zero_shot | +0.055 | -0.004 |
| v1 | -0.013 | +0.011 |
| v2 | -0.011 | +0.016 |
| v3 | +0.007 | +0.007 |

All values are within +/-0.06 — effectively zero. Images have no meaningful causal impact on model outputs for paired data. Metadata MIS is exactly 0.0 in all conditions.

### Test 2: Counterfactual Sensitivity

Swaps images or metadata between different examples and measures how often the model's output changes (flip rate). High flip rate = sensitive to that input.

| Checkpoint | Qwen Img Flip | Qwen Meta Flip | InternVL Img Flip | InternVL Meta Flip |
|---|---|---|---|---|
| zero_shot | 98.7% | 98.9% | 81.9% | 93.3% |
| v1 | 82.4% | 91.5% | 65.6% | 86.7% |
| v2 | 85.3% | 89.2% | 65.6% | 86.2% |
| v3 | 69.2% | 79.8% | 65.3% | 83.4% |

Models are sensitive to swaps but metadata consistently produces higher flip rates than images. Fine-tuning reduces sensitivity, particularly for Qwen.

### Test 3: Attention Distribution

Measures what fraction of the model's attention goes to image tokens vs. text tokens.

| Checkpoint | Qwen Image Attn | Qwen Text Attn | InternVL Image Attn | InternVL Text Attn |
|---|---|---|---|---|
| zero_shot | 19.5% | 80.5% | 5.6% | 94.4% |
| v1 | 10.3% | 89.7% | 4.2% | 95.8% |
| v2 | 9.5% | 90.6% | 4.7% | 95.4% |
| v3 | 7.5% | 92.5% | 5.9% | 94.1% |

Both models are overwhelmingly text-dominant. Qwen's image attention drops from 19.5% to 7.5% with fine-tuning — LoRA actively teaches the model to attend less to images. InternVL is even more text-dominant at 94-96% throughout.

### Test 4: Structured Breakdown

Compares multimodal performance against unimodal baselines (best single-modality score) per example.

| Checkpoint | Qwen % Multimodal Worse | InternVL % Multimodal Worse |
|---|---|---|
| zero_shot | 58.3% | 45.2% |
| v1 | 47.0% | 41.7% |
| v2 | 54.8% | 40.5% |
| v3 | 47.0% | 44.6% |

40-58% of examples perform **worse** with multimodal input than with the best single modality alone. Adding the second image is not just unhelpful — it actively degrades performance for a large fraction of examples.

### Test 5: Probing (Decodability vs. Behavioral Reliance)

Trains linear probes on hidden states extracted from image token positions to predict task labels. Compares probe accuracy (what information is *encoded*) against MIS (what information is *used*).

**Best probe accuracies (localization, 4 classes, random baseline = 25%):**

| Model | Best Probe Acc | Source | Layer | Corresponding MIS |
|---|---|---|---|---|
| Qwen v1 | 55.6% | SAR | last | +0.003 |
| InternVL v1 | 55.6% | SAR | last | -0.003 |
| InternVL v2 | 55.6% | optical | last | -0.003 |
| InternVL v2 | 55.6% | SAR | mid | +0.004 |

These are **"encodes but doesn't use"** cases: the model's internal representations contain task-relevant information from images (probe accuracy well above chance) but do not use it in outputs (MIS ~ 0). The information is there but the model has learned to ignore it at decision time.

### Synthesis

The five tests paint a consistent picture:

| Signal | Finding |
|---|---|
| **Causal use** (MIS) | Near zero — images don't change outputs |
| **Sensitivity** (counterfactual) | High flip rates but unproductive — outputs change but don't improve |
| **Attention** | 80-96% on text; fine-tuning makes it worse |
| **Comparative** (breakdown) | 40-58% of examples are worse with multimodal input |
| **Encoding** (probing) | Images are encoded but ignored at decision time |

**Conclusion:** For paired optical+SAR remote sensing data with the current training setup, images are functionally decorative. Both models learn to rely on textual metadata and question patterns rather than visual content. Fine-tuning with LoRA on the language model while freezing the vision encoder does not fix this — it reinforces text dominance. Future work should explore unfreezing vision encoder layers, contrastive pretraining objectives, or architectures that force visual grounding.

---

## Repository Structure

```
multimodal-fusion-remote-sensing/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── qwen_converter.py                    # Format converter for evaluation
│
├── scripts/                             # Dataset pipeline
│   └── build_dataset_new.py             # 7-stage dataset builder
│
├── scripts_qwen/                        # Qwen2.5-VL training & evaluation
│   ├── finetune_v{1,2,3,4}.py           # LoRA fine-tuning (4 versions)
│   ├── finetune_v4.sbatch               # SLURM job for v4
│   ├── qwen_inference.py                # Zero-shot inference
│   ├── qwen_inference_lora.py           # LoRA inference
│   ├── qwen_evaluate.py                 # Metric computation
│   ├── run_eval_pipeline.py             # Zero-shot eval orchestrator
│   ├── run_eval_pipeline_lora.py        # LoRA eval orchestrator
│   ├── build_paired_v4.py               # Paired dataset builder
│   └── gpu_check.py                     # GPU diagnostics
│
├── scripts_internvl/                    # InternVL3.5-8B training & evaluation
│   ├── finetune_v{1,2,3,4}.py           # LoRA fine-tuning (4 versions)
│   ├── finetune_v4.sbatch               # SLURM job for v4
│   ├── internvl_common.py               # Shared utilities (tiling, prompts)
│   ├── internvl_inference.py            # Zero-shot inference
│   ├── internvl_inference_lora.py       # LoRA inference
│   ├── internvl_evaluate.py             # Metric computation
│   ├── run_eval_pipeline.py             # Zero-shot eval orchestrator
│   ├── run_eval_pipeline_lora.py        # LoRA eval orchestrator
│   ├── build_paired_v4.py               # Paired dataset builder
│   └── gpu_check.py                     # GPU diagnostics
│
├── scripts_ablation_qwen/               # Phase 4 ablation (Qwen)
│   ├── phase4_ablation.sbatch           # SLURM job
│   ├── run_phase4_pipeline.py           # 6-step orchestrator
│   ├── prepare_ablation.py              # Build ablated input variants
│   ├── run_ablation_inference.py        # Run inference on all variants
│   ├── test1_ablation_mis.py            # Modality importance scores
│   ├── test2_counterfactual.py          # Counterfactual generation
│   ├── test2_analyze.py                 # Counterfactual analysis
│   ├── test3_attention.py               # Attention distribution
│   ├── test4_structured_breakdown.py    # Multimodal vs unimodal
│   └── test5_probing.py                 # Hidden state probing
│
├── scripts_ablation_internvl/           # Phase 4 ablation (InternVL)
│   └── (same structure as Qwen ablation)
│
├── outputs/
│   ├── track_a_mini/                    # Dataset (train/val/test JSONL + images)
│   ├── qwen_eval_v{1,2,3,4}/           # Qwen evaluation results
│   ├── internvl_eval_v{1,2,3}/          # InternVL evaluation results
│   ├── ablation_qwen/                   # Qwen ablation results (Phase 4)
│   └── ablation_internvl/               # InternVL ablation results (Phase 4)
│
└── docs/
    └── DATASET.md                       # Detailed dataset documentation
```

Adapter weights (`outputs/lora_v*/`, `outputs/internvl_lora_v*/`) are excluded from git due to size (~2.5 GB each). Large prediction JSONL files are also excluded — only summary metrics and test result JSON files are tracked.

---

## Usage

### Prerequisites

- Python 3.9+, PyTorch 2.6+, CUDA 12.4+
- Single A100 GPU (40+ GB VRAM)
- SLURM cluster with container support (for sbatch jobs)

### Build Dataset

```bash
cd scripts/
python3 build_dataset_new.py explore
python3 build_dataset_new.py plan
python3 build_dataset_new.py download
python3 build_dataset_new.py pair_index
python3 build_dataset_new.py build --target 20000
python3 build_dataset_new.py validate
```

### Fine-Tune

```bash
# Qwen v1 (image-only LoRA)
python3 scripts_qwen/finetune_v1.py --data_dir track_a_mini --output_dir outputs/lora_v1

# InternVL v1
python3 scripts_internvl/finetune_v1.py --data_dir track_a_mini --output_dir outputs/internvl_lora_v1
```

### Evaluate

```bash
# Qwen zero-shot
python3 scripts_qwen/run_eval_pipeline.py

# Qwen with LoRA adapter
python3 scripts_qwen/run_eval_pipeline_lora.py --adapter outputs/lora_v1/final_adapter
```

### Run Ablation Study

```bash
# Submit SLURM job (runs all 5 tests across 4 checkpoints)
sbatch scripts_ablation_qwen/phase4_ablation.sbatch
```

Or run the pipeline directly:

```bash
python3 scripts_ablation_qwen/run_phase4_pipeline.py
```

---

## Citation

If you use this work in your research:

```bibtex
@misc{multimodal_fusion_rs_2026,
  title={Multimodal Fusion for Remote Sensing: Do Vision-Language Models Actually Use Images?},
  year={2026},
  url={https://github.com/abdul-basit-ai/multimodal-fusion-remote-sensing}
}
```

Original dataset:

```bibtex
@dataset{akshaydudhane_earthdial,
  title={EarthDial-Dataset},
  author={Dudhane, Akshay and others},
  url={https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).

**Last updated:** 2026-08-13
