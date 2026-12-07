<div align="center">

# Do Vision–Language Models Use Every Modality?

**Remote sensing as a test of multimodal fusion, language priors, and sensor reliance**

[![data: 19,995 records](https://img.shields.io/badge/data-19%2C995%20records-257de0?style=flat-square)](#earthdial-mini)
[![input groups: RGB · SAR · optical MS · paired](https://img.shields.io/badge/input%20groups-RGB%20%C2%B7%20SAR%20%C2%B7%20optical%20MS%20%C2%B7%20paired-00a88f?style=flat-square)](#earthdial-mini)
[![split: 13,996 / 2,999 / 3,000](https://img.shields.io/badge/split-13%2C996%20%2F%202%2C999%20%2F%203%2C000-257de0?style=flat-square)](docs/DATASET.md)
[![data seed: 42](https://img.shields.io/badge/data%20seed-42-f47230?style=flat-square)](scripts/build_dataset_new.py)

<br>

[![models: Qwen · InternVL](https://img.shields.io/badge/models-Qwen%20%C2%B7%20InternVL-7661c8?style=flat-square)](#experiment-architecture)
[![fine-tuning: LoRA · rank 32](https://img.shields.io/badge/fine--tuning-LoRA%20%C2%B7%20rank%2032-7661c8?style=flat-square)](scripts_qwen/finetune_v2.py)
[![HPC config: Slurm · NVIDIA A100](https://img.shields.io/badge/HPC%20config-Slurm%20%C2%B7%20NVIDIA%20A100-76b900?style=flat-square)](scripts_qwen/finetune_v4.sbatch)
[![best classification: InternVL v2 · 89.8%](https://img.shields.io/badge/best%20classification-InternVL%20v2%20%C2%B7%2089.8%25-257de0?style=flat-square)](#test-set-performance)

<br>

[![code license: MIT](https://img.shields.io/badge/code%20license-MIT-607086?style=flat-square)](LICENSE)
[![EarthDial card license: Apache 2.0](https://img.shields.io/badge/EarthDial%20card%20license-Apache%202.0-607086?style=flat-square)](https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset)

[Experiment architecture](#experiment-architecture) · [Results](#results-at-a-glance) · [Image contribution](#what-changes-when-we-blank-the-images) · [Dataset](#earthdial-mini) · [Reproduce](#reproduce)

</div>

**The problem.** A model can accept several modalities and still answer from a narrow part of its input. Language patterns, dataset regularities, and knowledge learned during pretraining can all provide shortcuts. Studies of language priors and modality bias motivate asking how much visual evidence contributes to an answer. [VLind-Bench](https://aclanthology.org/2025.naacl-findings.231/) · [Modality bias and preference optimization](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Debiasing_Multimodal_Large_Language_Models_via_Noise-Aware_Preference_Optimization_CVPR_2025_paper.html)

**Why remote sensing?** Optical images and synthetic aperture radar (SAR) offer different views of the same location. EarthDial also provides RGB imagery, optical multispectral examples, questions, and sensor metadata. This makes it possible to ask whether a VLM benefits from complementary evidence and how its answers change when one source is removed.

**Our approach.** Evaluate two VLM families zero-shot, adapt them with several LoRA recipes, then hold the question and checkpoint fixed while blanking optical images, SAR images, both images, or removing metadata. We also swap inputs, inspect attention, and probe image features. The goal is to examine task performance alongside dependence on the available evidence.

## Experiment architecture

![Sensor inputs, metadata, sampling policy, and adaptation for zero-shot and variants v1 through v4, followed by input-removal evaluation conditions.](docs/figures/experiment-architecture.svg)

**Fig. 1.** The top row illustrates the sensor inputs. The shared vision–language path is a conceptual view of image encoding, token assembly, and answer generation. Each training recipe receives the question and the image paths available for that record. Paired records contain optical and SAR images together. The bottom row shows the controlled input removals used at evaluation. Sensor tiles are schematic illustrations.

| Version | What changes | Question it tests |
| --- | --- | --- |
| Zero-shot | Evaluate the pretrained checkpoint | What does the base model already accomplish? |
| v1 | Mixed-sensor training, metadata stripped from the question | How much does visual instruction tuning help? |
| v2 | Include sensor, resolution, location, date, and available metadata | Does contextual information improve answers? |
| v3 | Sample paired optical–SAR training examples about three times as often | Does emphasizing paired data improve fusion? |
| v4 | Train on a larger paired-only dataset | Does specialization improve paired reasoning at the cost of broader tasks? |

The active scripts specify **Qwen2.5-VL-7B-Instruct** and **InternVL3.5-8B**, using **LoRA rank 32 and alpha 64**. Saved v4 evaluation metrics are available for Qwen. The older InternVL overview names InternVL2-26B, while the active utilities load InternVL3.5-8B. [Qwen v1](scripts_qwen/finetune_v1.py) · [v2](scripts_qwen/finetune_v2.py) · [v3](scripts_qwen/finetune_v3.py) · [v4](scripts_qwen/finetune_v4.py) · [InternVL configuration](scripts_internvl/internvl_common.py)

## Results at a glance

| Finding | Saved result |
| --- | --- |
| Fine-tuning improves full-input answers | On the matched 168-record paired subset, Qwen rises from **0.272** zero-shot to **0.475** at v2. InternVL rises from **0.380** to **0.512** token F1. |
| Metadata helps classification | v2 records **87.7%** for Qwen and **89.8%** for InternVL, the highest classification accuracy among their saved runs. |
| Average image contribution is small after adaptation | Across v1–v3, full-input minus blank-image F1 ranges from **−0.006 to +0.013** on the paired subset. |
| Paired-only training trades off broader performance | Qwen v4 records **0.497** paired F1 and **36.2%** classification accuracy on the 3,000-record evaluation. |

![Full-input paired token F1 before and after fine-tuning, with Qwen in blue and InternVL in orange.](docs/figures/paired-performance.svg)

**Fig. 2.** Each checkpoint is evaluated on 168 paired records, with the full optical–SAR input. The plot uses task-count-weighted token F1 from the ablation summaries. Its zero-shot and fine-tuned points share the same evaluation scope. [Qwen summaries](outputs/ablation_qwen/) · [InternVL summaries](outputs/ablation_internvl/)

## Test-set performance

![Classification accuracy for seven trained checkpoints beside a heatmap of token F1 across RGB, SAR, multispectral optical, and paired inputs.](docs/figures/test-results.svg)

**Fig. 3.** Classification accuracy uses **373 records**. The four input groups contain **1,206 RGB**, **833 SAR**, **649 optical multispectral**, and **312 paired** records. Each group combines its own task mix, so differences between columns reflect both sensor and task composition.

| Saved run | Classification accuracy | Overall token F1 | Paired token F1 |
| --- | ---: | ---: | ---: |
| [Qwen v1](outputs/qwen_eval_v1/metrics_summary.json) | 85.0% | 0.657 | 0.491 |
| [Qwen v2](outputs/qwen_eval_v2/metrics_summary.json) | 87.7% | 0.654 | 0.496 |
| [Qwen v3](outputs/qwen_eval_v3/metrics_summary.json) | 84.5% | 0.652 | 0.481 |
| [Qwen v4](outputs/qwen_eval_v4/metrics_summary.json) | 36.2% | 0.569 | 0.497 |
| [InternVL v1](outputs/internvl_eval_v1/metrics_summary.json) | 88.2% | 0.680 | 0.518 |
| [InternVL v2](outputs/internvl_eval_v2/metrics_summary.json) | 89.8% | 0.680 | 0.518 |
| [InternVL v3](outputs/internvl_eval_v3/metrics_summary.json) | 84.2% | 0.670 | 0.505 |

The table and heatmap use the per-run metric files linked above. Exact plotted values and their source paths are collected in [figure data](docs/figures/data.json). v2 improves classification over v1 by **2.7 percentage points** for Qwen and **1.6 points** for InternVL. Overall F1 changes little. Oversampling and paired-only training produce different tradeoffs across tasks.

## What changes when we blank the images?

![Full-input and blank-image scores for zero-shot and fine-tuned checkpoints, with their differences labelled.](docs/figures/image-contribution.svg)

**Fig. 4.** Filled dots show full-input F1. Hollow dots show F1 after both images are replaced by blank placeholders. Questions and metadata stay available. Each mean weights **100 localization**, **66 VQA**, and **2 captioning** records by their counts.

Fine-tuning improves the full-input score, and the blank-image score rises too. This is consistent with answers benefiting from nonvisual signals in these runs. Establishing how much comes from language priors, dataset regularities, or learned model priors would require further controls. The small mean differences also contain opposing task effects. Qwen v2 records **−0.011** for localization and **+0.021** for VQA. [Qwen v2 evidence](outputs/ablation_qwen/v2/test1_summary.json) · [InternVL v2 evidence](outputs/ablation_internvl/v2/test1_summary.json)

| Diagnostic | What it adds |
| --- | --- |
| Swap an image or metadata | On 181 paired v2 examples, image swaps changed **71.3%** of Qwen outputs and **57.5%** of InternVL outputs. Metadata swaps changed **79.0%** and **70.2%**. These measure response sensitivity. [Qwen](outputs/ablation_qwen/v2/test2_summary.json) · [InternVL](outputs/ablation_internvl/v2/test2_summary.json) |
| Compare one image with both | Blanking one image improved the score by more than 0.01 on **92 of 168** Qwen v2 examples and **68 of 168** InternVL v2 examples. Counts use unique example IDs. [Qwen cases](outputs/ablation_qwen/test4_multimodal_worse.json) · [InternVL cases](outputs/ablation_internvl/test4_multimodal_worse.json) |
| Trace attention | Qwen's image-token attention share fell from **19.5%** zero-shot to **7.5%** at v3. InternVL's changed from **5.6%** to **5.9%**. Attention is a descriptive diagnostic. [Attention figure](figures_final/attention_distribution.pdf) |
| Probe image features | An InternVL v2 optical-feature probe correctly classified **5 of 9** held-out localization labels, showing a decodable signal in this small probe split. [Probe output](outputs/ablation_internvl/v2/test5_summary.json) |

## EarthDial-Mini

We curated **19,995 records** from EarthDial, covering scene classification, captioning, VQA, localization, and bounding-box reasoning. The saved split contains **13,996 training**, **2,999 validation**, and **3,000 test** records.

| Input group | Records |
| --- | ---: |
| RGB | 7,999 |
| SAR | 6,000 |
| Optical multispectral | 3,996 |
| Paired optical + SAR | 2,000 |

The dataset builder assembles optical–SAR pairs, applies modality quotas, shuffles records, and splits at the record level. Geographic and source-image separation are outside the implemented split controls. Inputs are supplied through image files and text prompts. The optical multispectral label identifies a source-data group. [Dataset documentation](docs/DATASET.md) · [Builder](scripts/build_dataset_new.py) · [Saved manifests](outputs/track_a_mini/)

## Reproduce

Start with the checked-in JSON and CSV summaries in [outputs](outputs/). The per-run evaluation files contain task and modality breakdowns. Original images, adapter weights, and raw inference outputs are excluded. The default ablation JSONL is also absent, so a new ablation run needs its own compatible input and referenced image files.

<details>
<summary>Build data and run the research scripts</summary>

Run these from the repository root in an environment configured for the relevant stage. The [dependency list](requirements.txt) covers the original data workflow. Model training and evaluation need a compatible GPU PyTorch/Transformers setup and the packages imported by the scripts, including PEFT, Accelerate, and Qwen VL utilities for Qwen. Consult the model cards before selecting versions.

```bash
python scripts/build_dataset_new.py explore
python scripts/build_dataset_new.py plan
python scripts/build_dataset_new.py download
python scripts/build_dataset_new.py pair_index
python scripts/build_dataset_new.py build --target 20000
python scripts/build_dataset_new.py validate
```

The builder writes `track_a_mini/` relative to the working directory. With the generated image paths available under that directory, the Qwen v2 training and evaluation entry points below write to separate output directories.

```bash
python scripts_qwen/finetune_v2.py --data_dir track_a_mini --output_dir outputs/lora_v2_reproduction
python scripts_qwen/run_eval_pipeline_lora.py --adapter outputs/lora_v2_reproduction/final_adapter --test_jsonl track_a_mini/test.jsonl --output_dir outputs/qwen_eval_v2_reproduction
```

The [Qwen ablation runner](scripts_ablation_qwen/run_phase4_pipeline.py) and [InternVL ablation runner](scripts_ablation_internvl/run_phase4_pipeline.py) take `--ablation_input` and `--image_root`. See the [ablation input schema](scripts_ablation_internvl/prepare_ablation.py) for the required fields. Each runner accepts `--checkpoints zero_shot` for a base-model-only run. Fine-tuned ablations require the corresponding adapter directories.

</details>

## Citation

```bibtex
@misc{multimodal_fusion_rs_2026,
  title = {Multimodal Fusion for Remote Sensing: Do Vision-Language Models Actually Use Images?},
  year = {2026},
  url = {https://github.com/abdul-basit-ai/Multimodal-fusion-remote-sensing}
}

@dataset{akshaydudhane_earthdial,
  title = {EarthDial-Dataset},
  author = {Dudhane, Akshay and others},
  url = {https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset}
}
```

Repository code is available under the [MIT License](LICENSE). See the [EarthDial dataset card](https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset) and model cards for upstream terms.
