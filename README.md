<div align="center">

# Multimodal Fusion for Remote Sensing

**EarthDial-Mini · Optical imagery and radar · Vision-language model ablations**

</div>

> **Problem.** When a vision-language model answers a satellite-image question, how much do the images improve its answer?
>
> **Approach.** Build a 19,995-example EarthDial subset, adapt Qwen and InternVL with LoRA, then rerun the same questions with optical images, radar images, or metadata changed.
>
> **Answer.** Across the fine-tuned runs, blanking both images changed the mean answer score by −0.006 to +0.013 out of 1 on the paired subset. Individual responses could still change substantially when inputs were swapped. The two measurements tell us different things about image use. [See the paired results](#what-changes-when-we-blank-the-images)

<div align="center">

[Dataset](#earthdial-mini) · [Test-set results](#test-set-results) · [Ablations](#what-changes-when-we-blank-the-images) · [Reproduce](#reproduce) · [Citation](#citation)

</div>

## From satellite imagery to a controlled comparison

```mermaid
flowchart LR
    E["EarthDial"] --> D["RGB · SAR · multispectral · paired optical + SAR"]
    D --> S["EarthDial-Mini splits"]
    S --> T["LoRA · Qwen and InternVL"]
    S --> B["3,000-record evaluation"]
    T --> B
    T --> A["Paired-input ablations"]
    A --> C["Blank a modality, swap an input, trace attention, or probe features"]
    C --> R["Measure score, response changes, and decodable information"]
    classDef source fill:#184658,stroke:#27738c,color:#fff
    classDef measure fill:#e8f4e3,stroke:#66945d,color:#183a23
    class E,D,S,T source
    class B,A,C,R measure
```

[Dataset composition figure](figures_final/dataset_composition.pdf) · [Test-set performance by modality](figures_final/modality_heatmap.pdf) · [Attention distribution](figures_final/attention_distribution.pdf)

## EarthDial-Mini

The [dataset builder](scripts/build_dataset_new.py) selects data from [EarthDial](https://huggingface.co/datasets/akshaydudhane/EarthDial-Dataset), assembles optical/SAR pairs, applies modality quotas, and shuffles records before splitting. The saved manifests contain **13,996 train**, **2,999 validation**, and **3,000 test** examples. The split is at the record level. The builder does not enforce geographic or source-image separation.

| Input | Records |
| --- | ---: |
| RGB | 7,999 |
| SAR (synthetic aperture radar) | 6,000 |
| Optical multispectral | 3,996 |
| Paired optical + SAR | 2,000 |
| **Total** | **19,995** |

[Dataset construction and sources](docs/DATASET.md) · [Saved split manifests](outputs/track_a_mini/)

## Test-set results

The active scripts configure [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B). The training scripts use **LoRA rank 32 and alpha 64**. Version 1 uses images with questions and strips the metadata prefix. Version 2 includes metadata. Version 3 also oversamples paired examples. Version 4 trains on a paired-only dataset.

| Saved run | Classification accuracy (373 records) | Overall token F1 | Paired token F1 (312 records) |
| --- | ---: | ---: | ---: |
| [Qwen v1](outputs/qwen_eval_v1/metrics_summary.json) | 85.0% | 0.657 | 0.491 |
| [Qwen v2](outputs/qwen_eval_v2/metrics_summary.json) | **87.7%** | 0.654 | 0.496 |
| [Qwen v3](outputs/qwen_eval_v3/metrics_summary.json) | 84.5% | 0.652 | 0.481 |
| [Qwen v4](outputs/qwen_eval_v4/metrics_summary.json) | 36.2% | 0.569 | 0.497 |
| [InternVL v1](outputs/internvl_eval_v1/metrics_summary.json) | 88.2% | 0.680 | 0.518 |
| [InternVL v2](outputs/internvl_eval_v2/metrics_summary.json) | **89.8%** | 0.680 | 0.518 |
| [InternVL v3](outputs/internvl_eval_v3/metrics_summary.json) | 84.2% | 0.670 | 0.505 |

Version 2 has the highest saved classification accuracy in both families. Qwen v4 loses overall performance while paired F1 stays close to v2. The table uses the per-run metric files. An older InternVL overview names a different base model, so consult the active configuration for what a new run would load. [InternVL configuration](scripts_internvl/internvl_common.py) · [Older overview](outputs/internvl_model_versions_comprehensive.json)

## What changes when we blank the images?

The image ablation replaces both images with blank placeholders and keeps the question and metadata. The table averages **full-input score minus blank-image score** across **168 paired records per checkpoint**, weighting each task by its count (100 localization, 66 VQA, 2 captioning). The score for these tasks is token F1. A positive delta means the full-input run scored higher.

| Checkpoint | Qwen score delta | InternVL score delta |
| --- | ---: | ---: |
| Base model, zero-shot | [+0.036](outputs/ablation_qwen/zero_shot/test1_summary.json) | [+0.003](outputs/ablation_internvl/zero_shot/test1_summary.json) |
| v1 | [−0.006](outputs/ablation_qwen/v1/test1_summary.json) | [+0.005](outputs/ablation_internvl/v1/test1_summary.json) |
| v2 | [+0.001](outputs/ablation_qwen/v2/test1_summary.json) | [+0.013](outputs/ablation_internvl/v2/test1_summary.json) |
| v3 | [+0.006](outputs/ablation_qwen/v3/test1_summary.json) | [+0.009](outputs/ablation_internvl/v3/test1_summary.json) |

Small mean deltas can hide opposing effects. On Qwen v2, the mean is **−0.011 for localization** and **+0.021 for VQA**. Qwen's image contribution is smaller after adaptation in these runs, while InternVL's is slightly larger. These are descriptive differences from one ablation set.

| Other diagnostic | What the saved outputs show |
| --- | --- |
| Swap an image or metadata | On 181 paired v2 examples, image swaps changed 71.3% of Qwen outputs and 57.5% of InternVL outputs. Metadata swaps changed 79.0% and 70.2%. This measures response sensitivity. [Qwen v2](outputs/ablation_qwen/v2/test2_summary.json) · [InternVL v2](outputs/ablation_internvl/v2/test2_summary.json) |
| Trace attention | Qwen's mean image-token share fell from 19.5% at zero-shot to 7.5% at v3. InternVL's was 5.6% and 5.9%. Attention share alone cannot establish what caused an answer. [Plot](figures_final/attention_distribution.pdf) |
| Compare one image with both | Blanking one image improved the score by more than 0.01 on 92 of 168 Qwen v2 examples and 68 of 168 InternVL v2 examples. Counts use unique example IDs. [Qwen examples](outputs/ablation_qwen/test4_multimodal_worse.json) · [InternVL examples](outputs/ablation_internvl/test4_multimodal_worse.json) |
| Probe image features | An InternVL v2 optical-feature probe got 5 of 9 held-out localization labels correct. This small split shows a decodable signal under the probe setup. [Probe output](outputs/ablation_internvl/v2/test5_summary.json) |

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
