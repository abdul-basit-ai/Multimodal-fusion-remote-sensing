#!/bin/bash

# Phase 4: Modality-attribution & bias evaluation (Qwen2.5-VL)
#SBATCH --job-name="phase4_ablation"
#SBATCH --time=48:00:00
#SBATCH --partition=All
#SBATCH --gres=gpu:GA100:1
#SBATCH --cpus-per-task=4

#SBATCH --mem=96G
#SBATCH --output="phase4_ablation_%j.txt"

srun -E \
  --container=dockerproxy.repos.tech.orange/pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
  --container-mounts=$HOME:/workspace \
  --container-workdir=/workspace/0_MLLM \
  bash -c "set -e && \
    pip install -q transformers accelerate peft qwen-vl-utils pillow scikit-learn && \
    python scripts_ablation_qwen/run_phase4_pipeline.py \
      --ablation_input track_a_mini/ablation_dataset_final/ablation_final.jsonl \
      --output_dir outputs/ablation_qwen \
      --batch_size 2"

echo "Phase 4 evaluation finished."
