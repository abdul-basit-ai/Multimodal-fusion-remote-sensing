#!/bin/bash

# V4: Paired-only at scale LoRA (InternVL3.5-8B)
#SBATCH --job-name="iv_lora_v4"
#SBATCH --time=48:00:00
#SBATCH --partition=All
#SBATCH --gres=gpu:GA100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output="iv_lora_v4_%j.txt"

srun -E \
  --container=dockerproxy.repos.tech.orange/pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
  --container-mounts=$HOME:/workspace \
  --container-workdir=/workspace/0_MLLM \
  bash -c "set -e && pip install -q 'transformers>=4.52.1,<5.0.0' accelerate peft timm einops pillow && python scripts_internvl/finetune_v4.py && rm -rf outputs/internvl_eval_v4 && python scripts_internvl/run_eval_pipeline_lora.py --adapter outputs/internvl_lora_v4/final_adapter --output_dir outputs/internvl_eval_v4 --batch_size 4 --checkpoint_every 100 --prompt_style metadata"

echo "InternVL V4 training and evaluation finished."
