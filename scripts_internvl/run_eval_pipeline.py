"""
Orchestrator: runs the full zero-shot eval pipeline end-to-end.
Called from sbatch with a single bash -c line to avoid shell quoting issues.
"""

import argparse
import json
import os
import subprocess
import sys
import time


def run(cmd):
    print(f"\n>>> {cmd}", flush=True)
    rc = os.system(cmd)
    if rc != 0:
        print(f"FAILED (exit {rc}): {cmd}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="OpenGVLab/InternVL3_5-8B")
    parser.add_argument("--test_jsonl", default="track_a_mini/test.jsonl")
    parser.add_argument("--output_dir", default="outputs/internvl_eval")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    args = parser.parse_args()

    eval_input = f"{args.output_dir}/test_internvl_eval.jsonl"
    predictions = f"{args.output_dir}/predictions.jsonl"

    print("=" * 60)
    print("  INTERNVL3.5-8B ZERO-SHOT EVALUATION PIPELINE")
    print("=" * 60)
    print(f"  Model:       {args.model}")
    print(f"  Test JSONL:  {args.test_jsonl}")
    print(f"  Output dir:  {args.output_dir}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  Checkpoint:  every {args.checkpoint_every}")
    print()

    # GPU info
    import torch
    n_gpus = torch.cuda.device_count()
    print(f"[GPU] PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"[GPU] {n_gpus} GPU(s) detected:")
    for i in range(n_gpus):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} -- {props.total_memory / 1e9:.1f} GB")
    if n_gpus == 0:
        print("ERROR: No GPUs. Aborting.")
        sys.exit(1)
    print()

    t0 = time.time()

    # Step 1: Convert
    print("=" * 60)
    print("[STEP 1/3] Converting test set to messages format (image file paths + text)...")
    print("=" * 60)
    os.makedirs(args.output_dir, exist_ok=True)
    run(f"python qwen_converter.py --input {args.test_jsonl} --output {eval_input} --mode eval --image_root .")
    n_converted = sum(1 for _ in open(eval_input))
    print(f"[STEP 1/3] DONE -- {n_converted} examples converted")
    print(f"  Elapsed: {(time.time() - t0) / 60:.1f} min")
    print()

    # Step 2: Inference
    print("=" * 60)
    print("[STEP 2/3] Running zero-shot inference...")
    print("=" * 60)
    run(
        f"python scripts_internvl/internvl_inference.py"
        f" --input {eval_input}"
        f" --output {predictions}"
        f" --model {args.model}"
        f" --batch_size {args.batch_size}"
        f" --checkpoint_every {args.checkpoint_every}"
    )
    n_preds = sum(1 for _ in open(predictions))
    print(f"[STEP 2/3] DONE -- {n_preds} predictions written")
    print(f"  Elapsed: {(time.time() - t0) / 60:.1f} min")
    print()

    # Step 3: Evaluate
    print("=" * 60)
    print("[STEP 3/3] Evaluating predictions...")
    print("=" * 60)
    run(
        f"python scripts_internvl/internvl_evaluate.py"
        f" --predictions {predictions}"
        f" --test_input {args.test_jsonl}"
        f" --output_dir {args.output_dir}"
    )
    print(f"[STEP 3/3] DONE")
    print(f"  Elapsed: {(time.time() - t0) / 60:.1f} min")
    print()

    # Summary
    elapsed = (time.time() - t0) / 60
    print("=" * 60)
    print(f"  ALL DONE in {elapsed:.1f} minutes")
    print(f"  Results in: {args.output_dir}/")
    print(f"  - metrics_summary.json")
    print(f"  - metrics_by_modality.csv")
    print(f"  - metrics_by_task.csv")
    print(f"  - per_example.jsonl")
    print(f"  - report.html")
    print("=" * 60)


if __name__ == "__main__":
    main()
