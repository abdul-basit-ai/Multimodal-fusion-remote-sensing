"""
Orchestrator for evaluating LoRA-adapted InternVL3.5-8B checkpoints end-to-end.

This keeps finetuned-model evaluation separate from the zero-shot pipeline.
"""

import argparse
import os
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
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--test_jsonl", default="track_a_mini/test.jsonl")
    parser.add_argument("--output_dir", default="outputs/internvl_eval_lora")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    parser.add_argument("--prompt_style", choices=["image_only", "metadata"], default="metadata")
    args = parser.parse_args()

    eval_input = f"{args.output_dir}/test_internvl_eval.jsonl"
    predictions = f"{args.output_dir}/predictions.jsonl"

    print("=" * 60)
    print("  INTERNVL3.5-8B LORA EVALUATION PIPELINE")
    print("=" * 60)
    print(f"  Adapter:     {args.adapter}")
    print(f"  Test JSONL:  {args.test_jsonl}")
    print(f"  Output dir:  {args.output_dir}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  Checkpoint:  every {args.checkpoint_every}")
    print(f"  Prompt style:{args.prompt_style}")
    print()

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

    print("=" * 60)
    print("[STEP 1/3] Converting test set to messages format...")
    print("=" * 60)
    os.makedirs(args.output_dir, exist_ok=True)
    no_metadata_flag = " --no_metadata" if args.prompt_style == "image_only" else ""
    run(f"python qwen_converter.py --input {args.test_jsonl} --output {eval_input} --mode eval --image_root .{no_metadata_flag}")
    n_converted = sum(1 for _ in open(eval_input))
    print(f"[STEP 1/3] DONE -- {n_converted} examples converted")
    print(f"  Elapsed: {(time.time() - t0) / 60:.1f} min")
    print()

    print("=" * 60)
    print("[STEP 2/3] Running finetuned inference...")
    print("=" * 60)
    run(
        f"python scripts_internvl/internvl_inference_lora.py"
        f" --input {eval_input}"
        f" --output {predictions}"
        f" --adapter {args.adapter}"
        f" --batch_size {args.batch_size}"
        f" --checkpoint_every {args.checkpoint_every}"
    )
    n_preds = sum(1 for _ in open(predictions))
    print(f"[STEP 2/3] DONE -- {n_preds} predictions written")
    print(f"  Elapsed: {(time.time() - t0) / 60:.1f} min")
    print()

    print("=" * 60)
    print("[STEP 3/3] Evaluating predictions...")
    print("=" * 60)
    run(
        f"python scripts_internvl/internvl_evaluate.py"
        f" --predictions {predictions}"
        f" --test_input {args.test_jsonl}"
        f" --output_dir {args.output_dir}"
    )
    print("[STEP 3/3] DONE")
    print(f"  Elapsed: {(time.time() - t0) / 60:.1f} min")
    print()

    elapsed = (time.time() - t0) / 60
    print("=" * 60)
    print(f"  ALL DONE in {elapsed:.1f} minutes")
    print(f"  Results in: {args.output_dir}/")
    print("  - metrics_summary.json")
    print("  - metrics_by_modality.csv")
    print("  - metrics_by_task.csv")
    print("  - per_example.jsonl")
    print("  - report.html")
    print("=" * 60)


if __name__ == "__main__":
    main()