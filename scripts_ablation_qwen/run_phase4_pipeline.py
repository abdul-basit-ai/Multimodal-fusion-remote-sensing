"""
Phase 4 orchestrator — runs the full modality-attribution evaluation pipeline.

Steps:
  1. Prepare ablation conditions (full, no_optical, no_sar, no_metadata, no_image)
  2. Prepare counterfactual swaps (image, metadata)
  3. For each checkpoint: run inference on all conditions + counterfactuals
  4. For each checkpoint: run Test 1 (MIS), Test 2 (flip rates), Test 3 (attention)
  5. Run Test 4 (structured breakdown across all checkpoints)
"""

import argparse
import os
import sys
import time


CHECKPOINTS = {
    "zero_shot": None,
    "v1": "outputs/lora_v1/final_adapter",
    "v2": "outputs/lora_v2/final_adapter",
    "v3": "outputs/lora_v3/final_adapter",
}

BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def run(cmd):
    print(f"\n>>> {cmd}", flush=True)
    rc = os.system(cmd)
    if rc != 0:
        print(f"FAILED (exit {rc}): {cmd}", flush=True)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation_input",
                        default="track_a_mini/ablation_dataset_final/ablation_final.jsonl")
    parser.add_argument("--output_dir", default="outputs/ablation_qwen")
    parser.add_argument("--image_root", default=".")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--skip_prepare", action="store_true")
    parser.add_argument("--skip_inference", action="store_true")
    parser.add_argument("--skip_attention", action="store_true")
    parser.add_argument("--max_examples", type=int, default=1200,
                        help="Max total examples for stratified sampling (0=all)")
    parser.add_argument("--checkpoints", nargs="*", default=None,
                        help="Run only these checkpoints (default: all)")
    args = parser.parse_args()

    checkpoints = {k: v for k, v in CHECKPOINTS.items()
                   if args.checkpoints is None or k in args.checkpoints}

    print("=" * 60, flush=True)
    print("  PHASE 4 — MODALITY ATTRIBUTION & BIAS EVALUATION", flush=True)
    print("=" * 60, flush=True)
    print(f"  Ablation input:  {args.ablation_input}", flush=True)
    print(f"  Output dir:      {args.output_dir}", flush=True)
    print(f"  Max examples:    {args.max_examples}", flush=True)
    print(f"  Checkpoints:     {list(checkpoints.keys())}", flush=True)
    print(f"  Batch size:      {args.batch_size}", flush=True)
    print(flush=True)

    t0 = time.time()

    # Step 1: Prepare ablation conditions
    if not args.skip_prepare:
        print("\n" + "=" * 60, flush=True)
        print("[STEP 1/5] Preparing ablation conditions...", flush=True)
        print("=" * 60, flush=True)
        run(f"python scripts_ablation_qwen/prepare_ablation.py "
            f"--input {args.ablation_input} --output_dir {args.output_dir} "
            f"--image_root {args.image_root} --max_examples {args.max_examples}")
        print("[STEP 1/5] DONE.", flush=True)

        print("\n[STEP 1.5] Preparing counterfactual swaps...", flush=True)
        run(f"python scripts_ablation_qwen/test2_counterfactual.py "
            f"--input {args.output_dir}/ablation_full.jsonl "
            f"--output_dir {args.output_dir}")
        print("[STEP 1.5] DONE.", flush=True)
    else:
        print("[STEP 1] Skipped (--skip_prepare)", flush=True)

    # Step 2: Inference for each checkpoint
    if not args.skip_inference:
        ckpt_list = list(checkpoints.items())
        for ci, (ckpt_name, adapter) in enumerate(ckpt_list):
            print(f"\n{'='*60}", flush=True)
            print(f"[STEP 2] Inference — {ckpt_name} ({ci+1}/{len(ckpt_list)})", flush=True)
            print(f"{'='*60}", flush=True)

            adapter_arg = f"--adapter {adapter}" if adapter else ""
            run(f"python scripts_ablation_qwen/run_ablation_inference.py "
                f"--checkpoint_name {ckpt_name} {adapter_arg} "
                f"--base_model {BASE_MODEL} "
                f"--input_dir {args.output_dir} --output_dir {args.output_dir} "
                f"--batch_size {args.batch_size}")
            print(f"[STEP 2] {ckpt_name} conditions DONE.", flush=True)

            # Counterfactual inference using single-file mode
            for swap_type in ["image", "metadata"]:
                cf_input = f"{args.output_dir}/counterfactual_{swap_type}.jsonl"
                cf_output = f"{args.output_dir}/{ckpt_name}/preds_counterfactual_{swap_type}.jsonl"
                if os.path.exists(cf_input):
                    print(f"\n  [STEP 2] Counterfactual {swap_type} for {ckpt_name}...", flush=True)
                    run(f"python scripts_ablation_qwen/run_ablation_inference.py "
                        f"--checkpoint_name {ckpt_name} {adapter_arg} "
                        f"--base_model {BASE_MODEL} "
                        f"--single_input {cf_input} --single_output {cf_output} "
                        f"--input_dir {args.output_dir} --output_dir {args.output_dir} "
                        f"--batch_size {args.batch_size}")
                    print(f"  [STEP 2] Counterfactual {swap_type} for {ckpt_name} DONE.", flush=True)
    else:
        print("[STEP 2] Skipped (--skip_inference)", flush=True)

    # Step 3: Analysis — Test 1, 2 for each checkpoint
    for ci, ckpt_name in enumerate(checkpoints):
        print(f"\n{'='*60}", flush=True)
        print(f"[STEP 3] Analysis — {ckpt_name} ({ci+1}/{len(checkpoints)})", flush=True)
        print(f"{'='*60}", flush=True)

        print(f"  Test 1: MIS...", flush=True)
        run(f"python scripts_ablation_qwen/test1_ablation_mis.py "
            f"--checkpoint_name {ckpt_name} --results_dir {args.output_dir}")
        print(f"  Test 1: DONE.", flush=True)

        print(f"  Test 2: Flip rates...", flush=True)
        run(f"python scripts_ablation_qwen/test2_analyze.py "
            f"--checkpoint_name {ckpt_name} --results_dir {args.output_dir}")
        print(f"  Test 2: DONE.", flush=True)

    # Step 4: Attention tracing (expensive, optional)
    if not args.skip_attention:
        for ci, (ckpt_name, adapter) in enumerate(checkpoints.items()):
            print(f"\n{'='*60}", flush=True)
            print(f"[STEP 4] Attention tracing — {ckpt_name} ({ci+1}/{len(checkpoints)})", flush=True)
            print(f"{'='*60}", flush=True)
            adapter_arg = f"--adapter {adapter}" if adapter else ""
            run(f"python scripts_ablation_qwen/test3_attention.py "
                f"--checkpoint_name {ckpt_name} {adapter_arg} "
                f"--base_model {BASE_MODEL} "
                f"--input {args.output_dir}/ablation_full.jsonl "
                f"--output_dir {args.output_dir} --cap 100")
            print(f"[STEP 4] {ckpt_name} DONE.", flush=True)
    else:
        print("[STEP 4] Skipped (--skip_attention)", flush=True)

    # Step 5: Probing (decodability vs. behavioral reliance)
    if not args.skip_attention:
        for ci, (ckpt_name, adapter) in enumerate(checkpoints.items()):
            print(f"\n{'='*60}", flush=True)
            print(f"[STEP 5] Probing — {ckpt_name} ({ci+1}/{len(checkpoints)})", flush=True)
            print(f"{'='*60}", flush=True)
            adapter_arg = f"--adapter {adapter}" if adapter else ""
            run(f"python scripts_ablation_qwen/test5_probing.py "
                f"--checkpoint_name {ckpt_name} {adapter_arg} "
                f"--base_model {BASE_MODEL} "
                f"--input {args.output_dir}/ablation_full.jsonl "
                f"--output_dir {args.output_dir} --cap 100")
            print(f"[STEP 5] {ckpt_name} DONE.", flush=True)
    else:
        print("[STEP 5] Skipped (--skip_attention)", flush=True)

    # Step 6: Structured breakdown
    print(f"\n{'='*60}", flush=True)
    print("[STEP 6] Structured breakdown (Test 4)", flush=True)
    print(f"{'='*60}", flush=True)
    run(f"python scripts_ablation_qwen/test4_structured_breakdown.py "
        f"--results_dir {args.output_dir} --ablation_input {args.ablation_input}")
    print("[STEP 6] DONE.", flush=True)

    elapsed = (time.time() - t0) / 60
    print(f"\n{'='*60}", flush=True)
    print(f"  PHASE 4 COMPLETE — {elapsed:.1f} minutes", flush=True)
    print(f"  Results in: {args.output_dir}/", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
