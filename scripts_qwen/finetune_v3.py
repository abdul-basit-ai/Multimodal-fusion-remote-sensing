"""
V3: Full fusion LoRA — full 13,996 train set + paired examples oversampled 2-3x.
Weighted sampler gives paired (rgb_sar_paired) examples higher draw probability.
Tracks paired val loss separately via custom callback.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

for _v in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_v, None)

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
IMAGE_KEY_ORDER = ["optical", "sar", "optical_ms", "thermal", "temporal_before", "temporal_after"]
PAIRED_OVERSAMPLE = 3  # paired examples drawn ~3x more often


def format_question_with_metadata(question: str, metadata: dict) -> str:
    q = question.replace("<image>", "")
    q = re.sub(r"\[[\w._]+\]\s*", "", q).strip()
    parts = []
    if metadata.get("sensor"):
        parts.append(f"Sensor: {metadata['sensor']}")
    if metadata.get("resolution_m") is not None:
        parts.append(f"Resolution: {metadata['resolution_m']}m/pixel")
    if metadata.get("location"):
        parts.append(f"Location: {metadata['location']}")
    if metadata.get("date"):
        parts.append(f"Date: {metadata['date']}")
    known = {"sensor", "resolution_m", "location", "date"}
    junk = {"tile", "naip_turn", "pair_index", "__key__", "origin"}
    for k, v in metadata.items():
        if k not in known and k not in junk and v is not None:
            parts.append(f"{k}: {v}")
    prefix = (". ".join(parts) + ". ") if parts else ""
    return f"{prefix}{q}".strip()


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, image_root, processor, max_pixels=1003520):
        self.processor = processor
        self.image_root = Path(image_root)
        self.max_pixels = max_pixels
        self.records = []
        self.is_paired = []
        with open(jsonl_path) as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("answer"):
                    self.records.append(rec)
                    self.is_paired.append(rec.get("source_modality_tag") == "rgb_sar_paired")
        print(f"Loaded {len(self.records)} examples from {jsonl_path}")
        n_paired = sum(self.is_paired)
        print(f"  Paired: {n_paired}, Non-paired: {len(self.records) - n_paired}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        image_paths = rec.get("image_paths", {})
        metadata = rec.get("metadata", {})
        question = format_question_with_metadata(rec.get("question", ""), metadata)
        answer = rec.get("answer", "")

        content = []
        for key in IMAGE_KEY_ORDER:
            p = image_paths.get(key)
            if p:
                abs_path = (self.image_root / p).resolve()
                content.append({"type": "image", "image": f"file://{abs_path}"})
        content.append({"type": "text", "text": question})

        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompt_only = self.processor.apply_chat_template(
            [messages[0]], tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        labels = inputs["input_ids"].clone()
        prompt_ids = self.processor.tokenizer(prompt_only, return_tensors="pt").input_ids
        labels[:prompt_ids.shape[1]] = -100
        inputs["labels"] = labels
        inputs["is_paired"] = torch.tensor(1 if self.is_paired[idx] else 0)
        return inputs


def collate_fn(batch):
    keys = batch[0].keys()
    collated = {}
    seq_keys = {"input_ids", "attention_mask", "labels", "mm_token_type_ids"}
    grid_keys = {"image_grid_thw", "video_grid_thw"}
    vision_keys = {"pixel_values", "pixel_values_videos"}

    for k in keys:
        if k == "is_paired":
            continue
        tensors = [b[k] for b in batch if k in b and b[k] is not None]
        if not tensors:
            continue

        if k in seq_keys:
            pad_val = -100 if k == "labels" else 0
            collated[k] = torch.nn.utils.rnn.pad_sequence(
                tensors, batch_first=True, padding_value=pad_val
            )
        elif k in grid_keys:
            normalized = [t if t.dim() == 2 else t.unsqueeze(0) for t in tensors]
            collated[k] = torch.cat(normalized, dim=0)
        elif k in vision_keys:
            collated[k] = torch.cat(tensors, dim=0)
        elif tensors[0].dim() == 0:
            collated[k] = torch.stack(tensors)
        else:
            collated[k] = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0)
    return collated


class PairedValLossCallback(TrainerCallback):
    """Log separate val loss for paired examples at each eval step."""

    def __init__(self, val_dataset, processor, collate_fn, batch_size=4):
        self.paired_indices = [i for i, p in enumerate(val_dataset.is_paired) if p]
        self.val_dataset = val_dataset
        self.collate_fn = collate_fn
        self.batch_size = batch_size
        print(f"PairedValLossCallback: {len(self.paired_indices)} paired val examples")

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        if not self.paired_indices or model is None:
            return
        model.eval()
        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for start in range(0, len(self.paired_indices), self.batch_size):
                batch_indices = self.paired_indices[start:start + self.batch_size]
                batch = [self.val_dataset[i] for i in batch_indices]
                batch = self.collate_fn(batch)
                # Remove is_paired before forward
                batch.pop("is_paired", None)
                batch = {k: v.to(model.device) for k, v in batch.items()}
                outputs = model(**batch)
                total_loss += outputs.loss.item() * len(batch_indices)
                count += len(batch_indices)
        avg_loss = total_loss / max(count, 1)
        if state.log_history is not None:
            state.log_history[-1]["eval_paired_loss"] = avg_loss
        print(f"  [Paired val loss] step {state.global_step}: {avg_loss:.4f} ({count} examples)")


def build_weighted_sampler(dataset):
    weights = []
    for is_p in dataset.is_paired:
        weights.append(PAIRED_OVERSAMPLE if is_p else 1.0)
    weights = np.array(weights, dtype=np.float64)
    weights /= weights.sum()
    n_samples = len(dataset)  # one epoch = same number of draws
    return WeightedRandomSampler(weights, num_samples=n_samples, replacement=True)


class V3Trainer(Trainer):
    """Override to use weighted sampler for paired oversampling."""

    def __init__(self, sampler, **kwargs):
        super().__init__(**kwargs)
        self._sampler = sampler

    def _get_train_sampler(self, dataset=None):
        return self._sampler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="track_a_mini")
    parser.add_argument("--image_root", default=".")
    parser.add_argument("--output_dir", default="outputs/lora_v3")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--per_device_batch", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--eval_steps", type=int, default=500)
    args = parser.parse_args()

    print("=" * 60)
    print("V3: Full Fusion LoRA (paired oversampled 3x)")
    print("=" * 60)

    print(f"Loading model: {MODEL_ID}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    for param in model.model.visual.parameters():
        param.requires_grad = False
    print("Vision encoder frozen.")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    data_dir = Path(args.data_dir)
    train_ds = SFTDataset(data_dir / "train.jsonl", args.image_root, processor)
    val_ds = SFTDataset(data_dir / "val.jsonl", args.image_root, processor)

    sampler = build_weighted_sampler(train_ds)

    total_steps = (len(train_ds) // (args.per_device_batch * args.grad_accum)) * args.epochs
    warmup_steps = int(total_steps * 0.05)
    print(f"Total steps: {total_steps}, warmup: {warmup_steps}")

    paired_callback = PairedValLossCallback(val_ds, processor, collate_fn, batch_size=args.per_device_batch)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        gradient_checkpointing=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )

    trainer = V3Trainer(
        sampler=sampler,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
        callbacks=[paired_callback],
    )

    print("Starting training...")
    trainer.train()

    final_dir = Path(args.output_dir) / "final_adapter"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    print(f"Final adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
