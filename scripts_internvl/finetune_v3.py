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
from functools import partial
from pathlib import Path

for _v in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_v, None)

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer, TrainingArguments, Trainer, TrainerCallback
from peft import LoraConfig, get_peft_model, TaskType

from internvl_common import (
    MODEL_ID,
    IMAGE_KEY_ORDER,
    build_multi_image_pixel_values,
    build_multi_image_question,
    build_prompt_texts,
    expand_image_tokens,
)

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
    def __init__(self, jsonl_path, image_root, tokenizer, max_tiles=6):
        self.tokenizer = tokenizer
        self.image_root = Path(image_root)
        self.max_tiles = max_tiles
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

        pixel_values, num_patches_list = build_multi_image_pixel_values(
            image_paths, self.image_root, IMAGE_KEY_ORDER, max_tiles=self.max_tiles
        )
        full_question = build_multi_image_question(question, num_patches_list)
        full_question = expand_image_tokens(full_question, num_patches_list)

        prompt_only, full_text = build_prompt_texts(full_question, answer)
        prompt_ids = self.tokenizer(prompt_only, return_tensors="pt").input_ids[0]
        full_ids = self.tokenizer(full_text, return_tensors="pt").input_ids[0]

        labels = full_ids.clone()
        labels[: prompt_ids.shape[0]] = -100

        return {
            "input_ids": full_ids,
            "attention_mask": torch.ones_like(full_ids),
            "labels": labels,
            "pixel_values": pixel_values,
            "image_flags": torch.ones(pixel_values.shape[0], dtype=torch.long),
            "is_paired": torch.tensor(1 if self.is_paired[idx] else 0),
        }


def collate_fn(batch, pad_token_id):
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [b["input_ids"] for b in batch], batch_first=True, padding_value=pad_token_id
    )
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        [b["attention_mask"] for b in batch], batch_first=True, padding_value=0
    )
    labels = torch.nn.utils.rnn.pad_sequence(
        [b["labels"] for b in batch], batch_first=True, padding_value=-100
    )
    pixel_values = torch.cat([b["pixel_values"] for b in batch], dim=0)
    image_flags = torch.cat([b["image_flags"] for b in batch], dim=0).unsqueeze(-1)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pixel_values": pixel_values,
        "image_flags": image_flags,
    }


class PairedValLossCallback(TrainerCallback):
    """Log separate val loss for paired examples at each eval step."""

    def __init__(self, val_dataset, tokenizer, collate_fn, batch_size=4):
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


def patch_internvl_forward(model):
    """Monkey-patch InternVLChatModel.forward to accept and ignore extra kwargs."""
    original_forward = model.forward

    def patched_forward(
        pixel_values=None,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        image_flags=None,
        labels=None,
        **kwargs  # Accept and ignore extra kwargs like inputs_embeds
    ):
        return original_forward(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            image_flags=image_flags,
            labels=labels,
        )

    model.forward = patched_forward
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="track_a_mini")
    parser.add_argument("--image_root", default=".")
    parser.add_argument("--output_dir", default="outputs/internvl_lora_v3")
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
    model = AutoModel.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.cuda()
    model.enable_input_require_grads()
    patch_internvl_forward(model)  # Accept extra kwargs from PEFT/Trainer

    for param in model.vision_model.parameters():
        param.requires_grad = False
    print("Vision encoder frozen.")

    # Tokenizer — load BEFORE PEFT so we can set img_context_token_id on base model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, use_fast=False)

    # CRITICAL: Set img_context_token_id BEFORE PEFT wrap (model.forward uses it)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    print(f"Set img_context_token_id = {model.img_context_token_id}")

    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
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

    data_dir = Path(args.data_dir)
    train_ds = SFTDataset(data_dir / "train.jsonl", args.image_root, tokenizer)
    val_ds = SFTDataset(data_dir / "val.jsonl", args.image_root, tokenizer)

    sampler = build_weighted_sampler(train_ds)

    total_steps = (len(train_ds) // (args.per_device_batch * args.grad_accum)) * args.epochs
    warmup_steps = int(total_steps * 0.05)
    print(f"Total steps: {total_steps}, warmup: {warmup_steps}")

    data_collator = partial(collate_fn, pad_token_id=tokenizer.pad_token_id)
    paired_callback = PairedValLossCallback(val_ds, tokenizer, data_collator, batch_size=args.per_device_batch)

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
        data_collator=data_collator,
        callbacks=[paired_callback],
    )

    print("Starting training...")
    trainer.train()

    final_dir = Path(args.output_dir) / "final_adapter"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Final adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
