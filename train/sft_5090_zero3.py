"""Stage 1: 2x RTX 5090 (64GB) long-context (16K-32K) BF16 LoRA SFT with DeepSpeed ZeRO-3.

Designed to unlock Ling-3.0-tiny's 3:1 KDA+MLA long-context retrieval without OOM:
- Native BF16 LoRA (lossless weight merging for vLLM GRPO & GGUF export).
- DeepSpeed ZeRO-3 shards the 15.8 GB base weights across both 5090s (~8 GB/GPU).
- `AssistantOnlyLossTrainer` slices `lm_head` to ~150 assistant tokens, cutting 6-8 GB peak VRAM.
- Curriculum ordering preserved (`dataloader_shuffle` handled via pre-sorted `train_5090.jsonl`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import Dataset
from peft import get_peft_model
from transformers import TrainingArguments

from train.common import (
    AssistantOnlyLossTrainer,
    build_lora_config,
    check_causal_mask_integrity,
    freeze_moe_routers,
    load_jsonl,
    load_ling_model_and_tokenizer,
    pad_collate_fn,
    tokenize_assistant_only_example,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: 2x5090 Long-Context BF16 LoRA SFT.")
    parser.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/splits/train_5090.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/processed/splits/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ling3-compress-5090-sft"))
    parser.add_argument("--max-seq-length", type=int, default=16384)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--merge-and-save", action="store_true", help="Merge LoRA into BF16 weights on rank 0.")
    args = parser.parse_args()

    model, tokenizer = load_ling_model_and_tokenizer(
        args.model_id,
        dtype=torch.bfloat16,
        device_map=None,
        attn_implementation="eager",
    )
    causal_check = check_causal_mask_integrity(model, tokenizer)
    print(f"Causal integrity check: {causal_check}", flush=True)
    if not causal_check["is_causal"]:
        raise RuntimeError(f"CAUSAL MASK LEAK DETECTED: {causal_check}")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg, target_modules, target_params = build_lora_config(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        include_fused_experts=True,
    )
    model = get_peft_model(model, lora_cfg)
    frozen_routers = freeze_moe_routers(model)
    print(f"LoRA target_modules: {target_modules} | fused_params: {target_params} | frozen_routers: {frozen_routers}")
    model.print_trainable_parameters()

    train_raw = load_jsonl(args.train_file)
    eval_raw = load_jsonl(args.eval_file) if args.eval_file.exists() else []

    train_tokenized = []
    dropped_train = 0
    for rec in train_raw:
        ex = tokenize_assistant_only_example(
            tokenizer,
            rec["messages"],
            max_seq_length=args.max_seq_length,
            enable_thinking=False,
            drop_if_truncated=True,
        )
        if ex is None:
            dropped_train += 1
        else:
            train_tokenized.append(ex)
    print(f"Tokenized train: kept={len(train_tokenized)}, dropped_overlength={dropped_train}")
    train_ds = Dataset.from_list(train_tokenized)

    eval_tokenized = []
    dropped_eval = 0
    for rec in eval_raw:
        ex = tokenize_assistant_only_example(
            tokenizer,
            rec["messages"],
            max_seq_length=args.max_seq_length,
            enable_thinking=False,
            drop_if_truncated=True,
        )
        if ex is None:
            dropped_eval += 1
        else:
            eval_tokenized.append(ex)
    if eval_raw:
        print(f"Tokenized val: kept={len(eval_tokenized)}, dropped_overlength={dropped_eval}")
    eval_ds = Dataset.from_list(eval_tokenized) if eval_tokenized else None

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        fp16=False,
        optim="adamw_torch_fused",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        prediction_loss_only=True,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = AssistantOnlyLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=pad_collate_fn(tokenizer.pad_token_id),
    )

    trainer.train()

    adapter_dir = args.output_dir / "final_adapter"
    trainer.save_model(str(adapter_dir))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(adapter_dir)
        print(f"Saved 2x5090 BF16 LoRA adapter to {adapter_dir}")

        if args.merge_and_save:
            merged_dir = Path(f"{args.output_dir}-merged")
            merged_model = model.merge_and_unload()
            merged_model.save_pretrained(merged_dir, safe_serialization=True)
            tokenizer.save_pretrained(merged_dir)
            print(f"Saved merged BF16 checkpoint for GRPO/GGUF to {merged_dir}")


if __name__ == "__main__":
    main()
